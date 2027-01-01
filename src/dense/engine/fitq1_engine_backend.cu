#include "engine/engine_backend.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include "core/error.h"
#include "fitq/fitq_dense_model.h"
#include "gpu/device_ctx.cuh"
#include "kern/cpu_fitq1_avx2.h"
#include "kern/cpu_fitq2_avx2.h"
#include "kern/cpu_fitq_avx2.h"
#include "kern/gpu_dense_ops.cuh"
#include "kern/gpu_fitq1.cuh"
#include "kern/gpu_fitq2.cuh"
#include "platform/platform.h"

namespace axd::engine {

namespace {

#define AXD_F1_CK(call)                                                                          \
  do {                                                                                           \
    cudaError_t err__ = (call);                                                                  \
    if (err__ != cudaSuccess) {                                                                  \
      vx::fail("CUDA error at {}:{}: {} ({})", __FILE__, __LINE__, cudaGetErrorString(err__),    \
               static_cast<int>(err__));                                                         \
    }                                                                                            \
  } while (0)

inline size_t align64(size_t n) { return (n + 63u) & ~size_t(63u); }

void* cuda_alloc_padded(size_t nbytes) {
  if (nbytes == 0) return nullptr;
  void* p = nullptr;
  AXD_F1_CK(cudaMalloc(&p, nbytes + 64));
  AXD_F1_CK(cudaMemset(static_cast<uint8_t*>(p) + nbytes, 0, 64));
  return p;
}

template <typename T>
T* upload_dev_array(const T* src, size_t count) {
  if (!src || count == 0) return nullptr;
  T* d = static_cast<T*>(cuda_alloc_padded(count * sizeof(T)));
  AXD_F1_CK(cudaMemcpy(d, src, count * sizeof(T), cudaMemcpyHostToDevice));
  return d;
}

float* upload_fp32_vec(const std::vector<float>& v) {
  return upload_dev_array(v.data(), v.size());
}

inline void host_spin_wait_event(cudaEvent_t ev) {
  for (int spin = 0; spin < 500000; ++spin) {
    const cudaError_t st = cudaEventQuery(ev);
    if (st == cudaSuccess) return;
    if (st != cudaErrorNotReady) AXD_F1_CK(st);
#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
  }
  AXD_F1_CK(cudaEventSynchronize(ev));
}

inline void host_spin_wait_flag(volatile uint32_t* flag, uint32_t expected, cudaStream_t fallback_stream) {
  for (int spin = 0; spin < 20000000; ++spin) {
    if (*flag == expected) {
      std::atomic_thread_fence(std::memory_order_acquire);
      return;
    }
    if ((spin & 4095) == 4095) {
      (void)cudaStreamQuery(fallback_stream);
    }
#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
  }
  AXD_F1_CK(cudaStreamSynchronize(fallback_stream));
}

struct Fitq1StepMeta {
  int32_t prefix_len = 0;
};

struct Fitq1GraphKey {
  int M = 0;
  int n_seqs = 1;
  int max_seq_toks = 0;
  uint8_t is_batched = 0;
  uint8_t use_paged_kv = 0;
  uint8_t has_slots_swa = 0;
  uint8_t has_slots_glob = 0;
  uint8_t has_tree_mask = 0;
  uint8_t last_token_logits_only = 0;
  uint8_t need_host_logits = 0;
  uint8_t want_top20 = 0;
  uint8_t skip_lm_head = 0;
  uint8_t has_taps = 0;
  uint8_t keep_dev_logits = 0;
  uint8_t need_argmax = 1;
  uint64_t long_rope_mask = 0;
  uint64_t splits_hash = 0;

  bool operator==(const Fitq1GraphKey& o) const {
    return M == o.M &&
           n_seqs == o.n_seqs &&
           max_seq_toks == o.max_seq_toks &&
           is_batched == o.is_batched &&
           use_paged_kv == o.use_paged_kv &&
           has_slots_swa == o.has_slots_swa &&
           has_slots_glob == o.has_slots_glob &&
           has_tree_mask == o.has_tree_mask &&
           last_token_logits_only == o.last_token_logits_only &&
           need_host_logits == o.need_host_logits &&
           want_top20 == o.want_top20 &&
           skip_lm_head == o.skip_lm_head &&
           has_taps == o.has_taps &&
           keep_dev_logits == o.keep_dev_logits &&
           need_argmax == o.need_argmax &&
           long_rope_mask == o.long_rope_mask &&
           splits_hash == o.splits_hash;
  }
};

struct Fitq1GraphEntry {
  Fitq1GraphKey key{};
  int seen = 0;
  cudaGraphExec_t exec = nullptr;
};

// Single-CTA zero-WDDM-flush copy of pre-rotated A8 activations to mapped host RAM + system-fence spin-doorbell.
static __global__ void __launch_bounds__(256) k_copy_a8_to_mapped_and_ring(
    const int8_t* __restrict__ src_i8,
    const float* __restrict__ src_scale,
    const int32_t* __restrict__ src_sum,
    int R, int K,
    int8_t* __restrict__ dst_i8,
    float* __restrict__ dst_scale,
    int32_t* __restrict__ dst_sum,
    uint32_t* __restrict__ ready_flag,
    uint32_t tag) {
  const int tid = static_cast<int>(threadIdx.x);
  const int n_bytes = R * K;
  const int n_u4 = n_bytes >> 4;
  const uint4* s4 = reinterpret_cast<const uint4*>(src_i8);
  uint4* d4 = reinterpret_cast<uint4*>(dst_i8);
  for (int i = tid; i < n_u4; i += 256) {
    d4[i] = s4[i];
  }
  const int tail = n_u4 << 4;
  for (int i = tail + tid; i < n_bytes; i += 256) {
    dst_i8[i] = src_i8[i];
  }
  for (int r = tid; r < R; r += 256) {
    dst_scale[r] = src_scale[r];
    dst_sum[r] = src_sum[r];
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    *ready_flag = tag;
  }
}

// FITQ 2.0 Block-`b_a8` A8 mapped host copy + system-fence spin-doorbell.
static __global__ void __launch_bounds__(256) k_copy_a8_v2_to_mapped_and_ring(
    const int8_t* __restrict__ src_i8,
    const float* __restrict__ src_scale,
    const int32_t* __restrict__ src_sum,
    const float* __restrict__ src_wsum,
    int R, int K, int n_blocks,
    int8_t* __restrict__ dst_i8,
    float* __restrict__ dst_scale,
    int32_t* __restrict__ dst_sum,
    float* __restrict__ dst_wsum,
    uint32_t* __restrict__ ready_flag,
    uint32_t tag) {
  const int tid = static_cast<int>(threadIdx.x);
  const int n_bytes = R * K;
  const int n_u4 = n_bytes >> 4;
  const uint4* s4 = reinterpret_cast<const uint4*>(src_i8);
  uint4* d4 = reinterpret_cast<uint4*>(dst_i8);
  for (int i = tid; i < n_u4; i += 256) d4[i] = s4[i];
  const int tail = n_u4 << 4;
  for (int i = tail + tid; i < n_bytes; i += 256) dst_i8[i] = src_i8[i];
  const int tot_blk = R * n_blocks;
  for (int i = tid; i < tot_blk; i += 256) {
    dst_scale[i] = src_scale[i];
    dst_sum[i] = src_sum[i];
  }
  if (src_wsum && dst_wsum) {
    for (int r = tid; r < R; r += 256) dst_wsum[r] = src_wsum[r];
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    *ready_flag = tag;
  }
}

struct Fitq1KvCommitDesc {
  void* d_k = nullptr;
  void* d_v = nullptr;
  __half* d_ks = nullptr;
  __half* d_vs = nullptr;
  int kv_dim = 0;
  int n_head_kv = 0;
  int swa_ring_cap = 0;
  int is_sliding = 0;
};

struct DevFitq1LoraPair {
  float* d_A = nullptr;  // [rank, in_dim]
  float* d_B = nullptr;  // [out_dim, rank]
  int rank = 0;
  int in_dim = 0;
  int out_dim = 0;
  float scale = 0.0f;
};

struct Fitq1TreeCommitPlan32 {
  int32_t src_swa[kMaxSpecWindow];
  int32_t src_glob[kMaxSpecWindow];
  int seq_base = 0;
};

// KV_FMT: 0 = FP16, 1 = INT8, 2 = NVFP4-E2M1+FWHT32
template <int KV_FMT>
static __global__ void __launch_bounds__(256) k_fitq1_commit_kv_all_layers(
    const Fitq1KvCommitDesc* __restrict__ layers,
    Fitq1TreeCommitPlan32 plan,
    int K) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int l = static_cast<int>(blockIdx.y);
  const Fitq1KvCommitDesc d = layers[l];

  if constexpr (KV_FMT == 2) {
    uint8_t* kc = static_cast<uint8_t*>(d.d_k);
    uint8_t* vc = static_cast<uint8_t*>(d.d_v);
    const int kv_bytes = d.kv_dim >> 1;
    const int kv_groups = d.kv_dim >> 5;
    for (int step = 0; step < K; ++step) {
      const int src_slot = d.is_sliding ? plan.src_swa[step] : plan.src_glob[step];
      const int dst_slot = d.is_sliding ? ((plan.seq_base + step) % d.swa_ring_cap) : (plan.seq_base + step);
      if (src_slot == dst_slot) continue;
      if (idx < kv_bytes) {
        kc[static_cast<size_t>(dst_slot) * kv_bytes + idx] = kc[static_cast<size_t>(src_slot) * kv_bytes + idx];
        if (vc != kc) vc[static_cast<size_t>(dst_slot) * kv_bytes + idx] = vc[static_cast<size_t>(src_slot) * kv_bytes + idx];
      }
      if (idx < kv_groups) {
        d.d_ks[static_cast<size_t>(dst_slot) * kv_groups + idx] =
            d.d_ks[static_cast<size_t>(src_slot) * kv_groups + idx];
        if (d.d_vs != d.d_ks) {
          d.d_vs[static_cast<size_t>(dst_slot) * kv_groups + idx] =
              d.d_vs[static_cast<size_t>(src_slot) * kv_groups + idx];
        }
      }
    }
  } else if constexpr (KV_FMT == 1) {
    int8_t* kc = static_cast<int8_t*>(d.d_k);
    int8_t* vc = static_cast<int8_t*>(d.d_v);
    for (int step = 0; step < K; ++step) {
      const int src_slot = d.is_sliding ? plan.src_swa[step] : plan.src_glob[step];
      const int dst_slot = d.is_sliding ? ((plan.seq_base + step) % d.swa_ring_cap) : (plan.seq_base + step);
      if (src_slot == dst_slot) continue;
      if (idx < d.kv_dim) {
        kc[static_cast<size_t>(dst_slot) * d.kv_dim + idx] = kc[static_cast<size_t>(src_slot) * d.kv_dim + idx];
        if (vc != kc) vc[static_cast<size_t>(dst_slot) * d.kv_dim + idx] = vc[static_cast<size_t>(src_slot) * d.kv_dim + idx];
      }
      if (idx < d.n_head_kv) {
        d.d_ks[static_cast<size_t>(dst_slot) * d.n_head_kv + idx] =
            d.d_ks[static_cast<size_t>(src_slot) * d.n_head_kv + idx];
        if (d.d_vs != d.d_ks) {
          d.d_vs[static_cast<size_t>(dst_slot) * d.n_head_kv + idx] =
              d.d_vs[static_cast<size_t>(src_slot) * d.n_head_kv + idx];
        }
      }
    }
  } else {
    __half* kc = static_cast<__half*>(d.d_k);
    __half* vc = static_cast<__half*>(d.d_v);
    for (int step = 0; step < K; ++step) {
      const int src_slot = d.is_sliding ? plan.src_swa[step] : plan.src_glob[step];
      const int dst_slot = d.is_sliding ? ((plan.seq_base + step) % d.swa_ring_cap) : (plan.seq_base + step);
      if (src_slot == dst_slot) continue;
      if (idx < d.kv_dim) {
        kc[static_cast<size_t>(dst_slot) * d.kv_dim + idx] = kc[static_cast<size_t>(src_slot) * d.kv_dim + idx];
        if (vc != kc) vc[static_cast<size_t>(dst_slot) * d.kv_dim + idx] = vc[static_cast<size_t>(src_slot) * d.kv_dim + idx];
      }
    }
  }
}

template <int KV_FMT>
static __global__ void __launch_bounds__(256) k_fitq1_commit_kv_batch_all_layers(
    const Fitq1KvCommitDesc* __restrict__ layers,
    const int32_t* __restrict__ src_swa,
    const int32_t* __restrict__ dst_swa,
    int n_swa,
    const int32_t* __restrict__ src_glob,
    const int32_t* __restrict__ dst_glob,
    int n_glob) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int l = static_cast<int>(blockIdx.y);
  const Fitq1KvCommitDesc d = layers[l];
  const int n_ops = d.is_sliding ? n_swa : n_glob;
  if (n_ops <= 0) return;
  const int32_t* srcs = d.is_sliding ? src_swa : src_glob;
  const int32_t* dsts = d.is_sliding ? dst_swa : dst_glob;

  if constexpr (KV_FMT == 2) {
    uint8_t* kc = static_cast<uint8_t*>(d.d_k);
    uint8_t* vc = static_cast<uint8_t*>(d.d_v);
    const int kv_bytes = d.kv_dim >> 1;
    const int kv_groups = d.kv_dim >> 5;
    for (int i = 0; i < n_ops; ++i) {
      const int s = srcs[i];
      const int t = dsts[i];
      if (s == t) continue;
      if (idx < kv_bytes) {
        kc[static_cast<size_t>(t) * kv_bytes + idx] = kc[static_cast<size_t>(s) * kv_bytes + idx];
        if (vc != kc) vc[static_cast<size_t>(t) * kv_bytes + idx] = vc[static_cast<size_t>(s) * kv_bytes + idx];
      }
      if (idx < kv_groups) {
        d.d_ks[static_cast<size_t>(t) * kv_groups + idx] =
            d.d_ks[static_cast<size_t>(s) * kv_groups + idx];
        if (d.d_vs != d.d_ks) {
          d.d_vs[static_cast<size_t>(t) * kv_groups + idx] =
              d.d_vs[static_cast<size_t>(s) * kv_groups + idx];
        }
      }
    }
  } else if constexpr (KV_FMT == 1) {
    int8_t* kc = static_cast<int8_t*>(d.d_k);
    int8_t* vc = static_cast<int8_t*>(d.d_v);
    for (int i = 0; i < n_ops; ++i) {
      const int s = srcs[i];
      const int t = dsts[i];
      if (s == t) continue;
      if (idx < d.kv_dim) {
        kc[static_cast<size_t>(t) * d.kv_dim + idx] = kc[static_cast<size_t>(s) * d.kv_dim + idx];
        if (vc != kc) vc[static_cast<size_t>(t) * d.kv_dim + idx] = vc[static_cast<size_t>(s) * d.kv_dim + idx];
      }
      if (idx < d.n_head_kv) {
        d.d_ks[static_cast<size_t>(t) * d.n_head_kv + idx] =
            d.d_ks[static_cast<size_t>(s) * d.n_head_kv + idx];
        if (d.d_vs != d.d_ks) {
          d.d_vs[static_cast<size_t>(t) * d.n_head_kv + idx] =
              d.d_vs[static_cast<size_t>(s) * d.n_head_kv + idx];
        }
      }
    }
  } else {
    __half* kc = static_cast<__half*>(d.d_k);
    __half* vc = static_cast<__half*>(d.d_v);
    for (int i = 0; i < n_ops; ++i) {
      const int s = srcs[i];
      const int t = dsts[i];
      if (s == t) continue;
      if (idx < d.kv_dim) {
        kc[static_cast<size_t>(t) * d.kv_dim + idx] = kc[static_cast<size_t>(s) * d.kv_dim + idx];
        if (vc != kc) vc[static_cast<size_t>(t) * d.kv_dim + idx] = vc[static_cast<size_t>(s) * d.kv_dim + idx];
      }
    }
  }
}

static __global__ void __launch_bounds__(256) k_fitq1_pack_layer_tap_bf16(
    const float* __restrict__ d_x, int n_embd, int M,
    int tap_slot, int num_taps, uint16_t* __restrict__ d_tap_bf16) {
  const int total = M * n_embd;
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < total) {
    const int m = idx / n_embd;
    const int c = idx - m * n_embd;
    const uint32_t u = __float_as_uint(d_x[idx]);
    const uint16_t bf = ((u & 0x7FFFFFFFu) > 0x7F800000u)
                            ? static_cast<uint16_t>((u >> 16) | 0x0040u)
                            : static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    const size_t dst_off = (static_cast<size_t>(m) * num_taps + tap_slot) * n_embd + c;
    d_tap_bf16[dst_off] = bf;
  }
}

static __global__ void __launch_bounds__(256) k_fitq1_pack_single_tap_bf16(
    const float* __restrict__ d_x, int n_elems, uint16_t* __restrict__ d_out_bf16) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < n_elems) {
    const uint32_t u = __float_as_uint(d_x[idx]);
    d_out_bf16[idx] = ((u & 0x7FFFFFFFu) > 0x7F800000u)
                          ? static_cast<uint16_t>((u >> 16) | 0x0040u)
                          : static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
  }
}

static __global__ void __launch_bounds__(256) k_fitq1_gather_rows_f32(
    const float* __restrict__ src,
    const int32_t* __restrict__ row_idx,
    int count, int H,
    float* __restrict__ dst) {
  const int total = count * H;
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < total) {
    const int r = idx / H;
    const int c = idx - r * H;
    dst[idx] = src[static_cast<size_t>(row_idx[r]) * H + c];
  }
}

struct DevFitq1Mat {
  bool valid = false;
  bool is_fitq2 = false;
  bool is_plain8 = false;
  bool is_scaled_plain8 = false;
  bool is_exact = false;
  vx::fitq::ExactDtype exact_dtype = vx::fitq::ExactDtype::Unknown;
  uint8_t code = 0;
  int nrows = 0;
  int ncols = 0;
  int rot_in = 1;
  int rot_out = 1;
  int a8_block_size = 128;
  float unit = 0.0f;
  int32_t c256 = 0;

  uint32_t* d_streams = nullptr;
  uint8_t* d_u8 = nullptr;
  uint8_t* d_exact_data = nullptr;
  uint16_t* d_s_row = nullptr;
  float* d_s_row_f32 = nullptr;
  uint32_t* d_out_signs = nullptr;
  uint32_t* d_sign_in = nullptr;
  bool owns_sign_in = false;
};

// Warp-per-row FP32-accumulated linear projection for `.fitq` Exact (F16 / BF16 / F32) 2D weight matrices.
static __global__ void __launch_bounds__(256, 4) k_fitq1_exact_linear(
    int dtype_code, const uint8_t* __restrict__ w_raw, int N, int K,
    const float* __restrict__ x, int ldx, int M,
    float* __restrict__ y, int ldy, bool add_to_y) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * 8 + warp;
  if (row >= N) return;

  for (int m = 0; m < M; ++m) {
    const float* xm = x + static_cast<size_t>(m) * ldx;
    float acc = 0.0f;
    if (dtype_code == 0) {  // F16
      const __half* wh = reinterpret_cast<const __half*>(w_raw) + static_cast<size_t>(row) * K;
      for (int k = lane; k < K; k += 32) acc = __fmaf_rn(__half2float(wh[k]), xm[k], acc);
    } else if (dtype_code == 1) {  // BF16
      const uint16_t* wb = reinterpret_cast<const uint16_t*>(w_raw) + static_cast<size_t>(row) * K;
      for (int k = lane; k < K; k += 32) {
        const float wf = __uint_as_float(static_cast<uint32_t>(wb[k]) << 16);
        acc = __fmaf_rn(wf, xm[k], acc);
      }
    } else {  // F32
      const float* wf = reinterpret_cast<const float*>(w_raw) + static_cast<size_t>(row) * K;
      for (int k = lane; k < K; k += 32) acc = __fmaf_rn(wf[k], xm[k], acc);
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, mask);
    if (lane == 0) {
      float* dst = y + static_cast<size_t>(m) * ldy + row;
      *dst = add_to_y ? (*dst + acc) : acc;
    }
  }
}

struct ScopedCudaFree {
  void* ptr = nullptr;
  ~ScopedCudaFree() {
    if (ptr) (void)cudaFree(ptr);
  }
  void* release() noexcept {
    void* p = ptr;
    ptr = nullptr;
    return p;
  }
};

struct GpuUnpackPolicy {
  uint8_t code_mask = 0;      // bit (1u << code)
  bool unpack_attn = true;
  bool unpack_dn = true;
  bool unpack_gu = true;
  int64_t budget_bytes = 0;   // net extra VRAM budget in bytes (0 = disabled)
  int t5_gu_layers = 0;       // optional partial t5 FFN gate+up unpack layer cap

  bool enabled() const { return code_mask != 0 && budget_bytes > 0; }
  bool wants(uint8_t code) const { return (code < 8) && ((code_mask & (1u << code)) != 0); }
};

static GpuUnpackPolicy load_gpu_unpack_policy() {
  GpuUnpackPolicy pol;
  const char* env_c = std::getenv("AXD_GPU_UNPACK_CODES");
  if (!env_c || !env_c[0]) return pol;
  std::string sv(env_c);
  if (sv.find("t6") != std::string::npos) pol.code_mask |= static_cast<uint8_t>(1u << vx::dense_fitq1::kCodeT6);
  if (sv.find("t5") != std::string::npos) pol.code_mask |= static_cast<uint8_t>(1u << vx::dense_fitq1::kCodeT5);
  if (sv.find("t4") != std::string::npos) pol.code_mask |= static_cast<uint8_t>(1u << vx::dense_fitq1::kCodeT4);
  if (pol.code_mask == 0) return pol;
  const char* env_b = std::getenv("AXD_GPU_UNPACK_BUDGET_MB");
  const int64_t mb = (env_b && env_b[0]) ? std::atoll(env_b) : 3400LL;
  pol.budget_bytes = (mb > 0) ? (mb * 1024LL * 1024LL) : 0;
  if (const char* ea = std::getenv("AXD_GPU_UNPACK_ATTN"); ea && ea[0] == '0') pol.unpack_attn = false;
  if (const char* ed = std::getenv("AXD_GPU_UNPACK_DN"); ed && ed[0] == '0') pol.unpack_dn = false;
  if (const char* eg = std::getenv("AXD_GPU_UNPACK_GU"); eg && eg[0] == '0') pol.unpack_gu = false;
  if (const char* et = std::getenv("AXD_GPU_UNPACK_T5_LAYERS"); et && et[0]) pol.t5_gu_layers = std::max(0, std::atoi(et));
  return pol;
}

static size_t packed_mat_stream_bytes(uint8_t code, int M, int K) {
  static constexpr int kW[8] = {0, 16, 20, 24, 28, 32, 40, 48};
  if (code == 0 || code >= 8) return 0;
  return static_cast<size_t>(M >> 4) * static_cast<size_t>(K >> 4) * static_cast<size_t>(kW[code]) * sizeof(uint32_t);
}

static bool try_gpu_unpack_dev_mat(DevFitq1Mat& d, const GpuUnpackPolicy& pol,
                                   int64_t& rem_budget, cudaStream_t s,
                                   int& unpacked_cnt, int64_t& added_bytes) {
  if (!pol.enabled() || !d.valid || d.is_exact || d.is_plain8 || !d.d_streams) return false;
  if (d.rot_in <= 1) return false;  // Unrotated A16 matrices use exact FP32 path, not A8 scaled-plain8
  if (!pol.wants(d.code)) return false;
  if ((d.nrows & 127) != 0 || (d.ncols & 63) != 0) return false;
  if (d.rot_out != 1 && d.rot_out != 128) return false;
  const size_t raw_b = static_cast<size_t>(d.nrows) * static_cast<size_t>(d.ncols);
  const size_t pk_b = packed_mat_stream_bytes(d.code, d.nrows, d.ncols);
  const int64_t net = static_cast<int64_t>(raw_b) - static_cast<int64_t>(pk_b);
  if (net > rem_budget) return false;
  ScopedCudaFree u8_guard{cuda_alloc_padded(raw_b)};
  uint8_t* d_u8 = static_cast<uint8_t*>(u8_guard.ptr);
  vx::dense_fitq1::launch_m5_fitq1_unpack_to_u8(d.code, d.d_streams, d.nrows, d.ncols, d_u8, s);
  AXD_F1_CK(cudaStreamSynchronize(s));
  AXD_F1_CK(cudaFree(d.d_streams));
  d.d_streams = nullptr;
  d.d_u8 = static_cast<uint8_t*>(u8_guard.release());
  d.is_plain8 = true;
  d.is_scaled_plain8 = true;
  rem_budget -= net;
  added_bytes += net;
  ++unpacked_cnt;
  return true;
}

DevFitq1Mat upload_fitq1_mat(const fitq::Fitq1MatrixView& mv, uint32_t* shared_sign_in = nullptr) {
  DevFitq1Mat d;
  if (!mv.valid()) return d;
  d.valid = true;
  d.is_fitq2 = mv.is_fitq2;
  d.is_plain8 = mv.is_plain8();
  d.is_exact = mv.is_exact();
  d.exact_dtype = mv.exact_dtype;
  d.code = mv.code;
  d.nrows = mv.nrows;
  d.ncols = mv.ncols;
  d.rot_in = mv.rot_in;
  d.rot_out = mv.rot_out;
  d.a8_block_size = mv.a8_block_size;
  d.unit = mv.unit;
  d.c256 = mv.c256;
  if (d.is_exact) {
    d.d_exact_data = upload_dev_array(mv.exact_data, mv.streams_bytes);
    return d;
  }
  if (d.is_plain8) {
    d.d_u8 = upload_dev_array(mv.u8, mv.streams_bytes);
  } else {
    d.d_streams = upload_dev_array(mv.eff_streams(), mv.streams_bytes / sizeof(uint32_t));
  }
  if (d.is_fitq2) {
    d.d_s_row_f32 = upload_dev_array(mv.eff_s_row_f32(), static_cast<size_t>(mv.nrows));
  } else {
    d.d_s_row = upload_dev_array(mv.s_row, static_cast<size_t>(mv.nrows));
  }
  if (mv.eff_out_signs() && mv.rot_out > 1) {
    d.d_out_signs = upload_dev_array(mv.eff_out_signs(), static_cast<size_t>((mv.nrows + 31) / 32));
  }
  if (mv.sign_in && mv.rot_in > 1) {
    if (shared_sign_in) {
      d.d_sign_in = shared_sign_in;
      d.owns_sign_in = false;
    } else {
      d.d_sign_in = upload_dev_array(mv.sign_in, static_cast<size_t>((mv.ncols + 31) / 32));
      d.owns_sign_in = true;
    }
  }
  return d;
}

DevFitq1Mat upload_fused_packed_mats(const fitq::Fitq1MatrixView* const* mats, int nmats,
                                     uint32_t* shared_sign_in) {
  DevFitq1Mat d;
  if (nmats <= 0) return d;
  const auto& m0 = *mats[0];
  int total_rows = 0;
  size_t total_stream_words = 0;
  size_t total_osign_words = 0;
  const bool has_os = (m0.rot_out > 1 && m0.eff_out_signs() != nullptr);
  for (int i = 0; i < nmats; ++i) {
    total_rows += mats[i]->nrows;
    total_stream_words += static_cast<size_t>(mats[i]->streams_bytes / sizeof(uint32_t));
    if (has_os) total_osign_words += static_cast<size_t>(mats[i]->nrows / 32);
  }
  std::vector<uint32_t> h_streams(total_stream_words);
  std::vector<uint32_t> h_osigns(total_osign_words);
  if (m0.is_fitq2) {
    std::vector<float> h_srow_f32(static_cast<size_t>(total_rows));
    const int K_tiles = m0.ncols >> 4;
    const int W = m0.tile_words;
    const int total_nt = total_rows >> 4;
    for (int kt = 0; kt < K_tiles; ++kt) {
      int nt_off = 0;
      for (int i = 0; i < nmats; ++i) {
        const int seg_nt = mats[i]->nrows >> 4;
        const uint32_t* src = mats[i]->eff_streams() + static_cast<size_t>(kt) * seg_nt * W;
        uint32_t* dst = h_streams.data() + (static_cast<size_t>(kt) * total_nt + nt_off) * W;
        std::memcpy(dst, src, static_cast<size_t>(seg_nt) * W * sizeof(uint32_t));
        nt_off += seg_nt;
      }
    }
    size_t sr_off = 0, os_off = 0;
    for (int i = 0; i < nmats; ++i) {
      const auto& mi = *mats[i];
      std::memcpy(h_srow_f32.data() + sr_off, mi.eff_s_row_f32(), static_cast<size_t>(mi.nrows) * sizeof(float));
      sr_off += static_cast<size_t>(mi.nrows);
      if (has_os) {
        const size_t nos = static_cast<size_t>(mi.nrows / 32);
        std::memcpy(h_osigns.data() + os_off, mi.eff_out_signs(), nos * sizeof(uint32_t));
        os_off += nos;
      }
    }
    d.d_s_row_f32 = upload_dev_array(h_srow_f32.data(), h_srow_f32.size());
  } else {
    std::vector<uint16_t> h_srow(static_cast<size_t>(total_rows));
    size_t sw_off = 0, sr_off = 0, os_off = 0;
    for (int i = 0; i < nmats; ++i) {
      const auto& mi = *mats[i];
      const size_t nw = static_cast<size_t>(mi.streams_bytes / sizeof(uint32_t));
      std::memcpy(h_streams.data() + sw_off, mi.eff_streams(), nw * sizeof(uint32_t));
      sw_off += nw;
      std::memcpy(h_srow.data() + sr_off, mi.s_row, static_cast<size_t>(mi.nrows) * sizeof(uint16_t));
      sr_off += static_cast<size_t>(mi.nrows);
      if (has_os) {
        const size_t nos = static_cast<size_t>(mi.nrows / 32);
        std::memcpy(h_osigns.data() + os_off, mi.eff_out_signs(), nos * sizeof(uint32_t));
        os_off += nos;
      }
    }
    d.d_s_row = upload_dev_array(h_srow.data(), h_srow.size());
  }
  d.valid = true;
  d.is_fitq2 = m0.is_fitq2;
  d.is_plain8 = false;
  d.is_exact = false;
  d.code = m0.code;
  d.nrows = total_rows;
  d.ncols = m0.ncols;
  d.rot_in = m0.rot_in;
  d.rot_out = m0.rot_out;
  d.a8_block_size = m0.a8_block_size;
  d.unit = m0.unit;
  d.c256 = m0.c256;
  d.d_streams = upload_dev_array(h_streams.data(), h_streams.size());
  if (has_os) {
    d.d_out_signs = upload_dev_array(h_osigns.data(), h_osigns.size());
  }
  if (m0.sign_in && m0.rot_in > 1) {
    if (shared_sign_in) {
      d.d_sign_in = shared_sign_in;
      d.owns_sign_in = false;
    } else {
      d.d_sign_in = upload_dev_array(m0.sign_in, static_cast<size_t>((m0.ncols + 31) / 32));
      d.owns_sign_in = true;
    }
  }
  return d;
}

void free_dev_mat(DevFitq1Mat& d) {
  if (d.d_streams) (void)cudaFree(d.d_streams);
  if (d.d_u8) (void)cudaFree(d.d_u8);
  if (d.d_exact_data) (void)cudaFree(d.d_exact_data);
  if (d.d_s_row) (void)cudaFree(d.d_s_row);
  if (d.d_s_row_f32) (void)cudaFree(d.d_s_row_f32);
  if (d.d_out_signs) (void)cudaFree(d.d_out_signs);
  if (d.owns_sign_in && d.d_sign_in) (void)cudaFree(d.d_sign_in);
  d = DevFitq1Mat{};
}

// Contiguous 64B-aligned byte offsets for one horizontal FFN slice (`[gate] + up + down`) inside a DMA or CPU slab.
struct FfnSlabLayout {
  bool is_fitq2 = false;
  bool gu_fused_ok = false;
  size_t off_gate_streams = 0;
  size_t off_gate_srow = 0;
  size_t off_gate_osigns = 0;
  size_t off_up_streams = 0;
  size_t off_up_srow = 0;
  size_t off_up_osigns = 0;
  size_t off_dn_streams = 0;
  size_t off_dn_signin = 0;
  size_t total_bytes = 0;

  static FfnSlabLayout compute(const fitq::Fitq1LayerWeights& lw, int n_slice,
                               bool skip_dn_streams = false, bool skip_gu_streams = false,
                               bool allow_gu_fuse = true) {
    FfnSlabLayout lo;
    if (n_slice <= 0) return lo;
    lo.is_fitq2 = lw.ffn_up.is_fitq2;
    const size_t sr_elem = lo.is_fitq2 ? sizeof(float) : sizeof(uint16_t);
    const bool has_g = lw.ffn_gate.is_packed();
    const bool has_g_os = (has_g && lw.ffn_gate.rot_out > 1 && lw.ffn_gate.eff_out_signs() != nullptr);
    const bool has_u_os = (lw.ffn_up.rot_out > 1 && lw.ffn_up.eff_out_signs() != nullptr);
    const size_t g_st = (has_g && !skip_gu_streams) ? fitq::packed_row_slice_streams_bytes(lw.ffn_gate, n_slice) : 0;
    const size_t g_sr = has_g ? (static_cast<size_t>(n_slice) * sr_elem) : 0;
    const size_t g_os = has_g_os ? static_cast<size_t>((n_slice + 31) / 32) * sizeof(uint32_t) : 0;
    const size_t u_st = (!skip_gu_streams) ? fitq::packed_row_slice_streams_bytes(lw.ffn_up, n_slice) : 0;
    const size_t u_sr = static_cast<size_t>(n_slice) * sr_elem;
    const size_t u_os = has_u_os ? static_cast<size_t>((n_slice + 31) / 32) * sizeof(uint32_t) : 0;
    const size_t d_st = (!skip_dn_streams) ? fitq::packed_col_slice_streams_bytes(lw.ffn_down, n_slice) : 0;
    const size_t d_si = (lw.ffn_down.rot_in > 1 && lw.ffn_down.sign_in)
                            ? static_cast<size_t>((n_slice + 31) / 32) * sizeof(uint32_t)
                            : 0;

    lo.gu_fused_ok =
        allow_gu_fuse && has_g && lw.ffn_up.is_packed() &&
        lw.ffn_gate.code == lw.ffn_up.code &&
        lw.ffn_gate.ncols == lw.ffn_up.ncols &&
        lw.ffn_gate.unit == lw.ffn_up.unit &&
        lw.ffn_gate.c256 == lw.ffn_up.c256 &&
        lw.ffn_gate.rot_in == lw.ffn_up.rot_in &&
        lw.ffn_gate.sign_in_name == lw.ffn_up.sign_in_name &&
        lw.ffn_gate.rot_out == lw.ffn_up.rot_out &&
        ((n_slice & 127) == 0) &&
        (lw.ffn_gate.rot_out <= 1 || (n_slice % lw.ffn_gate.rot_out) == 0) &&
        (has_g_os == has_u_os);

    size_t cur = 0;
    if (lo.gu_fused_ok) {
      // Pack [gate; up] contiguously per array so GPU executes 1 fused linear launch with 0 extra VRAM!
      lo.off_gate_streams = cur; cur += g_st;
      lo.off_up_streams   = cur; cur = align64(cur + u_st);
      lo.off_gate_srow    = cur; cur += g_sr;
      lo.off_up_srow      = cur; cur = align64(cur + u_sr);
      lo.off_gate_osigns  = cur; cur += g_os;
      lo.off_up_osigns    = cur; cur = align64(cur + u_os);
    } else {
      lo.off_gate_streams = cur; cur = align64(cur + g_st);
      lo.off_gate_srow    = cur; cur = align64(cur + g_sr);
      lo.off_gate_osigns  = cur; cur = align64(cur + g_os);
      lo.off_up_streams   = cur; cur = align64(cur + u_st);
      lo.off_up_srow      = cur; cur = align64(cur + u_sr);
      lo.off_up_osigns    = cur; cur = align64(cur + u_os);
    }
    lo.off_dn_streams   = cur; cur = align64(cur + d_st);
    lo.off_dn_signin    = cur; cur = align64(cur + d_si);
    lo.total_bytes = cur;
    return lo;
  }

  void pack_from_layer(const fitq::Fitq1LayerWeights& lw, int r0, int n_slice, uint8_t* dst,
                       bool skip_dn_streams = false, bool skip_gu_streams = false) const {
    if (n_slice <= 0) return;
    if (is_fitq2 && gu_fused_ok && !skip_gu_streams) {
      // Interleave [gate; up] per kt slab for input_major `[K/16, 2*n_slice/16, W]`!
      const int K_tiles = lw.ffn_gate.ncols >> 4;
      const int W = lw.ffn_gate.tile_words;
      const int nt_full = lw.ffn_gate.nrows >> 4;
      const int nt_s = n_slice >> 4;
      const int rt0 = r0 >> 4;
      uint32_t* dst_st = reinterpret_cast<uint32_t*>(dst + off_gate_streams);
      for (int kt = 0; kt < K_tiles; ++kt) {
        const uint32_t* gs = lw.ffn_gate.eff_streams() + (static_cast<size_t>(kt) * nt_full + rt0) * W;
        const uint32_t* us = lw.ffn_up.eff_streams() + (static_cast<size_t>(kt) * nt_full + rt0) * W;
        uint32_t* gd = dst_st + (static_cast<size_t>(kt) * (2 * nt_s)) * W;
        uint32_t* ud = gd + static_cast<size_t>(nt_s) * W;
        std::memcpy(gd, gs, static_cast<size_t>(nt_s) * W * sizeof(uint32_t));
        std::memcpy(ud, us, static_cast<size_t>(nt_s) * W * sizeof(uint32_t));
      }
      std::memcpy(dst + off_gate_srow, lw.ffn_gate.eff_s_row_f32() + r0, static_cast<size_t>(n_slice) * sizeof(float));
      std::memcpy(dst + off_up_srow, lw.ffn_up.eff_s_row_f32() + r0, static_cast<size_t>(n_slice) * sizeof(float));
      if (lw.ffn_gate.rot_out > 1 && lw.ffn_gate.eff_out_signs()) {
        std::memcpy(dst + off_gate_osigns, lw.ffn_gate.eff_out_signs() + (r0 / 32),
                    static_cast<size_t>((n_slice + 31) / 32) * sizeof(uint32_t));
      }
      if (lw.ffn_up.rot_out > 1 && lw.ffn_up.eff_out_signs()) {
        std::memcpy(dst + off_up_osigns, lw.ffn_up.eff_out_signs() + (r0 / 32),
                    static_cast<size_t>((n_slice + 31) / 32) * sizeof(uint32_t));
      }
    } else {
      if (lw.ffn_gate.is_packed()) {
        if (!skip_gu_streams) {
          fitq::copy_packed_row_slice(
              lw.ffn_gate, r0, n_slice,
              reinterpret_cast<uint32_t*>(dst + off_gate_streams),
              is_fitq2 ? nullptr : reinterpret_cast<uint16_t*>(dst + off_gate_srow),
              (lw.ffn_gate.rot_out > 1 && lw.ffn_gate.eff_out_signs())
                  ? reinterpret_cast<uint32_t*>(dst + off_gate_osigns)
                  : nullptr,
              is_fitq2 ? reinterpret_cast<float*>(dst + off_gate_srow) : nullptr);
        } else {
          if (is_fitq2) {
            std::memcpy(dst + off_gate_srow, lw.ffn_gate.eff_s_row_f32() + r0, static_cast<size_t>(n_slice) * sizeof(float));
          } else {
            std::memcpy(dst + off_gate_srow, lw.ffn_gate.s_row + r0, static_cast<size_t>(n_slice) * sizeof(uint16_t));
          }
          if (lw.ffn_gate.rot_out > 1 && lw.ffn_gate.eff_out_signs()) {
            std::memcpy(dst + off_gate_osigns, lw.ffn_gate.eff_out_signs() + (r0 / 32),
                        static_cast<size_t>((n_slice + 31) / 32) * sizeof(uint32_t));
          }
        }
      }
      if (!skip_gu_streams) {
        fitq::copy_packed_row_slice(
            lw.ffn_up, r0, n_slice,
            reinterpret_cast<uint32_t*>(dst + off_up_streams),
            is_fitq2 ? nullptr : reinterpret_cast<uint16_t*>(dst + off_up_srow),
            (lw.ffn_up.rot_out > 1 && lw.ffn_up.eff_out_signs())
                ? reinterpret_cast<uint32_t*>(dst + off_up_osigns)
                : nullptr,
            is_fitq2 ? reinterpret_cast<float*>(dst + off_up_srow) : nullptr);
      } else {
        if (is_fitq2) {
          std::memcpy(dst + off_up_srow, lw.ffn_up.eff_s_row_f32() + r0, static_cast<size_t>(n_slice) * sizeof(float));
        } else {
          std::memcpy(dst + off_up_srow, lw.ffn_up.s_row + r0, static_cast<size_t>(n_slice) * sizeof(uint16_t));
        }
        if (lw.ffn_up.rot_out > 1 && lw.ffn_up.eff_out_signs()) {
          std::memcpy(dst + off_up_osigns, lw.ffn_up.eff_out_signs() + (r0 / 32),
                      static_cast<size_t>((n_slice + 31) / 32) * sizeof(uint32_t));
        }
      }
    }
    if (!skip_dn_streams) {
      fitq::copy_packed_col_slice(
          lw.ffn_down, r0, n_slice,
          reinterpret_cast<uint32_t*>(dst + off_dn_streams),
          (lw.ffn_down.rot_in > 1 && lw.ffn_down.sign_in)
              ? reinterpret_cast<uint32_t*>(dst + off_dn_signin)
              : nullptr);
    } else if (lw.ffn_down.rot_in > 1 && lw.ffn_down.sign_in) {
      std::memcpy(dst + off_dn_signin, lw.ffn_down.sign_in + (r0 / 32),
                  static_cast<size_t>((n_slice + 31) / 32) * sizeof(uint32_t));
    }
  }
};

struct Fitq1LayerRuntime {
  // Norms & biases (VRAM)
  float* d_attn_norm = nullptr;
  float* d_attn_norm_bias = nullptr;
  float* d_q_norm = nullptr;
  float* d_k_norm = nullptr;
  float* d_post_attn_norm = nullptr;
  float* d_ffn_norm = nullptr;
  float* d_ffn_norm_bias = nullptr;
  float* d_post_ffn_norm = nullptr;
  float* d_layer_scalar = nullptr;
  float* d_bq = nullptr;
  float* d_bk = nullptr;
  float* d_bv = nullptr;
  float* d_bo = nullptr;
  float* d_b_ffn_gate = nullptr;
  float* d_b_ffn_up = nullptr;
  float* d_b_ffn_down = nullptr;

  // Optional custom RoPE inv_freq tables (`Linear`, `YaRN`, `LongRoPE` short/long)
  float* d_rope_inv_freq_short = nullptr;
  float* d_rope_inv_freq_long = nullptr;
  float rope_mscale_short = 1.0f;
  float rope_mscale_long = 1.0f;

  // Attention weights (VRAM)
  uint32_t* d_sign_in_qkv = nullptr;
  bool qkvg_share_rot = false;
  DevFitq1Mat wq, wk, wv, wqkv, wqkvg, wgate, wo;
  int qkvg_nseg = 0;
  int qkvg_end_row[4] = {0, 0, 0, 0};
  int qkvg_ldy[4] = {0, 0, 0, 0};
  uint8_t qkvg_seg_kind[4] = {0, 0, 0, 0};

  // Returns the representative input-rotation matrix when ALL attention input projections share the exact
  // same non-exact `(rot_in, sign_in)` — covers `wqkvg`, `wqkv`, AND mixed-code separate `wq/wk/wv`!
  const DevFitq1Mat* shared_attn_in_mat(bool k_eq_v, bool has_attn_gate) const {
    if (wqkvg.valid) return &wqkvg;
    if (wqkv.valid && qkvg_share_rot && !wqkv.is_exact &&
        (!has_attn_gate || !wgate.valid || !wgate.is_exact)) {
      return &wqkv;
    }
    if (wq.valid && qkvg_share_rot && !wq.is_exact &&
        (!wk.valid || !wk.is_exact) &&
        (k_eq_v || !wv.valid || !wv.is_exact) &&
        (!has_attn_gate || !wgate.valid || !wgate.is_exact)) {
      return &wq;
    }
    return nullptr;
  }

  // KV Cache (VRAM)
  int swa_ring_cap = 0;
  int kv_cap_tokens = 0;
  void* d_k_cache = nullptr;
  void* d_v_cache = nullptr;
  __half* d_k_scale = nullptr;
  __half* d_v_scale = nullptr;

  // FFN metadata (shared across VRAM / DMA / CPU slices!)
  int n_vram = 0;
  int n_dma = 0;
  int n_cpu = 0;
  bool ffn_uses_dev_mats = false;  // Full-VRAM non-packed Plain8 / Exact FFN fallback
  DevFitq1Mat ffn_gate_mat, ffn_up_mat, ffn_down_mat;
  bool gu_share_rot = false;
  uint32_t* d_ffn_gate_sign_in = nullptr;
  uint32_t* d_ffn_up_sign_in = nullptr;
  int ffn_gate_rot_in = 1;
  int ffn_up_rot_in = 1;

  uint8_t gate_code = 0, up_code = 0, dn_code = 0;
  float gate_unit = 0.0f, up_unit = 0.0f, dn_unit = 0.0f;
  int32_t gate_c256 = 0, up_c256 = 0, dn_c256 = 0;
  int gate_rot_out = 1, up_rot_out = 1, dn_rot_in = 1, dn_rot_out = 1;
  bool gate_has_osigns = false, up_has_osigns = false, dn_has_signin = false;

  // Shared Down row scale & output signs (full n_embd rows in VRAM + Host copy for CPU!)
  uint16_t* d_dn_s_row = nullptr;
  float* d_dn_s_row_f32 = nullptr;
  uint32_t* d_dn_out_signs = nullptr;
  std::vector<uint16_t> h_dn_s_row;
  std::vector<float> h_dn_s_row_f32;
  std::vector<uint32_t> h_dn_out_signs;

  // Static VRAM FFN slice [0 .. n_vram)
  uint8_t* d_vram_slab = nullptr;
  uint8_t* d_dn_u8 = nullptr;
  uint8_t* d_gu_u8 = nullptr;
  FfnSlabLayout vram_lo{};

  // Async PCIe DMA FFN slice [n_vram .. n_vram + n_dma)
  uint8_t* h_dma_slab = nullptr;
  size_t h_dma_alloc_bytes = 0;
  bool h_dma_registered = false;
  bool h_dma_cuda_host = false;
  FfnSlabLayout dma_lo{};

  // Dual-NUMA 24-Core AVX2 CPU + Prefill Streaming FFN slice [n_vram + n_dma .. n_ff)
  uint8_t* h_cpu_slab = nullptr;
  size_t h_cpu_alloc_bytes = 0;
  bool h_cpu_registered = false;
  bool h_cpu_cuda_host = false;
  FfnSlabLayout cpu_lo{};

  // Pre-unpacked row-major uint8_t CPU FFN weights (eliminates 100% of runtime SyAv/split-trellis decode!)
  // Striped across all active DRAM-owning NUMA nodes (e.g. Nodes {0, 2} on 2970WX) for full aggregate DDR4 bandwidth!
  uint8_t* h_cpu_u8_slab = nullptr;
  size_t h_cpu_u8_alloc_bytes = 0;
  size_t off_u8_gate = 0;
  size_t off_u8_up = 0;
  size_t off_u8_dn = 0;
  std::vector<uint8_t*> h_cpu_u8_stripe_slabs;
  std::vector<size_t> h_cpu_u8_stripe_bytes;
  std::vector<vx::dense_fitq1_cpu::DenseFfnNumaStripe> cpu_u8_stripes;
  std::vector<uint8_t*> h_cpu_fq2_stripe_slabs;
  std::vector<size_t> h_cpu_fq2_stripe_bytes;
  std::vector<vx::dense_fitq2_cpu::Fitq2NumaPackedStripe> cpu_fq2_stripes;

  // Optional Runtime LoRA adapter pairs per target projection (`y += scale * B(Ax)`)
  std::vector<DevFitq1LoraPair> lora[static_cast<size_t>(model::LoraTarget::Count)];
  bool has_qkv_lora = false;
  bool has_o_lora = false;
  bool has_ffn_in_lora = false;
  bool has_ffn_dn_lora = false;
};

class Fitq1EngineBackend final : public EngineBackend {
 public:
  Fitq1EngineBackend(const fitq::Fitq1DenseWeights& fw,
                     const plan::SplitPlan& sp,
                     const EngineConfig& c,
                     StageSlice stage = {})
      : spec_(fw.spec),
        plan_(sp),
        cfg_(c),
        stage_(stage),
        is_fitq2_(fw.is_fitq2),
        a8_block_size_(fw.a8_block_size),
        fitq_file_(fw.file),
        fitq2_file_(fw.file_v2),
        embed_rec_(fw.embed_rec),
        embed_rec_v2_(fw.embed_rec_v2) {
    stage_.l_begin = std::clamp(stage_.l_begin, 0, spec_.n_layer);
    stage_.l_end = (stage_.l_end < 0) ? spec_.n_layer : std::clamp(stage_.l_end, stage_.l_begin, spec_.n_layer);
    try {
      init(fw);
    } catch (...) {
      cleanup();
      throw;
    }
  }

  void init(const fitq::Fitq1DenseWeights& fw) {
    AXD_F1_CK(cudaSetDevice(cfg_.device));
    char pci_buf[64] = {};
    if (cudaDeviceGetPCIBusId(pci_buf, static_cast<int>(sizeof(pci_buf)), cfg_.device) == cudaSuccess) {
      dev_pci_bus_id_ = pci_buf;
    } else {
      (void)cudaGetLastError();
    }
    if (static_cast<int>(plan_.layers.size()) != spec_.n_layer) {
      vx::fail("Fitq1EngineBackend: split plan layer count {} != model n_layer {}",
               plan_.layers.size(), spec_.n_layer);
    }
    if (plan_.attn_layers_in_vram < spec_.n_layer ||
        plan_.pinned_head_vram_bytes < (spec_.bytes_head + spec_.bytes_norms)) {
      vx::fail("Fitq1EngineBackend: insufficient VRAM to keep output head and all {} attention layers resident "
               "(attn_in_vram={}/{}, head_vram={} MiB < {} MiB). Try smaller --ctx, --drafter none, or higher compression.",
               spec_.n_layer, plan_.attn_layers_in_vram, spec_.n_layer,
               plan_.pinned_head_vram_bytes / (1024 * 1024),
               (spec_.bytes_head + spec_.bytes_norms) / (1024 * 1024));
    }
    if (cfg_.engram_adapter != nullptr) {
      vx::fail("Fitq1EngineBackend: Engram adapter (.vxeg) is currently supported on GGUF backends only");
    }

    fitq1_a16_ = cfg_.exact_fp32_fitq || spec_.fitq1_force_a16;
    if (cfg_.kv_xq_bits != 0) {
      vx::fail("Fitq1EngineBackend: --kv-mode xq{} is currently supported on GGUF models only", cfg_.kv_xq_bits);
    }
    if (cfg_.kv_fp4) {
      for (int l = stage_.l_begin; l < stage_.l_end; ++l) {
        if ((spec_.layers[static_cast<size_t>(l)].head_dim % 32) != 0) {
          vx::fail("Fitq1EngineBackend: --kv-mode fp4 requires head_dim % 32 == 0 (layer {} has {})",
                   l, spec_.layers[static_cast<size_t>(l)].head_dim);
        }
      }
      kv_fp4_ = true;
      kv_int8_ = false;
    } else if (cfg_.kv_int8_override >= 0) {
      kv_int8_ = (cfg_.kv_int8_override != 0);
    } else {
      kv_int8_ = (!cfg_.exact_fp32_fitq) && plan_.opts.kv_fp8_or_q8;
    }

    AXD_F1_CK(cudaStreamCreateWithFlags(&compute_stream_, cudaStreamNonBlocking));
    AXD_F1_CK(cudaStreamCreateWithFlags(&dma_stream_, cudaStreamNonBlocking));
    AXD_F1_CK(cudaEventCreateWithFlags(&ev_embd_copied_, cudaEventDisableTiming));
    for (int i = 0; i < 2; ++i) {
      AXD_F1_CK(cudaEventCreateWithFlags(&ev_dma_ready_[i], cudaEventDisableTiming));
      AXD_F1_CK(cudaEventCreateWithFlags(&ev_dma_consumed_[i], cudaEventDisableTiming));
      AXD_F1_CK(cudaEventCreateWithFlags(&ev_pf_cpu_ready_[i], cudaEventDisableTiming));
      AXD_F1_CK(cudaEventCreateWithFlags(&ev_pf_cpu_consumed_[i], cudaEventDisableTiming));
    }

    bool any_cpu_a8_slice = false;
    for (int l = stage_.l_begin; l < stage_.l_end; ++l) {
      if (plan_.layers[static_cast<size_t>(l)].cpu_neurons() <= 0) continue;
      const auto& ls_l = spec_.layers[static_cast<size_t>(l)];
      const auto& lw_l = fw.layers[static_cast<size_t>(l)];
      const bool layer_a16 =
          use_a16_for_rot(lw_l.ffn_up.rot_in) ||
          use_a16_for_rot(lw_l.ffn_down.rot_in) ||
          (ls_l.has_ffn_gate && use_a16_for_rot(lw_l.ffn_gate.rot_in));
      if (!layer_a16) {
        any_cpu_a8_slice = true;
        break;
      }
    }
    if (any_cpu_a8_slice) {
      const int req_t = (cfg_.cpu_threads > 0) ? cfg_.cpu_threads : 0;
      if (is_fitq2_) {
        const int req_t_v2 = (req_t > 0) ? req_t : std::clamp(plan_.hw.cpu_workers, 1, 128);
        cpu_pool_v2_ = std::make_unique<vx::dense_fitq2_cpu::Fitq2DenseFfnCpuPool>(
            req_t_v2, vx::dense_fitq2_cpu::select_cpu_isa(), plan_.hw.active_numa_nodes);
      } else {
        cpu_pool_ = std::make_unique<vx::dense_fitq1_cpu::Fitq1DenseFfnCpuPool>(
            req_t, plan_.hw.active_numa_nodes, vx::dense_fitq1_cpu::select_cpu_isa());
      }
    }

    if (stage_.is_last) {
      d_output_norm_ = upload_fp32_vec(fw.output_norm);
      d_output_norm_bias_ = upload_fp32_vec(fw.output_norm_bias);
      head_ = upload_fitq1_mat(fw.head);
    }

    int pci_bus_id = 0;
    (void)cudaDeviceGetAttribute(&pci_bus_id, cudaDevAttrPciBusId, cfg_.device);
    int gpu_numa_node = -1;
    if (!plan_.hw.active_numa_nodes.empty()) {
      if (pci_bus_id >= 0x40 &&
          std::find(plan_.hw.active_numa_nodes.begin(), plan_.hw.active_numa_nodes.end(), 2) !=
              plan_.hw.active_numa_nodes.end()) {
        gpu_numa_node = 2;
      } else {
        gpu_numa_node = plan_.hw.active_numa_nodes.front();
      }
    }

    max_slots_ = std::clamp(cfg_.max_slots, 1, kMaxBatchSlots);
    slot_seq_len_.assign(static_cast<size_t>(max_slots_), 0);
    slot_max_seq_.assign(static_cast<size_t>(max_slots_), 0);
    prefill_tap_min_pos_per_slot_.assign(static_cast<size_t>(max_slots_), 0);
    uniform_swa_win_ = 0;
    size_t swa_kv_row_bytes = 0;
    for (int l = stage_.l_begin; l < stage_.l_end; ++l) {
      const auto& ls = spec_.layers[static_cast<size_t>(l)];
      if (ls.is_sliding) {
        uniform_swa_win_ = std::max(uniform_swa_win_, ls.sliding_window);
        const size_t kv_row =
            kv_fp4_ ? (static_cast<size_t>(ls.kv_dim() >> 1) * 2ull + static_cast<size_t>(ls.kv_dim() >> 5) * 4ull)
                    : (kv_int8_ ? (static_cast<size_t>(ls.kv_dim()) * 2ull + static_cast<size_t>(ls.n_head_kv) * 4ull)
                                : (static_cast<size_t>(ls.kv_dim()) * 4ull));
        swa_kv_row_bytes += kv_row;
      }
    }
    has_swa_layers_ = (uniform_swa_win_ > 0);
    use_paged_kv_ = (max_slots_ > 1) && (cfg_.paged_kv_pool_tokens > 0 || plan_.paged_kv_global_blocks > 0);

    int env_max_batch_req = 0;
    {
      const char* mb_env = std::getenv("AXD_MAX_BATCH");
      if (!mb_env || !*mb_env) mb_env = std::getenv("BXD_MAX_BATCH");
      if (!mb_env || !*mb_env) mb_env = std::getenv("VXD_MAX_BATCH");
      if (mb_env && *mb_env) {
        char* endp = nullptr;
        const long parsed = std::strtol(mb_env, &endp, 10);
        if (endp != mb_env && parsed > 0) {
          const int clamped = static_cast<int>(std::clamp<long>(parsed, 64l, 4096l));
          env_max_batch_req = std::max(64, (clamped / 64) * 64);
        }
      }
    }

    int swa_ring_slack = kPrefillChunkSize;
    if (has_swa_layers_ && !use_paged_kv_) {
      const bool planned_full_vram = (plan_.host_pinned_dma_bytes == 0 && plan_.host_avx2_ram_bytes == 0);
      int want_slack = kPrefillChunkSize;
      if (env_max_batch_req > kPrefillChunkSize) {
        want_slack = env_max_batch_req;
      } else if (env_max_batch_req == 0 && planned_full_vram) {
        want_slack = (max_slots_ > 1) ? 1024 : 4096;
      }
      if (want_slack > kPrefillChunkSize) {
        const uint64_t plan_reserved = plan_.drafter_vram_bytes + plan_.opts.vision_vram_bytes;
        const uint64_t extra_reserved = (cfg_.reserved_vram_after_engine > plan_reserved)
                                            ? (cfg_.reserved_vram_after_engine - plan_reserved)
                                            : 0ull;
        const uint64_t raw_spare = (plan_.usable_vram_budget > plan_.total_vram_used_bytes)
                                       ? (plan_.usable_vram_budget - plan_.total_vram_used_bytes)
                                       : 0ull;
        const uint64_t spare_vram = (raw_spare > extra_reserved) ? (raw_spare - extra_reserved) : 0ull;
        while (want_slack > kPrefillChunkSize) {
          const uint64_t extra_swa_bytes = static_cast<uint64_t>(want_slack - kPrefillChunkSize) *
                                           static_cast<uint64_t>(swa_kv_row_bytes) *
                                           static_cast<uint64_t>(max_slots_);
          const uint64_t act_guard = (want_slack >= 4096) ? (1920ull << 20)
                                                          : ((want_slack > 1024) ? (1024ull << 20) : (512ull << 20));
          if (spare_vram >= extra_swa_bytes + act_guard) break;
          want_slack = std::max(kPrefillChunkSize, (want_slack / 2) & ~63);
        }
        swa_ring_slack = want_slack;
      }
    }
    uniform_swa_ring_cap_ = (uniform_swa_win_ > 0) ? (uniform_swa_win_ + swa_ring_slack) : 0;
    uniform_swa_slot_stride_ = (uniform_swa_ring_cap_ > 0) ? (uniform_swa_ring_cap_ + kMaxSpecWindow + 8) : 0;
    uniform_glob_slot_stride_ = cfg_.max_context + kMaxSpecWindow + 8;

    if (use_paged_kv_) {
      bt_stride_ = (cfg_.max_context + kKvBlockSize - 1) / kKvBlockSize;
      const int req_glob_blks = (cfg_.paged_kv_pool_tokens > 0)
                                    ? ((cfg_.paged_kv_pool_tokens + kKvBlockSize - 1) / kKvBlockSize)
                                    : plan_.paged_kv_global_blocks;
      paged_glob_blocks_ = std::max(req_glob_blks, max_slots_ * 2);
      paged_glob_.init(paged_glob_blocks_, max_slots_);
      AXD_F1_CK(cudaMalloc(&d_block_tables_glob_, static_cast<size_t>(max_slots_) * bt_stride_ * sizeof(int32_t)));
      AXD_F1_CK(cudaMemset(d_block_tables_glob_, 0xFF, static_cast<size_t>(max_slots_) * bt_stride_ * sizeof(int32_t)));
      AXD_F1_CK(cudaMallocHost(&h_bt_glob_pin_, static_cast<size_t>(max_slots_) * bt_stride_ * sizeof(int32_t)));
      std::memset(h_bt_glob_pin_, 0xFF, static_cast<size_t>(max_slots_) * bt_stride_ * sizeof(int32_t));
      if (has_swa_layers_) {
        const int req_swa_blks = (plan_.paged_kv_swa_blocks > 0)
                                     ? plan_.paged_kv_swa_blocks
                                     : std::max(paged_glob_blocks_,
                                                max_slots_ * ((uniform_swa_ring_cap_ + kKvBlockSize - 1) / kKvBlockSize));
        paged_swa_blocks_ = std::max(req_swa_blks, max_slots_ * 2);
        paged_swa_.init(paged_swa_blocks_, max_slots_);
        AXD_F1_CK(cudaMalloc(&d_block_tables_swa_, static_cast<size_t>(max_slots_) * bt_stride_ * sizeof(int32_t)));
        AXD_F1_CK(cudaMemset(d_block_tables_swa_, 0xFF, static_cast<size_t>(max_slots_) * bt_stride_ * sizeof(int32_t)));
        AXD_F1_CK(cudaMallocHost(&h_bt_swa_pin_, static_cast<size_t>(max_slots_) * bt_stride_ * sizeof(int32_t)));
        std::memset(h_bt_swa_pin_, 0xFF, static_cast<size_t>(max_slots_) * bt_stride_ * sizeof(int32_t));
      }
      h_bt_stage_.assign(static_cast<size_t>(bt_stride_), -1);
    }

    layers_.resize(static_cast<size_t>(spec_.n_layer));
    size_t max_dma_slab_bytes = 0;
    size_t max_cpu_slab_bytes = 0;
    bool any_unregistered_pf = false;
    int max_ffn_slice = 0;

    // Pre-unpack budget for zero-decode row-major uint8_t CPU FFN weights (requires >= 8 GiB headroom).
    const bool disable_unpack_u8 = []() {
      const char* e = std::getenv("AXD_DISABLE_UNPACK_U8");
      return e && e[0] == '1';
    }();
    const bool has_avx2_pool =
        (cpu_pool_ && cpu_pool_->isa() == vx::dense_fitq1_cpu::CpuIsa::Avx2) ||
        (cpu_pool_v2_ && cpu_pool_v2_->isa() == vx::dense_fitq2_cpu::CpuIsa::Avx2);
    uint64_t unpack_u8_budget = 0;
    if (!disable_unpack_u8 && !fitq1_a16_ && has_avx2_pool) {
      const auto hm = vx::platform::memory_info();
      uint64_t avail_ram = (hm.available > 0) ? hm.available : plan_.hw.host_ram_avail_bytes;
      if (hm.commit_limit > 0) avail_ram = std::min(avail_ram, hm.commit_avail);
      const uint64_t wddm_commit = plan_.hw.is_wddm ? plan_.total_vram_used_bytes : 0ull;
      const uint64_t keep_free = (plan_.hw.is_wddm ? (4ull << 30) : (8ull << 30)) + wddm_commit +
                                 plan_.host_pinned_dma_bytes + plan_.host_avx2_ram_bytes +
                                 plan_.host_embd_ple_bytes;
      if (avail_ram > keep_free) unpack_u8_budget = avail_ram - keep_free;
    }
    const int unpack_threads = cpu_pool_ ? std::max(1, cpu_pool_->num_threads()) : 0;
    GpuUnpackPolicy gpu_unpack_pol{};
    if (!fitq1_a16_ && !is_fitq2_) {
      const GpuUnpackPolicy cand_pol = load_gpu_unpack_policy();
      if (cand_pol.enabled()) {
        if (vx::dense_fitq1::fitq1_plain8_scaled_supported()) {
          gpu_unpack_pol = cand_pol;
        } else {
          std::printf("[FITQ1-GPU-UNPACK] disabled on device %d (requires Ampere sm_80+; keeping packed weights)\n",
                      cfg_.device);
        }
      }
    }
    int64_t gpu_unpack_rem = gpu_unpack_pol.budget_bytes;
    int gpu_unpack_cnt = 0;
    int64_t gpu_unpack_added = 0;
    int gpu_unpack_t5_gu_cnt = 0;

    for (int l = stage_.l_begin; l < stage_.l_end; ++l) {
      const auto& ls = spec_.layers[static_cast<size_t>(l)];
      const auto& lw = fw.layers[static_cast<size_t>(l)];
      const auto& lp = plan_.layers[static_cast<size_t>(l)];
      auto& rt = layers_[static_cast<size_t>(l)];

      max_q_dim_ = std::max(max_q_dim_, ls.q_dim());
      max_kv_dim_ = std::max(max_kv_dim_, ls.kv_dim());
      max_n_ff_ = std::max(max_n_ff_, ls.n_ff);

      rt.d_attn_norm = upload_fp32_vec(lw.attn_norm);
      rt.d_attn_norm_bias = upload_fp32_vec(lw.attn_norm_bias);
      rt.d_q_norm = upload_fp32_vec(lw.q_norm);
      rt.d_k_norm = upload_fp32_vec(lw.k_norm);
      rt.d_post_attn_norm = upload_fp32_vec(lw.post_attn_norm);
      rt.d_ffn_norm = upload_fp32_vec(lw.ffn_norm);
      rt.d_ffn_norm_bias = upload_fp32_vec(lw.ffn_norm_bias);
      rt.d_post_ffn_norm = upload_fp32_vec(lw.post_ffn_norm);
      if (lw.has_layer_scalar) {
        std::vector<float> sv(1, lw.layer_scalar);
        rt.d_layer_scalar = upload_fp32_vec(sv);
      }
      rt.d_bq = upload_fp32_vec(lw.bq);
      rt.d_bk = upload_fp32_vec(lw.bk);
      rt.d_bv = upload_fp32_vec(lw.bv);
      rt.d_bo = upload_fp32_vec(lw.bo);
      rt.d_b_ffn_gate = upload_fp32_vec(lw.b_ffn_gate);
      rt.d_b_ffn_up = upload_fp32_vec(lw.b_ffn_up);
      rt.d_b_ffn_down = upload_fp32_vec(lw.b_ffn_down);

      if (ls.needs_custom_rope_table() && ls.rope_dim > 0 && ls.rope_base > 0.0f) {
        std::vector<float> inv_s;
        model::compute_rope_inv_freq(ls, 1, inv_s, rt.rope_mscale_short);
        rt.d_rope_inv_freq_short = upload_fp32_vec(inv_s);
        if (ls.rope_scaling_kind == model::RopeScalingKind::LongRoPE && !ls.rope_long_factor.empty()) {
          std::vector<float> inv_l;
          model::compute_rope_inv_freq(ls, ls.rope_llama3_orig_ctx + 1, inv_l, rt.rope_mscale_long);
          rt.d_rope_inv_freq_long = upload_fp32_vec(inv_l);
          has_long_rope_ = true;
        } else {
          rt.rope_mscale_long = rt.rope_mscale_short;
        }
      }

      // Attention projections (fused `wqkv` OR separate `wq/wk/wv/wgate` sharing `d_sign_in_qkv` when identical)
      if (lw.wqkv.valid()) {
        any_fused_qkv_ = true;
        max_qkv_dim_ = std::max(max_qkv_dim_, lw.wqkv.nrows);
        if (lw.wqkv.sign_in && lw.wqkv.rot_in > 1) {
          rt.d_sign_in_qkv = upload_dev_array(lw.wqkv.sign_in, static_cast<size_t>((lw.wqkv.ncols + 31) / 32));
        }
        rt.wqkv = upload_fitq1_mat(lw.wqkv, rt.d_sign_in_qkv);
        rt.qkvg_share_rot = (!lw.wgate.valid()) ||
                            (lw.wgate.rot_in == lw.wqkv.rot_in && lw.wgate.sign_in_name == lw.wqkv.sign_in_name);
        if (lw.wgate.valid()) rt.wgate = upload_fitq1_mat(lw.wgate, rt.qkvg_share_rot ? rt.d_sign_in_qkv : nullptr);
      } else {
        if (lw.wq.sign_in && lw.wq.rot_in > 1) {
          rt.d_sign_in_qkv = upload_dev_array(lw.wq.sign_in, static_cast<size_t>((lw.wq.ncols + 31) / 32));
        }
        auto same_q_rot = [&](const fitq::Fitq1MatrixView& m) {
          if (!m.valid()) return true;
          return (m.rot_in == lw.wq.rot_in) && (m.sign_in_name == lw.wq.sign_in_name);
        };
        rt.qkvg_share_rot = same_q_rot(lw.wk) && same_q_rot(lw.wv) && same_q_rot(lw.wgate);

        const fitq::Fitq1MatrixView* qkvg_mats[4] = {};
        uint8_t qkvg_kinds[4] = {};
        int qkvg_cnt = 0;
        if (lw.wq.valid()) { qkvg_mats[qkvg_cnt] = &lw.wq; qkvg_kinds[qkvg_cnt++] = 0; }
        if (lw.wk.valid()) { qkvg_mats[qkvg_cnt] = &lw.wk; qkvg_kinds[qkvg_cnt++] = 1; }
        if (!ls.k_eq_v && lw.wv.valid()) { qkvg_mats[qkvg_cnt] = &lw.wv; qkvg_kinds[qkvg_cnt++] = 2; }
        if (ls.has_attn_gate && lw.wgate.valid()) { qkvg_mats[qkvg_cnt] = &lw.wgate; qkvg_kinds[qkvg_cnt++] = 3; }

        bool can_fuse_qkvg = (qkvg_cnt >= 2) && rt.qkvg_share_rot && qkvg_mats[0]->is_packed();
        if (can_fuse_qkvg) {
          const auto& m0 = *qkvg_mats[0];
          const bool os0 = (m0.rot_out > 1 && m0.eff_out_signs() != nullptr);
          for (int i = 0; i < qkvg_cnt; ++i) {
            const auto& mi = *qkvg_mats[i];
            const bool osi = (mi.rot_out > 1 && mi.eff_out_signs() != nullptr);
            if (!mi.is_packed() || mi.code != m0.code || mi.ncols != m0.ncols ||
                mi.unit != m0.unit || mi.c256 != m0.c256 || mi.rot_out != m0.rot_out ||
                ((mi.nrows & 127) != 0) ||
                (mi.rot_out > 1 && (mi.nrows % mi.rot_out) != 0) ||
                (osi != os0)) {
              can_fuse_qkvg = false;
              break;
            }
          }
        }
        if (can_fuse_qkvg) {
          rt.wqkvg = upload_fused_packed_mats(qkvg_mats, qkvg_cnt, rt.d_sign_in_qkv);
          rt.qkvg_nseg = qkvg_cnt;
          int cum_rows = 0;
          for (int i = 0; i < qkvg_cnt; ++i) {
            cum_rows += qkvg_mats[i]->nrows;
            rt.qkvg_end_row[i] = cum_rows;
            rt.qkvg_ldy[i] = qkvg_mats[i]->nrows;
            rt.qkvg_seg_kind[i] = qkvg_kinds[i];
          }
        } else {
          rt.wq = upload_fitq1_mat(lw.wq, rt.d_sign_in_qkv);
          rt.wk = upload_fitq1_mat(lw.wk, same_q_rot(lw.wk) ? rt.d_sign_in_qkv : nullptr);
          if (lw.wv.valid()) rt.wv = upload_fitq1_mat(lw.wv, same_q_rot(lw.wv) ? rt.d_sign_in_qkv : nullptr);
          if (lw.wgate.valid()) rt.wgate = upload_fitq1_mat(lw.wgate, same_q_rot(lw.wgate) ? rt.d_sign_in_qkv : nullptr);
        }
      }
      rt.wo = upload_fitq1_mat(lw.wo);
      if (gpu_unpack_pol.enabled() && gpu_unpack_pol.unpack_attn) {
        try_gpu_unpack_dev_mat(rt.wqkvg, gpu_unpack_pol, gpu_unpack_rem, compute_stream_, gpu_unpack_cnt, gpu_unpack_added);
        try_gpu_unpack_dev_mat(rt.wo, gpu_unpack_pol, gpu_unpack_rem, compute_stream_, gpu_unpack_cnt, gpu_unpack_added);
      }

      // KV Cache allocation (NVFP4+FWHT32 OR INT8+FP16 scales OR FP16), Contiguous OR Dynamic Paged Pool!
      rt.swa_ring_cap = ls.is_sliding ? uniform_swa_ring_cap_ : 0;
      rt.kv_cap_tokens = ls.is_sliding ? uniform_swa_slot_stride_ : uniform_glob_slot_stride_;
      const size_t total_kv_rows =
          use_paged_kv_
              ? (static_cast<size_t>(ls.is_sliding ? paged_swa_blocks_ : paged_glob_blocks_) * kKvBlockSize +
                 static_cast<size_t>(max_slots_) * kMaxSpecWindow)
              : (static_cast<size_t>(max_slots_) * static_cast<size_t>(rt.kv_cap_tokens));
      const size_t kv_bytes = kv_fp4_
                                  ? (total_kv_rows * static_cast<size_t>(ls.kv_dim() >> 1))
                                  : (total_kv_rows * static_cast<size_t>(ls.kv_dim()) *
                                     (kv_int8_ ? sizeof(int8_t) : sizeof(__half)));
      AXD_F1_CK(cudaMalloc(&rt.d_k_cache, kv_bytes));
      AXD_F1_CK(cudaMemset(rt.d_k_cache, 0, kv_bytes));
      // Even on Gemma 4 Global `k_eq_v` layers, K stores p-RoPE(k_norm(k_raw)) while V stores
      // weightless RMSNorm(k_raw), so V MUST have its own cache & scale buffer!
      AXD_F1_CK(cudaMalloc(&rt.d_v_cache, kv_bytes));
      AXD_F1_CK(cudaMemset(rt.d_v_cache, 0, kv_bytes));
      if (kv_fp4_ || kv_int8_) {
        const size_t sc_per_row = kv_fp4_ ? static_cast<size_t>(ls.kv_dim() >> 5)
                                          : static_cast<size_t>(ls.n_head_kv);
        const size_t sc_bytes = total_kv_rows * sc_per_row * sizeof(__half);
        AXD_F1_CK(cudaMalloc(&rt.d_k_scale, sc_bytes));
        AXD_F1_CK(cudaMemset(rt.d_k_scale, 0, sc_bytes));
        AXD_F1_CK(cudaMalloc(&rt.d_v_scale, sc_bytes));
        AXD_F1_CK(cudaMemset(rt.d_v_scale, 0, sc_bytes));
      }

      // FFN 3-Way Horizontal Split (aligned to `lw.ffn_rot_align` = 512 on Muse-Glimmer!)
      rt.n_vram = lp.vram_neurons();
      rt.n_dma = lp.dma_neurons();
      rt.n_cpu = lp.cpu_neurons();
      if (rt.n_vram + rt.n_dma + rt.n_cpu != ls.n_ff) {
        vx::fail("Fitq1EngineBackend: layer {} split sum ({}+{}+{}) != n_ff={}",
                 l, rt.n_vram, rt.n_dma, rt.n_cpu, ls.n_ff);
      }
      const bool ffn_all_packed = lw.ffn_up.is_packed() && lw.ffn_down.is_packed() &&
                                  (!ls.has_ffn_gate || lw.ffn_gate.is_packed());
      if (!ffn_all_packed) {
        if (rt.n_dma > 0 || rt.n_cpu > 0) {
          vx::fail("Fitq1EngineBackend: layer {} has non-packed FFN (Plain8/Exact) which requires Full-VRAM", l);
        }
        rt.ffn_uses_dev_mats = true;
        max_ffn_slice = std::max(max_ffn_slice, ls.n_ff);
        if (ls.has_ffn_gate) rt.ffn_gate_mat = upload_fitq1_mat(lw.ffn_gate);
        rt.ffn_up_mat = upload_fitq1_mat(lw.ffn_up);
        rt.ffn_down_mat = upload_fitq1_mat(lw.ffn_down);
        continue;
      }
      if ((rt.n_vram % lw.ffn_rot_align) != 0 || (rt.n_dma % lw.ffn_rot_align) != 0 ||
          (rt.n_cpu % lw.ffn_rot_align) != 0) {
        vx::fail("Fitq1EngineBackend: layer {} split ({}/{}/{}) not aligned to ffn_rot_align={}",
                 l, rt.n_vram, rt.n_dma, rt.n_cpu, lw.ffn_rot_align);
      }
      if (rt.n_dma > 0 || rt.n_cpu > 0) any_offload_ = true;
      max_ffn_slice = std::max({max_ffn_slice, rt.n_vram, rt.n_dma, rt.n_cpu});

      const fitq::Fitq1MatrixView& ffn_in_ref = ls.has_ffn_gate ? lw.ffn_gate : lw.ffn_up;
      rt.gate_code = ls.has_ffn_gate ? lw.ffn_gate.code : 0;
      rt.up_code = lw.ffn_up.code;
      rt.dn_code = lw.ffn_down.code;
      rt.gate_unit = ls.has_ffn_gate ? lw.ffn_gate.unit : 0.0f;
      rt.up_unit = lw.ffn_up.unit;
      rt.dn_unit = lw.ffn_down.unit;
      rt.gate_c256 = ls.has_ffn_gate ? lw.ffn_gate.c256 : 0;
      rt.up_c256 = lw.ffn_up.c256;
      rt.dn_c256 = lw.ffn_down.c256;
      rt.gate_rot_out = ls.has_ffn_gate ? lw.ffn_gate.rot_out : 1;
      rt.up_rot_out = lw.ffn_up.rot_out;
      rt.dn_rot_in = lw.ffn_down.rot_in;
      rt.dn_rot_out = lw.ffn_down.rot_out;
      rt.gate_has_osigns = (ls.has_ffn_gate && lw.ffn_gate.rot_out > 1 && lw.ffn_gate.eff_out_signs() != nullptr);
      rt.up_has_osigns = (lw.ffn_up.rot_out > 1 && lw.ffn_up.eff_out_signs() != nullptr);
      rt.dn_has_signin = (lw.ffn_down.rot_in > 1 && lw.ffn_down.sign_in != nullptr);

      rt.ffn_gate_rot_in = ffn_in_ref.rot_in;
      rt.ffn_up_rot_in = lw.ffn_up.rot_in;
      rt.gu_share_rot = (!ls.has_ffn_gate) ||
                        ((lw.ffn_gate.rot_in == lw.ffn_up.rot_in) &&
                         (lw.ffn_gate.sign_in_name == lw.ffn_up.sign_in_name));
      if (ffn_in_ref.sign_in && ffn_in_ref.rot_in > 1) {
        rt.d_ffn_gate_sign_in = upload_dev_array(ffn_in_ref.sign_in, static_cast<size_t>((spec_.n_embd + 31) / 32));
      }
      if (!rt.gu_share_rot && lw.ffn_up.sign_in && lw.ffn_up.rot_in > 1) {
        rt.d_ffn_up_sign_in = upload_dev_array(lw.ffn_up.sign_in, static_cast<size_t>((spec_.n_embd + 31) / 32));
      }

      if (is_fitq2_) {
        rt.d_dn_s_row_f32 = upload_dev_array(lw.ffn_down.eff_s_row_f32(), static_cast<size_t>(spec_.n_embd));
        rt.h_dn_s_row_f32.assign(lw.ffn_down.eff_s_row_f32(), lw.ffn_down.eff_s_row_f32() + spec_.n_embd);
      } else {
        rt.d_dn_s_row = upload_dev_array(lw.ffn_down.s_row, static_cast<size_t>(spec_.n_embd));
        rt.h_dn_s_row.assign(lw.ffn_down.s_row, lw.ffn_down.s_row + spec_.n_embd);
      }
      if (lw.ffn_down.eff_out_signs() && lw.ffn_down.rot_out > 1) {
        const size_t n_os = static_cast<size_t>((spec_.n_embd + 31) / 32);
        rt.d_dn_out_signs = upload_dev_array(lw.ffn_down.eff_out_signs(), n_os);
        rt.h_dn_out_signs.assign(lw.ffn_down.eff_out_signs(), lw.ffn_down.eff_out_signs() + n_os);
      }

      // 1) Static VRAM FFN slice [0 .. n_vram)
      if (rt.n_vram > 0) {
        const bool full_vram_ffn = (rt.n_dma == 0 && rt.n_cpu == 0);
        bool unpack_dn = false;
        bool unpack_gu = false;
        if (full_vram_ffn && gpu_unpack_pol.enabled()) {
          if (gpu_unpack_pol.unpack_dn && !use_a16_for_rot(rt.dn_rot_in) &&
              gpu_unpack_pol.wants(rt.dn_code) &&
              (spec_.n_embd & 127) == 0 && (rt.n_vram & 63) == 0 &&
              (rt.dn_rot_out == 1 || rt.dn_rot_out == 128)) {
            const size_t raw_b = static_cast<size_t>(spec_.n_embd) * static_cast<size_t>(rt.n_vram);
            const size_t pk_b = packed_mat_stream_bytes(rt.dn_code, spec_.n_embd, rt.n_vram);
            const int64_t net = static_cast<int64_t>(raw_b) - static_cast<int64_t>(pk_b);
            if (net <= gpu_unpack_rem) {
              unpack_dn = true;
              gpu_unpack_rem -= net;
              gpu_unpack_added += net;
              ++gpu_unpack_cnt;
            }
          }
          const bool want_gu_code = gpu_unpack_pol.wants(rt.gate_code) ||
                                    (rt.gate_code == vx::dense_fitq1::kCodeT5 &&
                                     gpu_unpack_t5_gu_cnt < gpu_unpack_pol.t5_gu_layers);
          if (gpu_unpack_pol.unpack_gu && ls.has_ffn_gate &&
              !use_a16_for_rot(rt.ffn_gate_rot_in) && !use_a16_for_rot(rt.ffn_up_rot_in) &&
              lw.ffn_gate.code == lw.ffn_up.code && want_gu_code &&
              (rt.n_vram & 127) == 0 && (spec_.n_embd & 63) == 0 &&
              lw.ffn_gate.unit == lw.ffn_up.unit && lw.ffn_gate.c256 == lw.ffn_up.c256 &&
              lw.ffn_gate.rot_out == lw.ffn_up.rot_out && (rt.gate_rot_out == 1 || rt.gate_rot_out == 128) &&
              rt.gu_share_rot && (rt.gate_has_osigns == rt.up_has_osigns) &&
              FfnSlabLayout::compute(lw, rt.n_vram).gu_fused_ok) {
            const size_t raw_b = static_cast<size_t>(2 * rt.n_vram) * static_cast<size_t>(spec_.n_embd);
            const size_t pk_b = packed_mat_stream_bytes(rt.gate_code, 2 * rt.n_vram, spec_.n_embd);
            const int64_t net = static_cast<int64_t>(raw_b) - static_cast<int64_t>(pk_b);
            if (net <= gpu_unpack_rem) {
              unpack_gu = true;
              gpu_unpack_rem -= net;
              gpu_unpack_added += net;
              ++gpu_unpack_cnt;
              if (rt.gate_code == vx::dense_fitq1::kCodeT5) ++gpu_unpack_t5_gu_cnt;
            }
          }
        }
        rt.vram_lo = FfnSlabLayout::compute(lw, rt.n_vram, unpack_dn, unpack_gu);
        std::vector<uint8_t> tmp(rt.vram_lo.total_bytes, 0);
        rt.vram_lo.pack_from_layer(lw, 0, rt.n_vram, tmp.data(), unpack_dn, unpack_gu);
        rt.d_vram_slab = static_cast<uint8_t*>(cuda_alloc_padded(rt.vram_lo.total_bytes));
        AXD_F1_CK(cudaMemcpy(rt.d_vram_slab, tmp.data(), rt.vram_lo.total_bytes, cudaMemcpyHostToDevice));
        if (unpack_dn) {
          const size_t pk_b = fitq::packed_col_slice_streams_bytes(lw.ffn_down, rt.n_vram);
          ScopedCudaFree pk_guard{cuda_alloc_padded(pk_b)};
          uint32_t* d_pk = static_cast<uint32_t*>(pk_guard.ptr);
          AXD_F1_CK(cudaMemcpy(d_pk, lw.ffn_down.streams, pk_b, cudaMemcpyHostToDevice));
          rt.d_dn_u8 = static_cast<uint8_t*>(cuda_alloc_padded(static_cast<size_t>(spec_.n_embd) * rt.n_vram));
          vx::dense_fitq1::launch_m5_fitq1_unpack_to_u8(rt.dn_code, d_pk, spec_.n_embd, rt.n_vram, rt.d_dn_u8, compute_stream_);
          AXD_F1_CK(cudaStreamSynchronize(compute_stream_));
        }
        if (unpack_gu) {
          const size_t g_pk_b = fitq::packed_row_slice_streams_bytes(lw.ffn_gate, rt.n_vram);
          const size_t u_pk_b = fitq::packed_row_slice_streams_bytes(lw.ffn_up, rt.n_vram);
          ScopedCudaFree pk_guard{cuda_alloc_padded(g_pk_b + u_pk_b)};
          uint8_t* d_pk = static_cast<uint8_t*>(pk_guard.ptr);
          AXD_F1_CK(cudaMemcpy(d_pk, lw.ffn_gate.streams, g_pk_b, cudaMemcpyHostToDevice));
          AXD_F1_CK(cudaMemcpy(d_pk + g_pk_b, lw.ffn_up.streams, u_pk_b, cudaMemcpyHostToDevice));
          rt.d_gu_u8 = static_cast<uint8_t*>(cuda_alloc_padded(static_cast<size_t>(2 * rt.n_vram) * spec_.n_embd));
          vx::dense_fitq1::launch_m5_fitq1_unpack_to_u8(rt.gate_code, reinterpret_cast<const uint32_t*>(d_pk),
                                                        2 * rt.n_vram, spec_.n_embd, rt.d_gu_u8, compute_stream_);
          AXD_F1_CK(cudaStreamSynchronize(compute_stream_));
        }
      }

      // 2) Async PCIe DMA FFN slice [n_vram .. n_vram + n_dma)
      if (rt.n_dma > 0) {
        rt.dma_lo = FfnSlabLayout::compute(lw, rt.n_dma);
        rt.h_dma_alloc_bytes = rt.dma_lo.total_bytes + 64;
        rt.h_dma_slab = kern::cpu::alloc_numa_bytes(rt.h_dma_alloc_bytes, gpu_numa_node);
        if (cudaHostRegister(rt.h_dma_slab, rt.h_dma_alloc_bytes, cudaHostRegisterDefault) == cudaSuccess) {
          rt.h_dma_registered = true;
        } else {
          (void)cudaGetLastError();
          kern::cpu::free_numa_bytes(rt.h_dma_slab, rt.h_dma_alloc_bytes);
          rt.h_dma_slab = nullptr;
          AXD_F1_CK(cudaMallocHost(&rt.h_dma_slab, rt.h_dma_alloc_bytes));
          rt.h_dma_cuda_host = true;
        }
        std::memset(rt.h_dma_slab, 0, rt.h_dma_alloc_bytes);
        rt.dma_lo.pack_from_layer(lw, rt.n_vram, rt.n_dma, rt.h_dma_slab);
        max_dma_slab_bytes = std::max(max_dma_slab_bytes, rt.dma_lo.total_bytes);
      }

      // 3) Dual-NUMA 24-Core AVX2 CPU + Prefill Streaming FFN slice [n_vram + n_dma .. n_ff)
      if (rt.n_cpu > 0) {
        rt.cpu_lo = FfnSlabLayout::compute(lw, rt.n_cpu, false, false, /*allow_gu_fuse=*/!is_fitq2_);
        rt.h_cpu_alloc_bytes = rt.cpu_lo.total_bytes + 64;
        const int cpu_node = (!plan_.hw.active_numa_nodes.empty())
                                 ? plan_.hw.active_numa_nodes[static_cast<size_t>(l) % plan_.hw.active_numa_nodes.size()]
                                 : -1;
        rt.h_cpu_slab = (is_fitq2_ && plan_.hw.active_numa_nodes.size() >= 2)
                            ? kern::cpu::alloc_numa_interleaved_bytes(rt.h_cpu_alloc_bytes, plan_.hw.active_numa_nodes)
                            : kern::cpu::alloc_numa_bytes(rt.h_cpu_alloc_bytes, cpu_node);
        if (cudaHostRegister(rt.h_cpu_slab, rt.h_cpu_alloc_bytes, cudaHostRegisterDefault) == cudaSuccess) {
          rt.h_cpu_registered = true;
          ++stats_.pf_pinned_layers;
        } else {
          (void)cudaGetLastError();
          rt.h_cpu_registered = false;
          any_unregistered_pf = true;
        }
        std::memset(rt.h_cpu_slab, 0, rt.h_cpu_alloc_bytes);
        rt.cpu_lo.pack_from_layer(lw, rt.n_vram + rt.n_dma, rt.n_cpu, rt.h_cpu_slab);
        max_cpu_slab_bytes = std::max(max_cpu_slab_bytes, rt.cpu_lo.total_bytes);

        // Pre-unpack compressed FITQ 1.0 tiles into NUMA-local row-major uint8_t for zero-decode AVX2 GEMM!
        // Stripe across all DRAM-owning NUMA nodes when >= 2 active nodes exist (doubles aggregate DDR4 bandwidth on 2970WX!).
        // Skip layers that require A16 (FP32) since their CPU slab streams over PCIe DMA to GPU A16 kernels.
        const size_t u8_mat_bytes = align64(static_cast<size_t>(rt.n_cpu) * static_cast<size_t>(spec_.n_embd));
        const int n_numa_nodes = static_cast<int>(plan_.hw.active_numa_nodes.size());
        const int p2_align = std::max(128, rt.dn_rot_out);
        const bool can_stripe_numa =
            (n_numa_nodes >= 2) && (n_numa_nodes <= 8) &&
            (rt.n_cpu >= 16 * n_numa_nodes) && ((rt.n_cpu & 15) == 0) &&
            (spec_.n_embd >= p2_align * n_numa_nodes) && ((spec_.n_embd % p2_align) == 0);
        const size_t u8_total = u8_mat_bytes * 3u + static_cast<size_t>(std::max(1, n_numa_nodes)) * 256u;
        // FITQ 2.0 NUMA-local packed stripes (1 MPOL_BIND slab per active NUMA node -> 0% cross-socket DRAM traffic!).
        if (is_fitq2_ && cpu_pool_v2_ && !layer_ffn_requires_gpu_a16(ls, rt) &&
            n_numa_nodes >= 2 && n_numa_nodes <= 16 &&
            ((rt.n_cpu & 15) == 0) && ((spec_.n_embd & 15) == 0) &&
            (rt.n_cpu / 16 >= n_numa_nodes) && (spec_.n_embd / 16 >= n_numa_nodes) &&
            unpack_u8_budget >= rt.cpu_lo.total_bytes) {
          const auto* g_sp = ls.has_ffn_gate ? vx::fitq2::fitq2_code_spec(static_cast<vx::fitq2::Fitq2Code>(rt.gate_code)) : nullptr;
          const auto* u_sp = vx::fitq2::fitq2_code_spec(static_cast<vx::fitq2::Fitq2Code>(rt.up_code));
          const auto* d_sp = vx::fitq2::fitq2_code_spec(static_cast<vx::fitq2::Fitq2Code>(rt.dn_code));
          if (u_sp && d_sp && (!ls.has_ffn_gate || g_sp)) {
            const int kt_in = spec_.n_embd / 16;
            const int nt_p1 = rt.n_cpu / 16;
            const int kt_dn = rt.n_cpu / 16;
            const int nt_p2 = spec_.n_embd / 16;
            const uint32_t* g_src = ls.has_ffn_gate
                                        ? reinterpret_cast<const uint32_t*>(rt.h_cpu_slab + rt.cpu_lo.off_gate_streams)
                                        : nullptr;
            const uint32_t* u_src = reinterpret_cast<const uint32_t*>(rt.h_cpu_slab + rt.cpu_lo.off_up_streams);
            const uint32_t* d_src = reinterpret_cast<const uint32_t*>(rt.h_cpu_slab + rt.cpu_lo.off_dn_streams);
            bool ok_all = true;
            size_t total_alloc = 0;
            rt.h_cpu_fq2_stripe_slabs.assign(static_cast<size_t>(n_numa_nodes), nullptr);
            rt.h_cpu_fq2_stripe_bytes.assign(static_cast<size_t>(n_numa_nodes), 0);
            rt.cpu_fq2_stripes.resize(static_cast<size_t>(n_numa_nodes));
            for (int s = 0; s < n_numa_nodes; ++s) {
              const int node = plan_.hw.active_numa_nodes[static_cast<size_t>(s)];
              const int p1_nt0 = (nt_p1 * s) / n_numa_nodes;
              const int p1_nt1 = (nt_p1 * (s + 1)) / n_numa_nodes;
              const int p2_nt0 = (nt_p2 * s) / n_numa_nodes;
              const int p2_nt1 = (nt_p2 * (s + 1)) / n_numa_nodes;
              const int p1_cnt = p1_nt1 - p1_nt0;
              const int p2_cnt = p2_nt1 - p2_nt0;
              const size_t g_b = ls.has_ffn_gate
                                     ? align64(static_cast<size_t>(kt_in) * static_cast<size_t>(p1_cnt) * static_cast<size_t>(g_sp->W) * sizeof(uint32_t))
                                     : 0u;
              const size_t u_b = align64(static_cast<size_t>(kt_in) * static_cast<size_t>(p1_cnt) * static_cast<size_t>(u_sp->W) * sizeof(uint32_t));
              const size_t d_b = align64(static_cast<size_t>(kt_dn) * static_cast<size_t>(p2_cnt) * static_cast<size_t>(d_sp->W) * sizeof(uint32_t));
              const size_t s_tot = g_b + u_b + d_b + 64u;
              uint8_t* slab = kern::cpu::alloc_numa_bytes(s_tot, node);
              if (!slab) {
                ok_all = false;
                break;
              }
              rt.h_cpu_fq2_stripe_slabs[static_cast<size_t>(s)] = slab;
              rt.h_cpu_fq2_stripe_bytes[static_cast<size_t>(s)] = s_tot;
              total_alloc += s_tot;
              uint32_t* g_dst = ls.has_ffn_gate ? reinterpret_cast<uint32_t*>(slab) : nullptr;
              uint32_t* u_dst = reinterpret_cast<uint32_t*>(slab + g_b);
              uint32_t* d_dst = reinterpret_cast<uint32_t*>(slab + g_b + u_b);
              if (ls.has_ffn_gate) {
                const size_t row_words = static_cast<size_t>(p1_cnt) * static_cast<size_t>(g_sp->W);
                for (int kt = 0; kt < kt_in; ++kt) {
                  std::memcpy(g_dst + static_cast<size_t>(kt) * row_words,
                              g_src + (static_cast<size_t>(kt) * static_cast<size_t>(nt_p1) + static_cast<size_t>(p1_nt0)) * static_cast<size_t>(g_sp->W),
                              row_words * sizeof(uint32_t));
                }
              }
              {
                const size_t row_words = static_cast<size_t>(p1_cnt) * static_cast<size_t>(u_sp->W);
                for (int kt = 0; kt < kt_in; ++kt) {
                  std::memcpy(u_dst + static_cast<size_t>(kt) * row_words,
                              u_src + (static_cast<size_t>(kt) * static_cast<size_t>(nt_p1) + static_cast<size_t>(p1_nt0)) * static_cast<size_t>(u_sp->W),
                              row_words * sizeof(uint32_t));
                }
              }
              {
                const size_t row_words = static_cast<size_t>(p2_cnt) * static_cast<size_t>(d_sp->W);
                for (int kt = 0; kt < kt_dn; ++kt) {
                  std::memcpy(d_dst + static_cast<size_t>(kt) * row_words,
                              d_src + (static_cast<size_t>(kt) * static_cast<size_t>(nt_p2) + static_cast<size_t>(p2_nt0)) * static_cast<size_t>(d_sp->W),
                              row_words * sizeof(uint32_t));
                }
              }
              auto& st = rt.cpu_fq2_stripes[static_cast<size_t>(s)];
              st.numa_node = node;
              st.p1_nt0 = p1_nt0;
              st.p1_nt1 = p1_nt1;
              st.p2_nt0 = p2_nt0;
              st.p2_nt1 = p2_nt1;
              st.gate_streams = g_dst;
              st.up_streams = u_dst;
              st.dn_streams = d_dst;
            }
            if (ok_all) {
              unpack_u8_budget = (unpack_u8_budget > total_alloc) ? (unpack_u8_budget - total_alloc) : 0ull;
            } else {
              for (size_t s = 0; s < rt.h_cpu_fq2_stripe_slabs.size(); ++s) {
                if (rt.h_cpu_fq2_stripe_slabs[s]) {
                  kern::cpu::free_numa_bytes(rt.h_cpu_fq2_stripe_slabs[s], rt.h_cpu_fq2_stripe_bytes[s]);
                }
              }
              rt.h_cpu_fq2_stripe_slabs.clear();
              rt.h_cpu_fq2_stripe_bytes.clear();
              rt.cpu_fq2_stripes.clear();
            }
          }
        }

        if (cpu_pool_ && !layer_ffn_requires_gpu_a16(ls, rt) && unpack_u8_budget >= u8_total) {
          if (can_stripe_numa) {
            const int p1_blks = rt.n_cpu / 16;
            const int p2_blks = spec_.n_embd / p2_align;
            bool ok_all = true;
            size_t total_alloc = 0;
            rt.h_cpu_u8_stripe_slabs.assign(static_cast<size_t>(n_numa_nodes), nullptr);
            rt.h_cpu_u8_stripe_bytes.assign(static_cast<size_t>(n_numa_nodes), 0);
            rt.cpu_u8_stripes.resize(static_cast<size_t>(n_numa_nodes));
            for (int s = 0; s < n_numa_nodes; ++s) {
              const int node = plan_.hw.active_numa_nodes[static_cast<size_t>(s)];
              const int p1_r0 = ((p1_blks * s) / n_numa_nodes) * 16;
              const int p1_r1 = ((p1_blks * (s + 1)) / n_numa_nodes) * 16;
              const int p2_r0 = ((p2_blks * s) / n_numa_nodes) * p2_align;
              const int p2_r1 = ((p2_blks * (s + 1)) / n_numa_nodes) * p2_align;
              const int p1_len = p1_r1 - p1_r0;
              const int p2_len = p2_r1 - p2_r0;
              const size_t g_b = align64(static_cast<size_t>(p1_len) * static_cast<size_t>(spec_.n_embd));
              const size_t u_b = g_b;
              const size_t d_b = align64(static_cast<size_t>(p2_len) * static_cast<size_t>(rt.n_cpu));
              const size_t s_tot = g_b + u_b + d_b + 64u;
              uint8_t* slab = kern::cpu::alloc_numa_bytes(s_tot, node);
              if (!slab) {
                ok_all = false;
                break;
              }
              rt.h_cpu_u8_stripe_slabs[static_cast<size_t>(s)] = slab;
              rt.h_cpu_u8_stripe_bytes[static_cast<size_t>(s)] = s_tot;
              total_alloc += s_tot;
              uint8_t* g_dst = slab;
              uint8_t* u_dst = slab + g_b;
              uint8_t* d_dst = slab + g_b + u_b;
              vx::dense_fitq1_cpu::unpack_packed_rows_to_u8_mt(
                  rt.gate_code, reinterpret_cast<const uint32_t*>(rt.h_cpu_slab + rt.cpu_lo.off_gate_streams),
                  p1_r0, p1_len, spec_.n_embd, g_dst, cpu_pool_->isa(), unpack_threads);
              vx::dense_fitq1_cpu::unpack_packed_rows_to_u8_mt(
                  rt.up_code, reinterpret_cast<const uint32_t*>(rt.h_cpu_slab + rt.cpu_lo.off_up_streams),
                  p1_r0, p1_len, spec_.n_embd, u_dst, cpu_pool_->isa(), unpack_threads);
              vx::dense_fitq1_cpu::unpack_packed_rows_to_u8_mt(
                  rt.dn_code, reinterpret_cast<const uint32_t*>(rt.h_cpu_slab + rt.cpu_lo.off_dn_streams),
                  p2_r0, p2_len, rt.n_cpu, d_dst, cpu_pool_->isa(), unpack_threads);
              auto& st = rt.cpu_u8_stripes[static_cast<size_t>(s)];
              st.numa_node = node;
              st.p1_r0 = p1_r0;
              st.p1_r1 = p1_r1;
              st.p2_r0 = p2_r0;
              st.p2_r1 = p2_r1;
              st.gate_u8 = g_dst;
              st.up_u8 = u_dst;
              st.dn_u8 = d_dst;
            }
            if (ok_all) {
              unpack_u8_budget = (unpack_u8_budget > total_alloc) ? (unpack_u8_budget - total_alloc) : 0ull;
              ++stats_.unpacked_i8_layers;
            } else {
              for (size_t s = 0; s < rt.h_cpu_u8_stripe_slabs.size(); ++s) {
                if (rt.h_cpu_u8_stripe_slabs[s]) {
                  kern::cpu::free_numa_bytes(rt.h_cpu_u8_stripe_slabs[s], rt.h_cpu_u8_stripe_bytes[s]);
                }
              }
              rt.h_cpu_u8_stripe_slabs.clear();
              rt.h_cpu_u8_stripe_bytes.clear();
              rt.cpu_u8_stripes.clear();
            }
          } else {
            rt.h_cpu_u8_slab = kern::cpu::alloc_numa_bytes(u8_total, cpu_node);
            if (rt.h_cpu_u8_slab) {
              rt.h_cpu_u8_alloc_bytes = u8_total;
              rt.off_u8_gate = 0;
              rt.off_u8_up = u8_mat_bytes;
              rt.off_u8_dn = u8_mat_bytes * 2u;
              vx::dense_fitq1_cpu::unpack_packed_to_u8_mt(
                  rt.gate_code, reinterpret_cast<const uint32_t*>(rt.h_cpu_slab + rt.cpu_lo.off_gate_streams),
                  rt.n_cpu, spec_.n_embd, rt.h_cpu_u8_slab + rt.off_u8_gate,
                  cpu_pool_->isa(), unpack_threads);
              vx::dense_fitq1_cpu::unpack_packed_to_u8_mt(
                  rt.up_code, reinterpret_cast<const uint32_t*>(rt.h_cpu_slab + rt.cpu_lo.off_up_streams),
                  rt.n_cpu, spec_.n_embd, rt.h_cpu_u8_slab + rt.off_u8_up,
                  cpu_pool_->isa(), unpack_threads);
              vx::dense_fitq1_cpu::unpack_packed_to_u8_mt(
                  rt.dn_code, reinterpret_cast<const uint32_t*>(rt.h_cpu_slab + rt.cpu_lo.off_dn_streams),
                  spec_.n_embd, rt.n_cpu, rt.h_cpu_u8_slab + rt.off_u8_dn,
                  cpu_pool_->isa(), unpack_threads);
              unpack_u8_budget -= u8_total;
              ++stats_.unpacked_i8_layers;
            }
          }
        }
      }
    }

    // Upload optional Runtime LoRA adapters for layers in this stage
    for (const auto& adapter : cfg_.lora_adapters) {
      for (const auto& p : adapter.pairs) {
        if (p.layer < stage_.l_begin || p.layer >= stage_.l_end) continue;
        auto& rt = layers_[static_cast<size_t>(p.layer)];
        DevFitq1LoraPair dp;
        dp.d_A = upload_fp32_vec(p.a_f32);
        dp.d_B = upload_fp32_vec(p.b_f32);
        dp.rank = p.rank;
        dp.in_dim = p.in_dim;
        dp.out_dim = p.out_dim;
        dp.scale = p.scale;
        rt.lora[static_cast<size_t>(p.target)].push_back(dp);
        max_lora_rank_ = std::max(max_lora_rank_, p.rank);
        if (p.target == model::LoraTarget::AttnQ || p.target == model::LoraTarget::AttnK ||
            p.target == model::LoraTarget::AttnV) {
          rt.has_qkv_lora = true;
        } else if (p.target == model::LoraTarget::AttnO) {
          rt.has_o_lora = true;
        } else if (p.target == model::LoraTarget::FfnGate || p.target == model::LoraTarget::FfnUp) {
          rt.has_ffn_in_lora = true;
        } else if (p.target == model::LoraTarget::FfnDown) {
          rt.has_ffn_dn_lora = true;
        }
      }
    }

    if (max_dma_slab_bytes > 0) {
      for (int i = 0; i < 2; ++i) {
        d_dma_pingpong_[i] = static_cast<uint8_t*>(cuda_alloc_padded(max_dma_slab_bytes));
      }
    }
    if (max_cpu_slab_bytes > 0) {
      h_pf_stage_alloc_bytes_ = max_cpu_slab_bytes + 64;
      for (int i = 0; i < 2; ++i) {
        d_pf_cpu_pingpong_[i] = static_cast<uint8_t*>(cuda_alloc_padded(max_cpu_slab_bytes));
        if (any_unregistered_pf) {
          h_pf_cpu_stage_[i] = kern::cpu::alloc_numa_bytes(h_pf_stage_alloc_bytes_, gpu_numa_node);
          if (cudaHostRegister(h_pf_cpu_stage_[i], h_pf_stage_alloc_bytes_, cudaHostRegisterDefault) == cudaSuccess) {
            h_pf_stage_registered_[i] = true;
          } else {
            (void)cudaGetLastError();
            kern::cpu::free_numa_bytes(h_pf_cpu_stage_[i], h_pf_stage_alloc_bytes_);
            h_pf_cpu_stage_[i] = nullptr;
            AXD_F1_CK(cudaMallocHost(&h_pf_cpu_stage_[i], h_pf_stage_alloc_bytes_));
            h_pf_stage_cuda_host_[i] = true;
          }
        }
      }
    }

    // Dynamic `max_batch` sizing using TRUE physical free VRAM (NVML on WDDM -> zero silent PCIe paging!).
    // On Full-VRAM GPUs (`24GB+`), auto-promote prefill chunk up to `4096` (`max_slots=1`) or `1024` (`max_slots>1`)
    // to eliminate 82-SM wave tails and cut weight-read passes 4x-8x (automatically halved if VRAM headroom is tight).
    max_batch_ = (!any_offload_) ? std::max(kPrefillChunkSize, 1024) : kPrefillChunkSize;
    {
      const int env_req = env_max_batch_req;
      if (env_req > 0) max_batch_ = env_req;
      size_t free_vram_now = 0, total_vram_now = 0;
      if (cudaMemGetInfo(&free_vram_now, &total_vram_now) == cudaSuccess) {
        const uint64_t nvml_free = plan::query_physical_free_vram_bytes(cfg_.device, dev_pci_bus_id_);
        if (nvml_free > 0) free_vram_now = static_cast<size_t>(nvml_free);
        const size_t min_headroom =
            (plan_.hw.is_wddm ? (320ull << 20) : (240ull << 20)) + cfg_.reserved_vram_after_engine;
        const size_t per_tok_bytes =
            (static_cast<size_t>(spec_.n_embd) * 5 +
             static_cast<size_t>(max_q_dim_) * 3 +
             static_cast<size_t>(max_kv_dim_) * 2 +
             static_cast<size_t>(std::max(128, max_ffn_slice)) * 2) * sizeof(float) +
            static_cast<size_t>(std::max({spec_.n_embd, max_q_dim_, max_ffn_slice})) * 2;
        if (env_req == 0 && !any_offload_ && max_slots_ == 1) {
          if (free_vram_now > min_headroom + static_cast<size_t>(4096) * per_tok_bytes + (768ull << 20)) {
            max_batch_ = std::max(max_batch_, 4096);
          } else if (free_vram_now > min_headroom + static_cast<size_t>(2048) * per_tok_bytes + (512ull << 20)) {
            max_batch_ = std::max(max_batch_, 2048);
          }
        }
        if (plan_.hw.is_wddm && free_vram_now < (1400ull << 20) && max_batch_ > 256) {
          max_batch_ = 256;
        }
        while (max_batch_ > 64 &&
               (free_vram_now <= min_headroom ||
                static_cast<size_t>(max_batch_) * per_tok_bytes > (free_vram_now - min_headroom))) {
          max_batch_ /= 2;
        }
      }
      // Hard safety invariant: a contiguous SWA ring of capacity `sliding_window + slack` cannot accept
      // a prefill chunk larger than `slack` without aliasing live in-window K/V rows before attention.
      if (!use_paged_kv_ && has_swa_layers_ && uniform_swa_ring_cap_ > uniform_swa_win_) {
        max_batch_ = std::min(max_batch_, uniform_swa_ring_cap_ - uniform_swa_win_);
      }
    }
    stats_.max_batch = max_batch_;

    bool any_attn_gate = false;
    for (int l = stage_.l_begin; l < stage_.l_end; ++l) {
      if (spec_.layers[static_cast<size_t>(l)].has_attn_gate) any_attn_gate = true;
    }

    const int max_ffn_buf = std::max(128, max_ffn_slice);
    const int max_k_dim = std::max({spec_.n_embd, max_q_dim_, max_ffn_buf});
    const size_t mb = static_cast<size_t>(max_batch_);

    AXD_F1_CK(cudaMalloc(&d_x_, mb * spec_.n_embd * sizeof(float)));
    AXD_F1_CK(cudaMalloc(&d_x_norm_, mb * spec_.n_embd * sizeof(float)));
    AXD_F1_CK(cudaMalloc(&d_q_, mb * max_q_dim_ * sizeof(float)));
    AXD_F1_CK(cudaMalloc(&d_attn_out_, mb * max_q_dim_ * sizeof(float)));
    AXD_F1_CK(cudaMalloc(&d_k_raw_, mb * max_kv_dim_ * sizeof(float)));
    AXD_F1_CK(cudaMalloc(&d_v_raw_, mb * max_kv_dim_ * sizeof(float)));
    if (kv_fp4_) {
      AXD_F1_CK(cudaMalloc(&d_kv_f16_k_tmp_, mb * max_kv_dim_ * sizeof(__half)));
      AXD_F1_CK(cudaMalloc(&d_kv_f16_v_tmp_, mb * max_kv_dim_ * sizeof(__half)));
      std::vector<int32_t> lin(mb);
      for (size_t i = 0; i < mb; ++i) lin[i] = static_cast<int32_t>(i);
      d_seq_linear_slots_ = upload_dev_array(lin.data(), lin.size());
    }
    if (max_lora_rank_ > 0) {
      AXD_F1_CK(cudaMalloc(&d_lora_tmp_, mb * static_cast<size_t>(max_lora_rank_) * sizeof(float)));
    }
    AXD_F1_CK(cudaMalloc(&d_embd_pool_, static_cast<size_t>(spec_.n_embd) * sizeof(float)));
    if (any_attn_gate) {
      AXD_F1_CK(cudaMalloc(&d_attn_gate_, mb * max_q_dim_ * sizeof(float)));
    }
    if (any_fused_qkv_ && max_qkv_dim_ > 0) {
      AXD_F1_CK(cudaMalloc(&d_qkv_tmp_, mb * max_qkv_dim_ * sizeof(float)));
    }
    AXD_F1_CK(cudaMalloc(&d_proj_tmp_, mb * spec_.n_embd * sizeof(float)));
    AXD_F1_CK(cudaMalloc(&d_gate_buf_, mb * max_ffn_buf * sizeof(float)));
    AXD_F1_CK(cudaMalloc(&d_up_buf_, mb * max_ffn_buf * sizeof(float)));
    AXD_F1_CK(cudaMalloc(&d_ffn_accum_, mb * spec_.n_embd * sizeof(float)));

    // FITQ 1.0 & FITQ 2.0 A8 activation scratch buffers
    max_a8_blocks_ = is_fitq2_ ? vx::dense_fitq2::count_fitq2_a8_blocks(max_k_dim, a8_block_size_) : 1;
    max_ffn_in_blocks_ = is_fitq2_ ? vx::dense_fitq2::count_fitq2_a8_blocks(spec_.n_embd, a8_block_size_) : 1;
    AXD_F1_CK(cudaMalloc(&d_act_i8_, mb * max_k_dim * sizeof(int8_t)));
    AXD_F1_CK(cudaMalloc(&d_act_scale_, mb * static_cast<size_t>(max_a8_blocks_) * sizeof(float)));
    AXD_F1_CK(cudaMalloc(&d_act_sum_, mb * static_cast<size_t>(max_a8_blocks_) * sizeof(int32_t)));
    if (is_fitq2_) {
      AXD_F1_CK(cudaMalloc(&d_act_wsum_, mb * sizeof(float)));
      vx::dense_fitq2::prealloc_fitq2_scratch(compute_stream_);
    } else {
      vx::dense_fitq1::prealloc_m5_fitq1_imma4_scratch(
          max_batch_, max_k_dim, compute_stream_,
          /*alloc_imma4=*/(cfg_.allow_imma && !fitq1_a16_), /*large_splitk=*/true);
    }
#if defined(CX_ARCH_PACK_HOPPER)
    vx::arch::hopper::prealloc_hopper_fa3_splitkv_scratch(cfg_.device, compute_stream_);
#endif
    AXD_F1_CK(cudaMalloc(&d_ffn_in_i8_, mb * spec_.n_embd * sizeof(int8_t)));
    AXD_F1_CK(cudaMalloc(&d_ffn_in_scale_, mb * static_cast<size_t>(max_ffn_in_blocks_) * sizeof(float)));
    AXD_F1_CK(cudaMalloc(&d_ffn_in_sum_, mb * static_cast<size_t>(max_ffn_in_blocks_) * sizeof(int32_t)));
    if (is_fitq2_) {
      AXD_F1_CK(cudaMalloc(&d_ffn_in_wsum_, mb * sizeof(float)));
    }
    // `d_rot_f32_tmp_` holds `mb * max(n_embd, max_q_dim)` (for `ffn_down` with K > 4096, `d_up_buf_` is reused!)
    AXD_F1_CK(cudaMalloc(&d_rot_f32_tmp_, mb * std::max(spec_.n_embd, max_q_dim_) * sizeof(float)));
    bool need_ffn_in_f32 = fitq1_a16_;
    for (int l = stage_.l_begin; l < stage_.l_end && !need_ffn_in_f32; ++l) {
      const auto& rt = layers_[static_cast<size_t>(l)];
      if (!rt.ffn_uses_dev_mats && (rt.ffn_gate_rot_in <= 1 || rt.ffn_up_rot_in <= 1)) {
        need_ffn_in_f32 = true;
      }
    }
    if (need_ffn_in_f32) {
      AXD_F1_CK(cudaMalloc(&d_ffn_in_rot_f32_, mb * spec_.n_embd * sizeof(float)));
    }

    // LM Head, fused argmax, and Top-20 scratch buffers (only allocated on last stage in Multi-GPU Pipeline!)
    logit_row_cap_ = kMaxSpecWindow;
    if (stage_.is_last && max_slots_ > 1) {
      size_t fv = 0, tv = 0;
      if (cudaMemGetInfo(&fv, &tv) == cudaSuccess) {
        const uint64_t nvml_free = plan::query_physical_free_vram_bytes(cfg_.device, dev_pci_bus_id_);
        if (nvml_free > 0) fv = static_cast<size_t>(nvml_free);
        const size_t res_after = cfg_.reserved_vram_after_engine + (plan_.hw.is_wddm ? (400ull << 20) : (320ull << 20));
        const size_t row_b = static_cast<size_t>(spec_.n_vocab) * sizeof(float);
        if (fv > res_after + static_cast<size_t>(kMaxBatchTokens) * row_b) {
          logit_row_cap_ = std::min(kMaxBatchTokens, max_batch_);
        } else if (fv > res_after + 64ull * row_b) {
          logit_row_cap_ = std::min(64, max_batch_);
        }
      }
    }
    const size_t lcap = static_cast<size_t>(logit_row_cap_);
    const size_t bcap = static_cast<size_t>(std::max({kMaxSpecWindow, kMaxBatchTokens, max_batch_}));
    if (stage_.is_last) {
      const size_t lm_blk_cols = static_cast<size_t>(std::max(1024, (spec_.n_vocab + 127) >> 7));
      const size_t lm_blk_rows = (max_slots_ > 1) ? static_cast<size_t>(std::max(kMaxSpecWindow, kMaxBatchTokens))
                                                  : static_cast<size_t>(kMaxSpecWindow);
      AXD_F1_CK(cudaMalloc(&d_logits_, lcap * spec_.n_vocab * sizeof(float)));
      AXD_F1_CK(cudaMalloc(&d_argmax_, bcap * sizeof(int32_t)));
      AXD_F1_CK(cudaMalloc(&d_lm_max_val_, lm_blk_rows * sizeof(float)));
      AXD_F1_CK(cudaMalloc(&d_lm_blk_val_, lm_blk_rows * lm_blk_cols * sizeof(float)));
      AXD_F1_CK(cudaMalloc(&d_lm_blk_idx_, lm_blk_rows * lm_blk_cols * sizeof(int32_t)));
      AXD_F1_CK(cudaMalloc(&d_argmax_pval_, lcap * kern::gpu::kFastArgmaxChunks * sizeof(float)));
      AXD_F1_CK(cudaMalloc(&d_argmax_pidx_, lcap * kern::gpu::kFastArgmaxChunks * sizeof(int32_t)));
      AXD_F1_CK(cudaMalloc(&d_top20_s1_val_, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20Chunks * kern::gpu::kTopK20 * sizeof(float)));
      AXD_F1_CK(cudaMalloc(&d_top20_s1_idx_, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20Chunks * kern::gpu::kTopK20 * sizeof(int32_t)));
      AXD_F1_CK(cudaMalloc(&d_top20_val_, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20 * sizeof(float)));
      AXD_F1_CK(cudaMalloc(&d_top20_idx_, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20 * sizeof(int32_t)));
      AXD_F1_CK(cudaMallocHost(&h_top20_val_pin_, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20 * sizeof(float)));
      AXD_F1_CK(cudaMallocHost(&h_top20_idx_pin_, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20 * sizeof(int32_t)));
      AXD_F1_CK(cudaMallocHost(&h_argmax_pin_, bcap * sizeof(int32_t)));
      AXD_F1_CK(gpu_sampler_.init());
    }

    // KV commit descriptors (for layers in `[stage_.l_begin, stage_.l_end)`)
    {
      const int n_st = stage_.l_end - stage_.l_begin;
      std::vector<Fitq1KvCommitDesc> h_kvd(static_cast<size_t>(n_st));
      for (int i = 0; i < n_st; ++i) {
        const int l = stage_.l_begin + i;
        const auto& ls = spec_.layers[static_cast<size_t>(l)];
        const auto& rt = layers_[static_cast<size_t>(l)];
        h_kvd[static_cast<size_t>(i)] = Fitq1KvCommitDesc{
            rt.d_k_cache, rt.d_v_cache, rt.d_k_scale, rt.d_v_scale,
            ls.kv_dim(), ls.n_head_kv, rt.swa_ring_cap, ls.is_sliding ? 1 : 0};
      }
      d_kv_commit_descs_ = upload_dev_array(h_kvd.data(), h_kvd.size());
    }

    AXD_F1_CK(cudaMalloc(&d_positions_, mb * sizeof(int32_t)));
    if (spec_.family == model::Family::Gemma4) {
      AXD_F1_CK(cudaMalloc(&d_vision_block_id_, mb * sizeof(int32_t)));
      h_vision_block_id_.resize(mb, -1);
    }
    const size_t slot_buf_cap = std::max(bcap, mb);
    AXD_F1_CK(cudaMalloc(&d_slots_swa_, slot_buf_cap * sizeof(int32_t)));
    AXD_F1_CK(cudaMalloc(&d_slots_glob_, slot_buf_cap * sizeof(int32_t)));
    AXD_F1_CK(cudaMalloc(&d_tree_mask_, bcap * sizeof(uint32_t)));
    AXD_F1_CK(cudaMalloc(&d_step_meta_, sizeof(Fitq1StepMeta)));
    h_positions_pin_cap_ = std::max(kMaxSpecWindow, max_batch_);
    AXD_F1_CK(cudaMallocHost(&h_positions_pin_, static_cast<size_t>(h_positions_pin_cap_) * sizeof(int32_t)));
    AXD_F1_CK(cudaMallocHost(&h_slots_swa_pin_, slot_buf_cap * sizeof(int32_t)));
    AXD_F1_CK(cudaMallocHost(&h_slots_glob_pin_, slot_buf_cap * sizeof(int32_t)));
    AXD_F1_CK(cudaMallocHost(&h_tree_mask_pin_, bcap * sizeof(uint32_t)));
    AXD_F1_CK(cudaMallocHost(&h_step_meta_pin_, sizeof(Fitq1StepMeta)));
    // Always allocate lightweight batch-descriptor buffers so PipelineEngineBackend::decode_one /
    // evaluate_tree and single-slot evaluate_batch work safely even when max_slots_ == 1.
    AXD_F1_CK(cudaMalloc(&d_batch_seqs_swa_, static_cast<size_t>(kMaxBatchSlots) * sizeof(kern::gpu::BatchSeqDesc)));
    AXD_F1_CK(cudaMalloc(&d_batch_seqs_glob_, static_cast<size_t>(kMaxBatchSlots) * sizeof(kern::gpu::BatchSeqDesc)));
    AXD_F1_CK(cudaMalloc(&d_tok_seq_id_, bcap * sizeof(int32_t)));
    AXD_F1_CK(cudaMalloc(&d_batch_commit_src_swa_, bcap * sizeof(int32_t)));
    AXD_F1_CK(cudaMalloc(&d_batch_commit_dst_swa_, bcap * sizeof(int32_t)));
    AXD_F1_CK(cudaMalloc(&d_batch_commit_src_glob_, bcap * sizeof(int32_t)));
    AXD_F1_CK(cudaMalloc(&d_batch_commit_dst_glob_, bcap * sizeof(int32_t)));
    AXD_F1_CK(cudaMalloc(&d_gather_rows_, static_cast<size_t>(kMaxBatchSlots) * sizeof(int32_t)));
    AXD_F1_CK(cudaMallocHost(&h_batch_seqs_swa_pin_, static_cast<size_t>(kMaxBatchSlots) * sizeof(kern::gpu::BatchSeqDesc)));
    AXD_F1_CK(cudaMallocHost(&h_batch_seqs_glob_pin_, static_cast<size_t>(kMaxBatchSlots) * sizeof(kern::gpu::BatchSeqDesc)));
    AXD_F1_CK(cudaMallocHost(&h_tok_seq_id_pin_, bcap * sizeof(int32_t)));
    AXD_F1_CK(cudaMallocHost(&h_batch_commit_src_swa_pin_, bcap * sizeof(int32_t)));
    AXD_F1_CK(cudaMallocHost(&h_batch_commit_dst_swa_pin_, bcap * sizeof(int32_t)));
    AXD_F1_CK(cudaMallocHost(&h_batch_commit_src_glob_pin_, bcap * sizeof(int32_t)));
    AXD_F1_CK(cudaMallocHost(&h_batch_commit_dst_glob_pin_, bcap * sizeof(int32_t)));
    AXD_F1_CK(cudaMallocHost(&h_gather_rows_pin_, static_cast<size_t>(kMaxBatchSlots) * sizeof(int32_t)));

    if (const char* cg = std::getenv("VXD_DISABLE_CUDA_GRAPH"); cg && cg[0] == '1') {
      cuda_graph_disabled_ = true;
    }
    if (const char* cg2 = std::getenv("AXD_DISABLE_CUDA_GRAPH"); cg2 && cg2[0] == '1') {
      cuda_graph_disabled_ = true;
    }

    // Pinned host staging buffer for both Decode (M<=32) and Prefill chunks (M<=max_batch_, zero pageable sync bounce!).
    const int req_embd_cap = std::max(kMaxSpecWindow, max_batch_);
    if (cudaHostAlloc(&h_embd_stage_pin_, static_cast<size_t>(req_embd_cap) * spec_.n_embd * sizeof(float),
                      cudaHostAllocDefault) == cudaSuccess) {
      h_embd_stage_cap_ = req_embd_cap;
    } else {
      (void)cudaGetLastError();
      AXD_F1_CK(cudaHostAlloc(&h_embd_stage_pin_, static_cast<size_t>(kMaxSpecWindow) * spec_.n_embd * sizeof(float),
                              cudaHostAllocDefault));
      h_embd_stage_cap_ = kMaxSpecWindow;
    }
    if (cpu_pool_ || cpu_pool_v2_) {
      const size_t cpu_m_cap = static_cast<size_t>((max_slots_ > 1) ? kMaxBatchTokens : kMaxSpecWindow);
      const size_t blk_cap = static_cast<size_t>(std::max(1, max_ffn_in_blocks_));
      AXD_F1_CK(cudaHostAlloc(&h_cpu_i8_pin_, cpu_m_cap * spec_.n_embd * sizeof(int8_t),
                              cudaHostAllocMapped));
      AXD_F1_CK(cudaHostGetDevicePointer(&d_cpu_i8_mapped_, h_cpu_i8_pin_, 0));
      AXD_F1_CK(cudaHostAlloc(&h_cpu_scale_pin_, cpu_m_cap * blk_cap * sizeof(float),
                              cudaHostAllocMapped));
      AXD_F1_CK(cudaHostGetDevicePointer(&d_cpu_scale_mapped_, h_cpu_scale_pin_, 0));
      AXD_F1_CK(cudaHostAlloc(&h_cpu_sum_pin_, cpu_m_cap * blk_cap * sizeof(int32_t),
                              cudaHostAllocMapped));
      AXD_F1_CK(cudaHostGetDevicePointer(&d_cpu_sum_mapped_, h_cpu_sum_pin_, 0));
      if (is_fitq2_) {
        AXD_F1_CK(cudaHostAlloc(&h_cpu_wsum_pin_, cpu_m_cap * sizeof(float),
                                cudaHostAllocMapped));
        AXD_F1_CK(cudaHostGetDevicePointer(&d_cpu_wsum_mapped_, h_cpu_wsum_pin_, 0));
      }
      AXD_F1_CK(cudaHostAlloc(&h_y_cpu_pin_, cpu_m_cap * spec_.n_embd * sizeof(float),
                              cudaHostAllocMapped));
      AXD_F1_CK(cudaHostGetDevicePointer(&d_y_cpu_mapped_, h_y_cpu_pin_, 0));
      AXD_F1_CK(cudaHostAlloc(&h_x_ready_flag_, sizeof(uint32_t), cudaHostAllocMapped));
      *h_x_ready_flag_ = 0u;
      AXD_F1_CK(cudaHostGetDevicePointer(&d_x_ready_flag_, h_x_ready_flag_, 0));
    }

    if (gpu_unpack_cnt > 0) {
      const char* ec = std::getenv("AXD_GPU_UNPACK_CODES");
      std::printf("[FITQ1-GPU-UNPACK] gpu_u8_unpacked=%d mats (t5_gu=%d, net +%.2f GiB, codes=%s)\n",
                  gpu_unpack_cnt, gpu_unpack_t5_gu_cnt,
                  static_cast<double>(gpu_unpack_added) / (1024.0 * 1024.0 * 1024.0),
                  ec ? ec : "");
    }
    if (const char* ep = std::getenv("VXD_PROFILE_PREFILL"); ep && ep[0] == '1') {
      pf_prof_enabled_ = true;
      AXD_F1_CK(cudaEventCreate(&pf_ev0_));
      AXD_F1_CK(cudaEventCreate(&pf_ev1_));
    }
    if (const char* ed = std::getenv("VXD_PROFILE_DECODE"); ed && ed[0] == '1') {
      dec_prof_enabled_ = true;
      if (!pf_ev0_) AXD_F1_CK(cudaEventCreate(&pf_ev0_));
      if (!pf_ev1_) AXD_F1_CK(cudaEventCreate(&pf_ev1_));
    }
  }

  void cleanup() noexcept {
    (void)cudaSetDevice(cfg_.device);
    if (compute_stream_) (void)cudaStreamSynchronize(compute_stream_);
    if (dma_stream_) (void)cudaStreamSynchronize(dma_stream_);
    invalidate_cuda_graphs();
    if (cpu_pool_) {
      (void)cpu_pool_->wait();
      cpu_pool_.reset();
    }
    if (cpu_pool_v2_) {
      (void)cpu_pool_v2_->wait();
      cpu_pool_v2_.reset();
    }
    auto cf = [](auto*& p) { if (p) { (void)cudaFree(p); p = nullptr; } };
    auto chf = [](auto*& p) { if (p) { (void)cudaFreeHost(p); p = nullptr; } };
    auto cev = [](cudaEvent_t& ev) { if (ev) { (void)cudaEventDestroy(ev); ev = nullptr; } };
    auto cst = [](cudaStream_t& st) { if (st) { (void)cudaStreamDestroy(st); st = nullptr; } };

    for (auto& rt : layers_) {
      cf(rt.d_attn_norm); cf(rt.d_attn_norm_bias); cf(rt.d_q_norm); cf(rt.d_k_norm);
      cf(rt.d_post_attn_norm); cf(rt.d_ffn_norm); cf(rt.d_ffn_norm_bias); cf(rt.d_post_ffn_norm);
      cf(rt.d_layer_scalar); cf(rt.d_bq); cf(rt.d_bk); cf(rt.d_bv); cf(rt.d_bo);
      cf(rt.d_b_ffn_gate); cf(rt.d_b_ffn_up); cf(rt.d_b_ffn_down);
      cf(rt.d_rope_inv_freq_short); cf(rt.d_rope_inv_freq_long);
      free_dev_mat(rt.wq); free_dev_mat(rt.wk); free_dev_mat(rt.wv); free_dev_mat(rt.wqkv);
      free_dev_mat(rt.wqkvg); free_dev_mat(rt.wgate); free_dev_mat(rt.wo);
      free_dev_mat(rt.ffn_gate_mat); free_dev_mat(rt.ffn_up_mat); free_dev_mat(rt.ffn_down_mat);
      cf(rt.d_sign_in_qkv);
      if (rt.d_v_cache && rt.d_v_cache != rt.d_k_cache) { cf(rt.d_v_cache); } else { rt.d_v_cache = nullptr; }
      cf(rt.d_k_cache);
      if (rt.d_v_scale && rt.d_v_scale != rt.d_k_scale) { cf(rt.d_v_scale); } else { rt.d_v_scale = nullptr; }
      cf(rt.d_k_scale);
      cf(rt.d_ffn_gate_sign_in); cf(rt.d_ffn_up_sign_in);
      cf(rt.d_dn_s_row); cf(rt.d_dn_s_row_f32); cf(rt.d_dn_out_signs);
      cf(rt.d_vram_slab);
      cf(rt.d_dn_u8);
      cf(rt.d_gu_u8);
      if (rt.h_dma_cuda_host) {
        chf(rt.h_dma_slab);
      } else {
        if (rt.h_dma_registered && rt.h_dma_slab) (void)cudaHostUnregister(rt.h_dma_slab);
        if (rt.h_dma_slab) kern::cpu::free_numa_bytes(rt.h_dma_slab, rt.h_dma_alloc_bytes);
        rt.h_dma_slab = nullptr;
      }
      if (rt.h_cpu_cuda_host) {
        chf(rt.h_cpu_slab);
      } else {
        if (rt.h_cpu_registered && rt.h_cpu_slab) (void)cudaHostUnregister(rt.h_cpu_slab);
        if (rt.h_cpu_slab) kern::cpu::free_numa_bytes(rt.h_cpu_slab, rt.h_cpu_alloc_bytes);
        rt.h_cpu_slab = nullptr;
      }
      if (rt.h_cpu_u8_slab) {
        kern::cpu::free_numa_bytes(rt.h_cpu_u8_slab, rt.h_cpu_u8_alloc_bytes);
        rt.h_cpu_u8_slab = nullptr;
      }
      for (size_t s = 0; s < rt.h_cpu_u8_stripe_slabs.size(); ++s) {
        if (rt.h_cpu_u8_stripe_slabs[s]) {
          kern::cpu::free_numa_bytes(rt.h_cpu_u8_stripe_slabs[s], rt.h_cpu_u8_stripe_bytes[s]);
        }
      }
      rt.h_cpu_u8_stripe_slabs.clear();
      rt.h_cpu_u8_stripe_bytes.clear();
      rt.cpu_u8_stripes.clear();
      for (size_t s = 0; s < rt.h_cpu_fq2_stripe_slabs.size(); ++s) {
        if (rt.h_cpu_fq2_stripe_slabs[s]) {
          kern::cpu::free_numa_bytes(rt.h_cpu_fq2_stripe_slabs[s], rt.h_cpu_fq2_stripe_bytes[s]);
        }
      }
      rt.h_cpu_fq2_stripe_slabs.clear();
      rt.h_cpu_fq2_stripe_bytes.clear();
      rt.cpu_fq2_stripes.clear();
      for (auto& vec : rt.lora) {
        for (auto& lp : vec) { cf(lp.d_A); cf(lp.d_B); }
        vec.clear();
      }
    }
    layers_.clear();
    cf(d_kv_f16_k_tmp_); cf(d_kv_f16_v_tmp_); cf(d_seq_linear_slots_);
    cf(d_lora_tmp_); cf(d_embd_pool_);
    cf(d_block_tables_glob_); cf(d_block_tables_swa_);
    chf(h_bt_glob_pin_); chf(h_bt_swa_pin_);
    cf(d_output_norm_);
    cf(d_output_norm_bias_);
    free_dev_mat(head_);
    for (int i = 0; i < 2; ++i) {
      cf(d_dma_pingpong_[i]);
      cf(d_pf_cpu_pingpong_[i]);
      if (h_pf_stage_cuda_host_[i]) {
        chf(h_pf_cpu_stage_[i]);
      } else {
        if (h_pf_stage_registered_[i] && h_pf_cpu_stage_[i]) (void)cudaHostUnregister(h_pf_cpu_stage_[i]);
        if (h_pf_cpu_stage_[i]) kern::cpu::free_numa_bytes(h_pf_cpu_stage_[i], h_pf_stage_alloc_bytes_);
        h_pf_cpu_stage_[i] = nullptr;
      }
      cev(ev_dma_ready_[i]);
      cev(ev_dma_consumed_[i]);
      cev(ev_pf_cpu_ready_[i]);
      cev(ev_pf_cpu_consumed_[i]);
    }
    cev(ev_embd_copied_);
    embd_pin_pending_ = false;
    cf(d_x_); cf(d_x_norm_); cf(d_q_); cf(d_attn_out_); cf(d_k_raw_); cf(d_v_raw_);
    cf(d_attn_gate_); cf(d_qkv_tmp_); cf(d_proj_tmp_); cf(d_gate_buf_); cf(d_up_buf_); cf(d_ffn_accum_);
    cf(d_act_i8_); cf(d_act_scale_); cf(d_act_sum_); cf(d_act_wsum_);
    cf(d_ffn_in_i8_); cf(d_ffn_in_scale_); cf(d_ffn_in_sum_); cf(d_ffn_in_wsum_);
    cf(d_rot_f32_tmp_); cf(d_ffn_in_rot_f32_);
    cf(d_logits_); cf(d_argmax_); cf(d_lm_max_val_); cf(d_lm_blk_val_); cf(d_lm_blk_idx_);
    cf(d_argmax_pval_); cf(d_argmax_pidx_);
    cf(d_top20_s1_val_); cf(d_top20_s1_idx_); cf(d_top20_val_); cf(d_top20_idx_);
    chf(h_top20_val_pin_); chf(h_top20_idx_pin_); chf(h_argmax_pin_);
    gpu_sampler_.free_all();
    cf(d_kv_commit_descs_);
    cf(d_positions_); cf(d_slots_swa_); cf(d_slots_glob_); cf(d_tree_mask_);
    cf(d_vision_block_id_); h_vision_block_id_.clear();
    cf(d_batch_seqs_swa_); cf(d_batch_seqs_glob_); cf(d_tok_seq_id_);
    cf(d_batch_commit_src_swa_); cf(d_batch_commit_dst_swa_);
    cf(d_batch_commit_src_glob_); cf(d_batch_commit_dst_glob_);
    cf(d_gather_rows_);
    chf(h_batch_seqs_swa_pin_); chf(h_batch_seqs_glob_pin_); chf(h_tok_seq_id_pin_);
    chf(h_batch_commit_src_swa_pin_); chf(h_batch_commit_dst_swa_pin_);
    chf(h_batch_commit_src_glob_pin_); chf(h_batch_commit_dst_glob_pin_);
    chf(h_gather_rows_pin_);
    cf(d_step_meta_);
    chf(h_positions_pin_); chf(h_slots_swa_pin_); chf(h_slots_glob_pin_);
    chf(h_tree_mask_pin_); chf(h_step_meta_pin_);
    cf(d_tap_bf16_); d_tap_alloc_bytes_ = 0;
    chf(h_embd_stage_pin_);
    chf(h_cpu_i8_pin_); chf(h_cpu_scale_pin_); chf(h_cpu_sum_pin_); chf(h_cpu_wsum_pin_);
    chf(h_y_cpu_pin_);
    if (h_x_ready_flag_) {
      (void)cudaFreeHost(h_x_ready_flag_);
      h_x_ready_flag_ = nullptr;
      d_x_ready_flag_ = nullptr;
    }
    cev(pf_ev0_);
    cev(pf_ev1_);
    if (compute_stream_) {
      vx::dense_fitq1::release_m5_fitq1_scratch(compute_stream_);
      vx::dense_fitq2::release_fitq2_scratch(compute_stream_);
#if defined(CX_ARCH_PACK_HOPPER)
      vx::arch::hopper::release_hopper_fa3_splitkv_scratch(cfg_.device, compute_stream_);
#endif
    }
    cst(compute_stream_);
    cst(dma_stream_);
  }

  ~Fitq1EngineBackend() override { cleanup(); }

  void validate_slot(int slot_id) const {
    if (slot_id < 0 || slot_id >= max_slots_) {
      vx::fail("Fitq1EngineBackend: slot_id {} out of [0, {})", slot_id, max_slots_);
    }
  }

  void reset_kv() override { reset_slot_kv(0); }

  void truncate_kv(int new_seq_len) override { truncate_slot_kv(0, new_seq_len); }

  bool can_reuse_kv_prefix(int prefix_len) const override { return can_reuse_slot_kv_prefix(0, prefix_len); }

  int seq_len() const override { return slot_seq_len_[0]; }
  int max_slots() const override { return max_slots_; }
  int max_logit_rows() const override { return logit_row_cap_; }
  int max_eval_batch_tokens() const override { return std::min(kMaxBatchTokens, max_batch_); }
  int max_batch_tokens() const override { return max_batch_; }
  bool supports_batched_prefill() const override {
    return max_slots_ > 1 && stage_.is_first && stage_.is_last && !kv_fp4_ && !has_long_rope_;
  }

  void reset_slot_kv(int slot_id) override {
    validate_slot(slot_id);
    if (use_paged_kv_) {
      paged_glob_.release_slot(slot_id);
      if (has_swa_layers_) paged_swa_.release_slot(slot_id);
    }
    slot_seq_len_[static_cast<size_t>(slot_id)] = 0;
    slot_max_seq_[static_cast<size_t>(slot_id)] = 0;
    if (static_cast<size_t>(slot_id) < prefill_tap_min_pos_per_slot_.size()) {
      prefill_tap_min_pos_per_slot_[static_cast<size_t>(slot_id)] = prefill_tap_min_pos_;
    }
    if (slot_id == 0) {
      seq_len_ = 0;
      max_seq_since_reset_ = 0;
      last_tree_m_ = 0;
    }
  }

  void truncate_slot_kv(int slot_id, int new_seq_len) override {
    validate_slot(slot_id);
    auto& sl = slot_seq_len_[static_cast<size_t>(slot_id)];
    sl = std::clamp(new_seq_len, 0, sl);
    if (use_paged_kv_) {
      paged_glob_.truncate_slot(slot_id, sl);
      if (has_swa_layers_) paged_swa_.truncate_slot(slot_id, sl);
      upload_slot_block_table(slot_id);
    }
    if (slot_id == 0) {
      seq_len_ = sl;
      last_tree_m_ = 0;
    }
  }

  bool can_reuse_slot_kv_prefix(int slot_id, int prefix_len) const override {
    validate_slot(slot_id);
    const int sl = slot_seq_len_[static_cast<size_t>(slot_id)];
    const int msl = slot_max_seq_[static_cast<size_t>(slot_id)];
    if (prefix_len <= 0 || prefix_len > sl || prefix_len >= cfg_.max_context) return false;
    for (int l = 0; l < spec_.n_layer; ++l) {
      const auto& ls = spec_.layers[static_cast<size_t>(l)];
      if (!ls.is_sliding) continue;
      const auto& rt = layers_[static_cast<size_t>(l)];
      const int overwritten_end = use_paged_kv_
                                      ? paged_swa_.swa_active_start_pos(slot_id)
                                      : std::max(0, msl - rt.swa_ring_cap);
      const int oldest_needed = std::max(0, prefix_len - ls.sliding_window + 1);
      if (overwritten_end > oldest_needed) return false;
    }
    return true;
  }

  int slot_seq_len(int slot_id) const override {
    validate_slot(slot_id);
    return slot_seq_len_[static_cast<size_t>(slot_id)];
  }
  int device() const override { return cfg_.device; }
  bool uses_int8_kv() const override { return kv_int8_; }
  bool uses_fp4_kv() const override { return kv_fp4_; }
  bool uses_paged_kv() const override { return use_paged_kv_; }
  PagedKvStats paged_kv_stats() const override {
    if (!use_paged_kv_) return PagedKvStats{};
    const PagedKvStats g = paged_glob_.stats();
    return has_swa_layers_ ? combine_conservative_paged_kv_stats(g, paged_swa_.stats()) : g;
  }
  int slot_allocated_kv_blocks(int slot_id) const override {
    validate_slot(slot_id);
    return use_paged_kv_ ? static_cast<int>(paged_glob_.slot_block_table(slot_id).size()) : 0;
  }

  void upload_slot_block_table(int slot_id) {
    if (!use_paged_kv_) return;
    AXD_F1_CK(cudaSetDevice(cfg_.device));
    auto sync_bt = [&](const std::vector<int32_t>& bt, int32_t* h_pin_base, int32_t* d_base) {
      int32_t* h_dst = h_pin_base + static_cast<size_t>(slot_id) * bt_stride_;
      const size_t n = std::min(bt.size(), static_cast<size_t>(bt_stride_));
      bool changed = false;
      if (n > 0 && std::memcmp(h_dst, bt.data(), n * sizeof(int32_t)) != 0) changed = true;
      if (!changed) {
        for (size_t i = n; i < static_cast<size_t>(bt_stride_); ++i) {
          if (h_dst[i] != -1) { changed = true; break; }
        }
      }
      if (!changed) return;
      if (embd_pin_pending_ && ev_embd_copied_) {
        host_spin_wait_event(ev_embd_copied_);
        embd_pin_pending_ = false;
      }
      if (n > 0) std::memcpy(h_dst, bt.data(), n * sizeof(int32_t));
      if (n < static_cast<size_t>(bt_stride_)) {
        std::memset(h_dst + n, 0xFF, (static_cast<size_t>(bt_stride_) - n) * sizeof(int32_t));
      }
      AXD_F1_CK(cudaMemcpyAsync(d_base + static_cast<size_t>(slot_id) * bt_stride_,
                                h_dst, static_cast<size_t>(bt_stride_) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, compute_stream_));
    };
    sync_bt(paged_glob_.slot_block_table(slot_id), h_bt_glob_pin_, d_block_tables_glob_);
    paged_glob_.clear_dirty_slot(slot_id);
    if (has_swa_layers_) {
      sync_bt(paged_swa_.slot_block_table(slot_id), h_bt_swa_pin_, d_block_tables_swa_);
      paged_swa_.clear_dirty_slot(slot_id);
    }
  }

  void exec_paged_cow_copies(const std::vector<std::pair<int32_t, int32_t>>& swa_copies,
                             const std::vector<std::pair<int32_t, int32_t>>& glob_copies) {
    if (swa_copies.empty() && glob_copies.empty()) return;
    AXD_F1_CK(cudaSetDevice(cfg_.device));
    std::vector<int32_t> src_swa, dst_swa, src_glob, dst_glob;
    src_swa.reserve(swa_copies.size() * kKvBlockSize);
    dst_swa.reserve(swa_copies.size() * kKvBlockSize);
    for (const auto& [dst_bid, src_bid] : swa_copies) {
      for (int j = 0; j < kKvBlockSize; ++j) {
        src_swa.push_back(src_bid * kKvBlockSize + j);
        dst_swa.push_back(dst_bid * kKvBlockSize + j);
      }
    }
    src_glob.reserve(glob_copies.size() * kKvBlockSize);
    dst_glob.reserve(glob_copies.size() * kKvBlockSize);
    for (const auto& [dst_bid, src_bid] : glob_copies) {
      for (int j = 0; j < kKvBlockSize; ++j) {
        src_glob.push_back(src_bid * kKvBlockSize + j);
        dst_glob.push_back(dst_bid * kKvBlockSize + j);
      }
    }
    const size_t max_rows = std::max(src_swa.size(), src_glob.size());
    const int max_kv_blocks = (max_kv_dim_ + 255) / 256;
    const dim3 grid(static_cast<unsigned>(std::max(1, max_kv_blocks)),
                    static_cast<unsigned>(stage_.l_end - stage_.l_begin));
    for (size_t off = 0; off < max_rows; off += static_cast<size_t>(kMaxBatchTokens)) {
      const int n_swa = (off < src_swa.size())
                            ? static_cast<int>(std::min<size_t>(kMaxBatchTokens, src_swa.size() - off))
                            : 0;
      const int n_glob = (off < src_glob.size())
                             ? static_cast<int>(std::min<size_t>(kMaxBatchTokens, src_glob.size() - off))
                             : 0;
      if (n_swa == 0 && n_glob == 0) break;
      if (embd_pin_pending_ && ev_embd_copied_) {
        host_spin_wait_event(ev_embd_copied_);
        embd_pin_pending_ = false;
      }
      if (n_swa > 0) {
        std::memcpy(h_batch_commit_src_swa_pin_, src_swa.data() + off, static_cast<size_t>(n_swa) * sizeof(int32_t));
        std::memcpy(h_batch_commit_dst_swa_pin_, dst_swa.data() + off, static_cast<size_t>(n_swa) * sizeof(int32_t));
        AXD_F1_CK(cudaMemcpyAsync(d_batch_commit_src_swa_, h_batch_commit_src_swa_pin_,
                                  static_cast<size_t>(n_swa) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, compute_stream_));
        AXD_F1_CK(cudaMemcpyAsync(d_batch_commit_dst_swa_, h_batch_commit_dst_swa_pin_,
                                  static_cast<size_t>(n_swa) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, compute_stream_));
      }
      if (n_glob > 0) {
        std::memcpy(h_batch_commit_src_glob_pin_, src_glob.data() + off, static_cast<size_t>(n_glob) * sizeof(int32_t));
        std::memcpy(h_batch_commit_dst_glob_pin_, dst_glob.data() + off, static_cast<size_t>(n_glob) * sizeof(int32_t));
        AXD_F1_CK(cudaMemcpyAsync(d_batch_commit_src_glob_, h_batch_commit_src_glob_pin_,
                                  static_cast<size_t>(n_glob) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, compute_stream_));
        AXD_F1_CK(cudaMemcpyAsync(d_batch_commit_dst_glob_, h_batch_commit_dst_glob_pin_,
                                  static_cast<size_t>(n_glob) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, compute_stream_));
      }
      if (ev_embd_copied_) {
        AXD_F1_CK(cudaEventRecord(ev_embd_copied_, compute_stream_));
        embd_pin_pending_ = true;
      }
      if (kv_fp4_) {
        k_fitq1_commit_kv_batch_all_layers<2><<<grid, 256, 0, compute_stream_>>>(
            d_kv_commit_descs_, d_batch_commit_src_swa_, d_batch_commit_dst_swa_, n_swa,
            d_batch_commit_src_glob_, d_batch_commit_dst_glob_, n_glob);
      } else if (kv_int8_) {
        k_fitq1_commit_kv_batch_all_layers<1><<<grid, 256, 0, compute_stream_>>>(
            d_kv_commit_descs_, d_batch_commit_src_swa_, d_batch_commit_dst_swa_, n_swa,
            d_batch_commit_src_glob_, d_batch_commit_dst_glob_, n_glob);
      } else {
        k_fitq1_commit_kv_batch_all_layers<0><<<grid, 256, 0, compute_stream_>>>(
            d_kv_commit_descs_, d_batch_commit_src_swa_, d_batch_commit_dst_swa_, n_swa,
            d_batch_commit_src_glob_, d_batch_commit_dst_glob_, n_glob);
      }
    }
  }

  int prepare_slot_prefix(int slot_id, std::span<const int32_t> prompt_tokens, bool allow_prefix_share) override {
    validate_slot(slot_id);
    if (!use_paged_kv_) {
      reset_slot_kv(slot_id);
      return 0;
    }
    int shared_g = 0;
    if (!paged_glob_.prepare_slot_for_prompt(slot_id, prompt_tokens, shared_g, allow_prefix_share)) {
      vx::fail("Fitq1EngineBackend::prepare_slot_prefix: paged global KV pool exhausted for slot {} (len={})",
               slot_id, prompt_tokens.size());
    }
    int shared = shared_g;
    if (has_swa_layers_) {
      int shared_s = 0;
      if (!paged_swa_.prepare_slot_for_prompt(
              slot_id, prompt_tokens, shared_s, allow_prefix_share && (shared_g > 0),
              shared_g, uniform_swa_win_)) {
        paged_glob_.release_slot(slot_id);
        vx::fail("Fitq1EngineBackend::prepare_slot_prefix: paged SWA KV pool exhausted for slot {}", slot_id);
      }
      if (shared_s < shared_g) {
        if (!paged_glob_.prepare_slot_for_prompt(
                slot_id, prompt_tokens, shared_g, shared_s > 0, shared_s)) {
          paged_swa_.release_slot(slot_id);
          vx::fail("Fitq1EngineBackend::prepare_slot_prefix: paged global KV pool exhausted for slot {}", slot_id);
        }
        if (shared_g != shared_s) {
          if (!paged_glob_.prepare_slot_for_prompt(slot_id, prompt_tokens, shared_g, false) ||
              !paged_swa_.prepare_slot_for_prompt(slot_id, prompt_tokens, shared_s, false)) {
            paged_glob_.release_slot(slot_id);
            paged_swa_.release_slot(slot_id);
            vx::fail("Fitq1EngineBackend::prepare_slot_prefix: paged KV pool exhausted on fallback for slot {}", slot_id);
          }
          shared = 0;
        } else {
          shared = shared_s;
        }
      } else {
        shared = shared_g;
      }
    }
    slot_seq_len_[static_cast<size_t>(slot_id)] = shared;
    slot_max_seq_[static_cast<size_t>(slot_id)] = shared;
    if (slot_id == 0) {
      seq_len_ = shared;
      max_seq_since_reset_ = shared;
    }
    upload_slot_block_table(slot_id);
    return shared;
  }

  void commit_slot_prefix_tokens(int slot_id, std::span<const int32_t> tokens, bool cacheable) override {
    validate_slot(slot_id);
    if (!use_paged_kv_) return;
    paged_glob_.commit_tokens(slot_id, tokens, cacheable);
    if (has_swa_layers_) {
      paged_swa_.commit_tokens(slot_id, tokens, cacheable);
    }
  }

  void release_slot_kv(int slot_id) override { reset_slot_kv(slot_id); }

  void extract_embedding(std::span<const int32_t> tokens,
                         float* out_embd,
                         bool mean_pool,
                         bool l2_normalize) override {
    AXD_F1_CK(cudaSetDevice(cfg_.device));
    if (tokens.empty() || !out_embd) vx::fail("Fitq1EngineBackend::extract_embedding: empty tokens or null out");
    if (static_cast<int>(tokens.size()) > cfg_.max_context) {
      vx::fail("Fitq1EngineBackend::extract_embedding: tokens {} > max_context {}", tokens.size(), cfg_.max_context);
    }
    reset_slot_kv(0);
    if (use_paged_kv_) {
      (void)prepare_slot_prefix(0, tokens, /*allow_prefix_share=*/false);
    }
    AXD_F1_CK(cudaMemsetAsync(d_embd_pool_, 0, static_cast<size_t>(spec_.n_embd) * sizeof(float), compute_stream_));
    const size_t total = tokens.size();
    const size_t pf_cap = static_cast<size_t>(max_batch_);
    int cur_seq = 0;
    for (size_t off = 0; off < total; off += pf_cap) {
      const int chunk = static_cast<int>(std::min<size_t>(pf_cap, total - off));
      const bool is_last = (off + chunk == total);
      std::vector<int32_t> pos(static_cast<size_t>(chunk));
      std::vector<int32_t> sl_swa, sl_glob;
      if (use_paged_kv_) {
        if (!paged_glob_.ensure_capacity(0, cur_seq + chunk)) {
          vx::fail("Fitq1EngineBackend::extract_embedding: paged pool exhausted");
        }
        if (has_swa_layers_ && !paged_swa_.ensure_capacity(0, cur_seq + chunk)) {
          vx::fail("Fitq1EngineBackend::extract_embedding: paged SWA pool exhausted");
        }
        upload_slot_block_table(0);
        sl_glob.resize(static_cast<size_t>(chunk));
        if (has_swa_layers_) sl_swa.resize(static_cast<size_t>(chunk));
      }
      for (int i = 0; i < chunk; ++i) {
        pos[static_cast<size_t>(i)] = cur_seq + i;
        if (use_paged_kv_) {
          sl_glob[static_cast<size_t>(i)] = paged_glob_.physical_row(0, cur_seq + i);
          if (has_swa_layers_) sl_swa[static_cast<size_t>(i)] = paged_swa_.physical_row(0, cur_seq + i);
        }
      }
      forward_body(tokens.data() + off, chunk, cur_seq, pos.data(),
                   sl_swa.empty() ? nullptr : sl_swa.data(),
                   sl_glob.empty() ? nullptr : sl_glob.data(),
                   nullptr, /*is_prefill_chunk=*/(chunk > 16),
                   /*last_token_logits_only=*/true, /*need_host_logits=*/false,
                   /*want_top20=*/false, /*skip_lm_head=*/true, {}, false, nullptr,
                   use_paged_kv_ ? d_block_tables_swa_ : nullptr,
                   use_paged_kv_ ? d_block_tables_glob_ : nullptr);
      if (mean_pool || is_last) {
        apply_norm(d_x_, d_output_norm_, d_output_norm_bias_, chunk, d_x_norm_);
        kern::gpu::k_pool_embedding_rows<<<(spec_.n_embd + 255) / 256, 256, 0, compute_stream_>>>(
            d_x_norm_, chunk, spec_.n_embd, mean_pool, d_embd_pool_);
      }
      cur_seq += chunk;
    }
    AXD_F1_CK(cudaMemcpyAsync(out_embd, d_embd_pool_, static_cast<size_t>(spec_.n_embd) * sizeof(float),
                              cudaMemcpyDeviceToHost, compute_stream_));
    AXD_F1_CK(cudaStreamSynchronize(compute_stream_));
    reset_slot_kv(0);
    if (mean_pool) {
      const float inv = 1.0f / static_cast<float>(total);
      for (int i = 0; i < spec_.n_embd; ++i) out_embd[i] *= inv;
    }
    if (l2_normalize) {
      double sq = 0.0;
      for (int i = 0; i < spec_.n_embd; ++i) sq += static_cast<double>(out_embd[i]) * out_embd[i];
      if (sq > 1e-24) {
        const float inv_n = static_cast<float>(1.0 / std::sqrt(sq));
        for (int i = 0; i < spec_.n_embd; ++i) out_embd[i] *= inv_n;
      }
    }
  }

  const model::DenseModelSpec& spec() const override { return spec_; }
  const plan::SplitPlan& split_plan() const override { return plan_; }
  const EngineStats& stats() const override { return stats_; }

  void prefetch_layer0_dma() override {
    if (layer0_dma_prefetched_) return;
    if (layers_.empty() || layers_[0].n_dma <= 0) return;
    AXD_F1_CK(cudaSetDevice(cfg_.device));
    if (dma_pp_in_use_[0]) {
      AXD_F1_CK(cudaStreamWaitEvent(dma_stream_, ev_dma_consumed_[0], 0));
    }
    const auto& rt0 = layers_[0];
    AXD_F1_CK(cudaMemcpyAsync(d_dma_pingpong_[0], rt0.h_dma_slab, rt0.dma_lo.total_bytes,
                              cudaMemcpyHostToDevice, dma_stream_));
    AXD_F1_CK(cudaEventRecord(ev_dma_ready_[0], dma_stream_));
    (void)cudaStreamQuery(dma_stream_);
    dma_pp_in_use_[0] = true;
    layer0_dma_prefetched_ = true;
  }

  void configure_target_taps(std::span<const int32_t> layer_ids,
                             PrefillTapCallback on_prefill_chunk,
                             int min_prefill_tap_pos = 0) override {
    AXD_F1_CK(cudaSetDevice(cfg_.device));
    const bool same = (layer_ids.size() == tap_layer_ids_.size()) &&
                      std::equal(layer_ids.begin(), layer_ids.end(), tap_layer_ids_.begin());
    on_prefill_tap_chunk_ = std::move(on_prefill_chunk);
    on_slot_prefill_tap_chunk_ = nullptr;
    prefill_tap_min_pos_ = std::max(0, min_prefill_tap_pos);
    prefill_tap_min_pos_per_slot_.assign(static_cast<size_t>(max_slots_), prefill_tap_min_pos_);
    if (same && (layer_ids.empty() || d_tap_bf16_ != nullptr)) return;
    invalidate_cuda_graphs();
    tap_layer_ids_.assign(layer_ids.begin(), layer_ids.end());
    if (tap_layer_ids_.empty()) return;
    for (int32_t lid : tap_layer_ids_) {
      if (lid < 0 || lid >= spec_.n_layer) {
        vx::fail("Fitq1EngineBackend::configure_target_taps: layer_id {} out of [0, {})", lid, spec_.n_layer);
      }
    }
    const size_t need = static_cast<size_t>(max_batch_) * tap_layer_ids_.size() *
                        static_cast<size_t>(spec_.n_embd) * sizeof(uint16_t);
    if (need > d_tap_alloc_bytes_) {
      if (d_tap_bf16_) AXD_F1_CK(cudaFree(d_tap_bf16_));
      d_tap_bf16_ = nullptr;
      AXD_F1_CK(cudaMalloc(&d_tap_bf16_, need));
      d_tap_alloc_bytes_ = need;
    }
  }

  void set_slot_prefill_tap_callback(SlotPrefillTapCallback on_slot_prefill_chunk) override {
    on_slot_prefill_tap_chunk_ = std::move(on_slot_prefill_chunk);
    if (on_slot_prefill_tap_chunk_) on_prefill_tap_chunk_ = nullptr;
  }

  void set_slot_prefill_tap_min_pos(int slot_id, int min_prefill_tap_pos) override {
    validate_slot(slot_id);
    if (static_cast<size_t>(slot_id) >= prefill_tap_min_pos_per_slot_.size()) {
      prefill_tap_min_pos_per_slot_.resize(static_cast<size_t>(max_slots_), prefill_tap_min_pos_);
    }
    prefill_tap_min_pos_per_slot_[static_cast<size_t>(slot_id)] = std::max(0, min_prefill_tap_pos);
  }

  const uint16_t* tap_buffer_bf16() const override { return d_tap_bf16_; }
  int tap_concat_dim() const override { return static_cast<int>(tap_layer_ids_.size()) * spec_.n_embd; }

  SharedHeadView shared_output_head() const override {
    SharedHeadView v;
    v.device = cfg_.device;
    v.n_vocab = spec_.n_vocab;
    v.n_embd = spec_.n_embd;
    if (head_.is_exact) {
      v.is_fitq1 = false;
      v.d_weight = static_cast<const uint8_t*>(head_.d_exact_data);
      if (head_.exact_dtype == vx::fitq::ExactDtype::F16) {
        v.type = static_cast<uint32_t>(vx::GgmlType::F16);
        v.row_bytes = static_cast<size_t>(spec_.n_embd) * sizeof(uint16_t);
      } else if (head_.exact_dtype == vx::fitq::ExactDtype::BF16) {
        v.type = static_cast<uint32_t>(vx::GgmlType::BF16);
        v.row_bytes = static_cast<size_t>(spec_.n_embd) * sizeof(uint16_t);
      } else if (head_.exact_dtype == vx::fitq::ExactDtype::F32) {
        v.type = static_cast<uint32_t>(vx::GgmlType::F32);
        v.row_bytes = static_cast<size_t>(spec_.n_embd) * sizeof(float);
      } else {
        vx::fail("Fitq1EngineBackend::shared_output_head: unsupported exact head dtype");
      }
      return v;
    }
    v.d_weight = head_.is_plain8 ? head_.d_u8 : reinterpret_cast<const uint8_t*>(head_.d_streams);
    v.is_fitq1 = !head_.is_fitq2;
    v.is_fitq2 = head_.is_fitq2;
    v.fitq1_is_plain8 = head_.is_plain8;
    v.fitq1_force_a16 = fitq1_a16_;
    v.fitq1_code = head_.code;
    v.d_fitq1_s_row = head_.d_s_row;
    v.d_fitq2_s_row = head_.d_s_row_f32;
    v.d_fitq1_sign_in = head_.d_sign_in;
    v.d_fitq1_out_signs = head_.d_out_signs;
    v.fitq1_unit = head_.unit;
    v.fitq1_c256 = head_.c256;
    v.fitq1_rot_in = head_.rot_in;
    v.fitq1_rot_out = head_.rot_out;
    v.fitq2_a8_block_size = head_.a8_block_size;
    return v;
  }

  void dequant_token_embedding(int32_t token_id, float* out_f32, float scale) const override {
    if (token_id < 0 || token_id >= spec_.n_vocab) {
      vx::fail("Fitq1EngineBackend::dequant_token_embedding: token_id {} out of [0, {})", token_id, spec_.n_vocab);
    }
    if (is_fitq2_) {
      if (embed_rec_v2_->kind == vx::fitq2::StorageKind::Int8Row) {
        fitq2_file_->decode_int8row_row_f32(*embed_rec_v2_, token_id, out_f32);
      } else if (embed_rec_v2_->kind == vx::fitq2::StorageKind::PackedRow) {
        fitq2_file_->decode_packedrow_row_f32(*embed_rec_v2_, token_id, out_f32);
      } else {
        const int d = spec_.n_embd;
        const size_t eb = vx::fitq2::exact_dtype_bytes(embed_rec_v2_->dtype);
        const uint8_t* row = fitq2_file_->data_ptr(*embed_rec_v2_) +
                             static_cast<size_t>(token_id) * static_cast<size_t>(d) * eb;
        if (embed_rec_v2_->dtype == vx::fitq2::ExactDtype::BF16) {
          const auto* p = reinterpret_cast<const uint16_t*>(row);
          for (int i = 0; i < d; ++i) out_f32[i] = vx::fitq2::bf16_bits_to_f32(p[i]);
        } else if (embed_rec_v2_->dtype == vx::fitq2::ExactDtype::F16) {
          const auto* p = reinterpret_cast<const uint16_t*>(row);
          for (int i = 0; i < d; ++i) out_f32[i] = vx::fitq2::f16_bits_to_f32(p[i]);
        } else {
          std::memcpy(out_f32, row, static_cast<size_t>(d) * sizeof(float));
        }
      }
      if (scale != 1.0f) {
        for (int i = 0; i < spec_.n_embd; ++i) out_f32[i] *= scale;
      }
      return;
    }
    if (embed_rec_->kind == vx::fitq::StorageKind::Int8Row) {
      vx::fitq::decode_int8row_row_f32(*fitq_file_, *embed_rec_, token_id, out_f32);
    } else if (embed_rec_->kind == vx::fitq::StorageKind::PackedRow) {
      vx::fitq::decode_packedrow_row_f32(*fitq_file_, *embed_rec_, token_id, out_f32);
    } else {
      const int d = spec_.n_embd;
      const size_t eb = vx::fitq::exact_dtype_bytes(embed_rec_->dtype);
      const uint8_t* row = fitq_file_->part_data(embed_rec_->data) +
                           static_cast<size_t>(token_id) * static_cast<size_t>(d) * eb;
      if (embed_rec_->dtype == vx::fitq::ExactDtype::BF16) {
        const auto* p = reinterpret_cast<const uint16_t*>(row);
        for (int i = 0; i < d; ++i) out_f32[i] = vx::fitq::bf16_bits_to_f32(p[i]);
      } else if (embed_rec_->dtype == vx::fitq::ExactDtype::F16) {
        const auto* p = reinterpret_cast<const uint16_t*>(row);
        for (int i = 0; i < d; ++i) out_f32[i] = vx::fitq::f16_bits_to_f32(p[i]);
      } else {
        std::memcpy(out_f32, row, static_cast<size_t>(d) * sizeof(float));
      }
    }
    if (scale != 1.0f) {
      for (int i = 0; i < spec_.n_embd; ++i) out_f32[i] *= scale;
    }
  }

  int32_t prefill(std::span<const int32_t> prompt_tokens,
                  float* last_logits_out,
                  std::span<const MultimodalEmbedSpan> mm_spans,
                  bool keep_device_logits) override {
    return prefill_slot(0, prompt_tokens, last_logits_out, mm_spans, keep_device_logits);
  }

  int32_t prefill_slot(int slot_id,
                       std::span<const int32_t> prompt_tokens,
                       float* last_logits_out,
                       std::span<const MultimodalEmbedSpan> mm_spans,
                       bool keep_device_logits) override {
    validate_slot(slot_id);
    AXD_F1_CK(cudaSetDevice(cfg_.device));
    if (prompt_tokens.empty()) vx::fail("Fitq1EngineBackend::prefill_slot: empty prompt");
    int& cur_seq = slot_seq_len_[static_cast<size_t>(slot_id)];
    int& cur_max_seq = slot_max_seq_[static_cast<size_t>(slot_id)];
    if (static_cast<int64_t>(cur_seq) + static_cast<int64_t>(prompt_tokens.size()) >
        static_cast<int64_t>(cfg_.max_context)) {
      vx::fail("Fitq1EngineBackend::prefill_slot: prompt length {} + seq_len {} exceeds max_context {}",
               prompt_tokens.size(), cur_seq, cfg_.max_context);
    }
    const size_t pf_cap = static_cast<size_t>(max_batch_);
    validate_prefill_mm_spans(spec_.family, spec_.n_embd, prompt_tokens.size(), pf_cap, mm_spans);
    struct ActiveSlotGuard {
      int& target;
      int prev;
      ~ActiveSlotGuard() { target = prev; }
    } slot_guard{active_prefill_slot_, active_prefill_slot_};
    active_prefill_slot_ = slot_id;

    const auto t0 = std::chrono::steady_clock::now();
    int32_t next_tok = 0;
    const size_t total = prompt_tokens.size();
    const int micro_tile = (cfg_.prefill_superchunk_micro > 0)
                               ? std::min(max_batch_, cfg_.prefill_superchunk_micro)
                               : max_batch_;
    const bool sc_disabled = []() {
      const char* e = std::getenv("AXD_DISABLE_SUPERCHUNK");
      return e && e[0] == '1';
    }();
    const bool gemma4_mm = (spec_.family == model::Family::Gemma4 && !mm_spans.empty());
    bool used_sc = false;
    if (!sc_disabled && !gemma4_mm && !use_paged_kv_ && !kv_fp4_ && max_lora_rank_ == 0 && slot_id == 0 &&
        stage_.l_begin == 0 && stage_.l_end == spec_.n_layer && any_offload_ &&
        total > static_cast<size_t>(micro_tile)) {
      used_sc = try_prefill_layer_first_superchunk(prompt_tokens, last_logits_out, mm_spans,
                                                   micro_tile, next_tok, keep_device_logits);
    }

    std::vector<MultimodalEmbedSpan> chunk_spans;
    for (size_t off = 0; !used_sc && off < total; ) {
      const size_t chunk_sz = plan_prefill_chunk_size(
          spec_.family, off, total, cur_seq, pf_cap, /*l2_adaptive_pf_chunk=*/false, mm_spans);
      const int chunk = static_cast<int>(chunk_sz);
      const bool is_last = (off + chunk_sz == total);
      std::vector<int32_t> pos(static_cast<size_t>(chunk));
      std::vector<int32_t> sl_swa, sl_glob;
      if (use_paged_kv_) {
        std::vector<std::pair<int32_t, int32_t>> cow_glob, cow_swa;
        if (!paged_glob_.prepare_write_range(slot_id, cur_seq, chunk, cow_glob)) {
          vx::fail("Fitq1EngineBackend::prefill_slot: paged global KV pool exhausted (slot={}, len={})",
                   slot_id, cur_seq + chunk);
        }
        if (has_swa_layers_ && !paged_swa_.prepare_write_range(slot_id, cur_seq, chunk, cow_swa)) {
          vx::fail("Fitq1EngineBackend::prefill_slot: paged SWA KV pool exhausted (slot={}, len={})",
                   slot_id, cur_seq + chunk);
        }
        exec_paged_cow_copies(cow_swa, cow_glob);
        upload_slot_block_table(slot_id);
        sl_glob.resize(static_cast<size_t>(chunk));
        if (has_swa_layers_) sl_swa.resize(static_cast<size_t>(chunk));
      }
      for (int i = 0; i < chunk; ++i) {
        pos[static_cast<size_t>(i)] = cur_seq + i;
        if (use_paged_kv_) {
          sl_glob[static_cast<size_t>(i)] = paged_glob_.physical_row(slot_id, cur_seq + i);
          if (has_swa_layers_) sl_swa[static_cast<size_t>(i)] = paged_swa_.physical_row(slot_id, cur_seq + i);
        }
      }

      chunk_spans.clear();
      const int c_lo = static_cast<int>(off);
      const int c_hi = c_lo + chunk;
      for (const auto& sp : mm_spans) {
        if (sp.num_tokens <= 0 || !sp.embeds_f32) continue;
        const int s_lo = std::max(c_lo, sp.token_offset);
        const int s_hi = std::min(c_hi, sp.token_offset + sp.num_tokens);
        if (s_lo < s_hi) {
          const size_t rskip = static_cast<size_t>(s_lo - sp.token_offset);
          chunk_spans.push_back(MultimodalEmbedSpan{
              s_lo - c_lo, s_hi - s_lo,
              sp.embeds_f32 + rskip * static_cast<size_t>(spec_.n_embd),
              spec_.n_embd,
              static_cast<size_t>(s_hi - s_lo) * static_cast<size_t>(spec_.n_embd)});
        }
      }

      const int chunk_start_pos = cur_seq;
      const int32_t* d_bt_swa = (use_paged_kv_ && has_swa_layers_)
                                    ? (d_block_tables_swa_ + static_cast<size_t>(slot_id) * bt_stride_)
                                    : nullptr;
      const int32_t* d_bt_glob = use_paged_kv_
                                     ? (d_block_tables_glob_ + static_cast<size_t>(slot_id) * bt_stride_)
                                     : nullptr;
      forward_body(prompt_tokens.data() + off, chunk, cur_seq,
                   pos.data(),
                   sl_swa.empty() ? nullptr : sl_swa.data(),
                   sl_glob.empty() ? nullptr : sl_glob.data(),
                   nullptr,
                   /*is_prefill_chunk=*/(chunk > 16),
                   /*last_token_logits_only=*/true,
                   /*need_host_logits=*/(is_last && last_logits_out != nullptr),
                   /*want_top20=*/false,
                   /*skip_lm_head=*/(!is_last || !stage_.is_last),
                   chunk_spans,
                   /*keep_device_logits=*/(is_last && keep_device_logits),
                   nullptr, d_bt_swa, d_bt_glob);
      cur_seq += chunk;
      cur_max_seq = std::max(cur_max_seq, cur_seq);
      if (use_paged_kv_ && has_swa_layers_ && cur_seq > uniform_swa_win_ + kPrefillChunkSize) {
        paged_swa_.trim_swa_prefix(slot_id, cur_seq - uniform_swa_win_);
      }
      if (slot_id == 0) {
        seq_len_ = cur_seq;
        max_seq_since_reset_ = cur_max_seq;
      }
      const int min_tap_pos = slot_prefill_tap_min_pos(slot_id);
      if ((on_slot_prefill_tap_chunk_ || on_prefill_tap_chunk_) && d_tap_bf16_ != nullptr &&
          (min_tap_pos <= 0 || (chunk_start_pos + chunk > min_tap_pos))) {
        AXD_F1_CK(cudaStreamSynchronize(compute_stream_));
        const size_t tap_row_elems = tap_layer_ids_.size() * static_cast<size_t>(spec_.n_embd);
        const int start_sub = (min_tap_pos > chunk_start_pos) ? (min_tap_pos - chunk_start_pos) : 0;
        for (int sub = start_sub; sub < chunk; sub += kPrefillChunkSize) {
          const int n_sub = std::min(kPrefillChunkSize, chunk - sub);
          const uint16_t* tap_ptr = d_tap_bf16_ + static_cast<size_t>(sub) * tap_row_elems;
          if (on_slot_prefill_tap_chunk_) {
            on_slot_prefill_tap_chunk_(slot_id, tap_ptr, chunk_start_pos + sub, n_sub);
          } else {
            on_prefill_tap_chunk_(tap_ptr, chunk_start_pos + sub, n_sub);
          }
        }
      }
      if (is_last && stage_.is_last) {
        AXD_F1_CK(cudaMemcpyAsync(&next_tok, d_argmax_, sizeof(int32_t),
                                  cudaMemcpyDeviceToHost, compute_stream_));
        if (last_logits_out) {
          AXD_F1_CK(cudaMemcpyAsync(last_logits_out, d_logits_,
                                    static_cast<size_t>(spec_.n_vocab) * sizeof(float),
                                    cudaMemcpyDeviceToHost, compute_stream_));
        }
      }
      off += chunk_sz;
    }
    AXD_F1_CK(cudaStreamSynchronize(compute_stream_));
    const auto t1 = std::chrono::steady_clock::now();
    stats_.prefill_tokens += total;
    stats_.prefill_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return next_tok;
  }

  int prefill_batch(std::span<const BatchPrefillSlice> slices,
                    int32_t* argmax_out,
                    bool keep_device_logits) override {
    if (slices.empty()) return 0;

    AXD_F1_CK(cudaSetDevice(cfg_.device));
    const int n_seqs = static_cast<int>(slices.size());
    if (n_seqs > max_slots_) {
      vx::fail("Fitq1EngineBackend::prefill_batch: n_seqs={} > max_slots={}", n_seqs, max_slots_);
    }

    int total_m = 0;
    int max_seq_toks = 0;
    int max_prefix_len = 0;
    int n_finished = 0;
    uint8_t used_slots[kMaxBatchSlots] = {};
    for (int s = 0; s < n_seqs; ++s) {
      const auto& sl = slices[static_cast<size_t>(s)];
      validate_slot(sl.slot_id);
      if (used_slots[static_cast<size_t>(sl.slot_id)] != 0u) {
        vx::fail("Fitq1EngineBackend::prefill_batch: duplicate slot_id {}", sl.slot_id);
      }
      used_slots[static_cast<size_t>(sl.slot_id)] = 1u;
      const int mc = static_cast<int>(sl.tokens.size());
      if (mc <= 0) vx::fail("Fitq1EngineBackend::prefill_batch: empty slice for slot {}", sl.slot_id);
      const int cur_seq = slot_seq_len_[static_cast<size_t>(sl.slot_id)];
      if (static_cast<int64_t>(cur_seq) + mc > static_cast<int64_t>(cfg_.max_context)) {
        vx::fail("Fitq1EngineBackend::prefill_batch: slot {} seq_len {} + chunk {} > max_context {}",
                 sl.slot_id, cur_seq, mc, cfg_.max_context);
      }
      total_m += mc;
      max_seq_toks = std::max(max_seq_toks, mc);
      max_prefix_len = std::max(max_prefix_len, cur_seq);
      if (sl.compute_logits) ++n_finished;
    }
    if (stage_.is_last && keep_device_logits && n_finished > logit_row_cap_) {
      vx::fail("Fitq1EngineBackend::prefill_batch: n_finished {} > logit_row_cap {}", n_finished, logit_row_cap_);
    }

    if (slices.size() == 1 || !supports_batched_prefill()) {
      if (argmax_out) {
        for (int s = 0; s < n_seqs; ++s) argmax_out[s] = 0;
      }
      if (!keep_device_logits || n_finished == 0 || !stage_.is_last) {
        for (int s = 0; s < n_seqs; ++s) {
          const auto& sl = slices[static_cast<size_t>(s)];
          const int32_t tok = prefill_slot(sl.slot_id, sl.tokens, nullptr, {}, false);
          if (argmax_out && sl.compute_logits) argmax_out[s] = tok;
        }
        return n_finished;
      }
      std::vector<int> fin_indices;
      fin_indices.reserve(static_cast<size_t>(n_finished));
      for (int s = 0; s < n_seqs; ++s) {
        if (slices[static_cast<size_t>(s)].compute_logits) {
          fin_indices.push_back(s);
        } else {
          (void)prefill_slot(slices[static_cast<size_t>(s)].slot_id,
                             slices[static_cast<size_t>(s)].tokens, nullptr, {}, false);
        }
      }
      const size_t row_bytes = static_cast<size_t>(spec_.n_vocab) * sizeof(float);
      for (int k = n_finished - 1; k >= 0; --k) {
        const int s = fin_indices[static_cast<size_t>(k)];
        const auto& sl = slices[static_cast<size_t>(s)];
        const int32_t tok = prefill_slot(sl.slot_id, sl.tokens, nullptr, {}, true);
        if (argmax_out) argmax_out[s] = tok;
        if (k > 0) {
          AXD_F1_CK(cudaMemcpyAsync(
              d_logits_ + static_cast<size_t>(k) * static_cast<size_t>(spec_.n_vocab),
              d_logits_, row_bytes, cudaMemcpyDeviceToDevice, compute_stream_));
          AXD_F1_CK(cudaStreamSynchronize(compute_stream_));
        }
      }
      return n_finished;
    }

    if (total_m > max_batch_) {
      vx::fail("Fitq1EngineBackend::prefill_batch: total tokens {} exceeds max_batch {}", total_m, max_batch_);
    }

    const auto t0 = std::chrono::steady_clock::now();
    if (embd_pin_pending_ && ev_embd_copied_) {
      host_spin_wait_event(ev_embd_copied_);
      embd_pin_pending_ = false;
    }

    std::vector<int32_t> flat_tokens(static_cast<size_t>(total_m));
    std::vector<int32_t> flat_pos(static_cast<size_t>(total_m));
    std::vector<int32_t> flat_slots_swa(static_cast<size_t>(total_m));
    std::vector<int32_t> flat_slots_glob(static_cast<size_t>(total_m));
    std::vector<int> finished_slice_idx;
    finished_slice_idx.reserve(static_cast<size_t>(n_finished));

    const int swa_ring = (uniform_swa_ring_cap_ > 0) ? uniform_swa_ring_cap_ : std::max(1024, kPrefillChunkSize);
    const int swa_stride = uniform_swa_slot_stride_;
    const int glob_stride = uniform_glob_slot_stride_;

    int cur_off = 0;
    for (int s = 0; s < n_seqs; ++s) {
      const auto& sl = slices[static_cast<size_t>(s)];
      const int sid = sl.slot_id;
      const int mc = static_cast<int>(sl.tokens.size());
      const int cur_seq = slot_seq_len_[static_cast<size_t>(sid)];
      if (use_paged_kv_) {
        std::vector<std::pair<int32_t, int32_t>> cow_glob, cow_swa;
        if (!paged_glob_.prepare_write_range(sid, cur_seq, mc, cow_glob)) {
          vx::fail("Fitq1EngineBackend::prefill_batch: paged global KV pool exhausted (slot={}, len={})",
                   sid, cur_seq + mc);
        }
        if (has_swa_layers_ && !paged_swa_.prepare_write_range(sid, cur_seq, mc, cow_swa)) {
          vx::fail("Fitq1EngineBackend::prefill_batch: paged SWA KV pool exhausted (slot={}, len={})",
                   sid, cur_seq + mc);
        }
        exec_paged_cow_copies(cow_swa, cow_glob);
        upload_slot_block_table(sid);
      }
      const int base_swa = use_paged_kv_ ? sid : (sid * swa_stride);
      const int base_glob = use_paged_kv_ ? sid : (sid * glob_stride);
      h_batch_seqs_swa_pin_[s] = kern::gpu::BatchSeqDesc{cur_off, mc, base_swa, cur_seq};
      h_batch_seqs_glob_pin_[s] = kern::gpu::BatchSeqDesc{cur_off, mc, base_glob, cur_seq};

      for (int j = 0; j < mc; ++j) {
        const int pos_j = cur_seq + j;
        const size_t gi = static_cast<size_t>(cur_off + j);
        flat_tokens[gi] = sl.tokens[static_cast<size_t>(j)];
        flat_pos[gi] = pos_j;
        if (use_paged_kv_) {
          flat_slots_glob[gi] = paged_glob_.physical_row(sid, pos_j);
          flat_slots_swa[gi] = has_swa_layers_ ? paged_swa_.physical_row(sid, pos_j) : 0;
        } else {
          flat_slots_swa[gi] = base_swa + (pos_j % swa_ring);
          flat_slots_glob[gi] = base_glob + pos_j;
        }
        h_tok_seq_id_pin_[gi] = s;
      }
      if (sl.compute_logits) {
        h_gather_rows_pin_[static_cast<int>(finished_slice_idx.size())] = cur_off + mc - 1;
        finished_slice_idx.push_back(s);
      }
      cur_off += mc;
    }

    AXD_F1_CK(cudaMemcpyAsync(d_batch_seqs_swa_, h_batch_seqs_swa_pin_,
                              static_cast<size_t>(n_seqs) * sizeof(kern::gpu::BatchSeqDesc),
                              cudaMemcpyHostToDevice, compute_stream_));
    AXD_F1_CK(cudaMemcpyAsync(d_batch_seqs_glob_, h_batch_seqs_glob_pin_,
                              static_cast<size_t>(n_seqs) * sizeof(kern::gpu::BatchSeqDesc),
                              cudaMemcpyHostToDevice, compute_stream_));
    AXD_F1_CK(cudaMemcpyAsync(d_tok_seq_id_, h_tok_seq_id_pin_,
                              static_cast<size_t>(total_m) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, compute_stream_));

    BatchRunArgs bargs{};
    bargs.n_seqs = n_seqs;
    bargs.max_seq_toks = max_seq_toks;
    bargs.max_prefix_len = max_prefix_len;
    bargs.d_seqs_swa = d_batch_seqs_swa_;
    bargs.d_seqs_glob = d_batch_seqs_glob_;
    bargs.d_tok_seq_id = d_tok_seq_id_;
    bargs.d_bt_swa = use_paged_kv_ ? d_block_tables_swa_ : nullptr;
    bargs.d_bt_glob = use_paged_kv_ ? d_block_tables_glob_ : nullptr;
    bargs.bt_stride = use_paged_kv_ ? bt_stride_ : 0;

    // 1) Single Batched Transformer Body Forward Pass across ALL prefilling prompts (skips LM head on 512 rows!)
    forward_body(flat_tokens.data(), total_m, max_prefix_len,
                 flat_pos.data(), flat_slots_swa.data(), flat_slots_glob.data(),
                 nullptr, /*is_prefill_chunk=*/(total_m > 16), /*last_token_logits_only=*/false,
                 /*need_host_logits=*/false, /*want_top20=*/false,
                 /*skip_lm_head=*/true, {}, false, &bargs);

    // 2) Gather ONLY the `n_finished` (<= 16) prompt-tail hidden states and run ONE tiny LM Head!
    if (stage_.is_last && n_finished > 0) {
      last_logits_scaled_ = false;
      AXD_F1_CK(cudaMemcpyAsync(d_gather_rows_, h_gather_rows_pin_,
                                static_cast<size_t>(n_finished) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, compute_stream_));
      const int g_elems = n_finished * spec_.n_embd;
      k_fitq1_gather_rows_f32<<<(g_elems + 255) / 256, 256, 0, compute_stream_>>>(
          d_x_, d_gather_rows_, n_finished, spec_.n_embd, d_proj_tmp_);
      run_lm_head(d_proj_tmp_, n_finished, /*need_host_logits=*/false, /*want_top20=*/false, keep_device_logits);
      if (argmax_out) {
        AXD_F1_CK(cudaMemcpyAsync(h_argmax_pin_, d_argmax_,
                                  static_cast<size_t>(n_finished) * sizeof(int32_t),
                                  cudaMemcpyDeviceToHost, compute_stream_));
      }
    }
    AXD_F1_CK(cudaStreamSynchronize(compute_stream_));
    embd_pin_pending_ = false;

    if (argmax_out) {
      for (int s = 0; s < n_seqs; ++s) argmax_out[s] = 0;
      for (int k = 0; k < n_finished; ++k) {
        argmax_out[finished_slice_idx[static_cast<size_t>(k)]] = h_argmax_pin_[k];
      }
    }

    for (int s = 0; s < n_seqs; ++s) {
      const auto& sl = slices[static_cast<size_t>(s)];
      const int sid = sl.slot_id;
      int& cur_seq = slot_seq_len_[static_cast<size_t>(sid)];
      int& cur_max_seq = slot_max_seq_[static_cast<size_t>(sid)];
      cur_seq += static_cast<int>(sl.tokens.size());
      cur_max_seq = std::max(cur_max_seq, cur_seq);
      if (use_paged_kv_ && has_swa_layers_ && cur_seq > uniform_swa_win_ + kPrefillChunkSize) {
        paged_swa_.trim_swa_prefix(sid, cur_seq - uniform_swa_win_);
      }
      if (sid == 0) {
        seq_len_ = cur_seq;
        max_seq_since_reset_ = cur_max_seq;
      }
    }

    const auto t1 = std::chrono::steady_clock::now();
    stats_.prefill_tokens += static_cast<uint64_t>(total_m);
    stats_.prefill_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return n_finished;
  }

  int32_t decode_one(int32_t token_id, float* logits_out, bool keep_device_logits) override {
    AXD_F1_CK(cudaSetDevice(cfg_.device));
    if (seq_len_ >= cfg_.max_context) {
      vx::fail("Fitq1EngineBackend::decode_one: seq_len {} reached max_context {}",
               seq_len_, cfg_.max_context);
    }
    if (use_paged_kv_) {
      BatchSeqWindow w;
      w.slot_id = 0;
      w.tokens = {token_id};
      int32_t next_tok = 0;
      evaluate_batch_internal(std::span<const BatchSeqWindow>(&w, 1), &next_tok,
                              keep_device_logits || (logits_out != nullptr), nullptr, nullptr, nullptr);
      if (logits_out) copy_logit_row(0, logits_out);
      BatchSlotCommit c{0, {0}};
      commit_batch_paths(std::span<const BatchSlotCommit>(&c, 1));
      return next_tok;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const int32_t pos = seq_len_;
    forward_body(&token_id, 1, seq_len_, &pos, nullptr, nullptr, nullptr,
                 /*is_prefill_chunk=*/false, /*last_token_logits_only=*/false,
                 /*need_host_logits=*/(logits_out != nullptr),
                 /*want_top20=*/false, /*skip_lm_head=*/false, {},
                 keep_device_logits);
    AXD_F1_CK(cudaMemcpyAsync(h_argmax_pin_, d_argmax_, sizeof(int32_t),
                              cudaMemcpyDeviceToHost, compute_stream_));
    if (logits_out) {
      AXD_F1_CK(cudaMemcpyAsync(logits_out, d_logits_,
                                static_cast<size_t>(spec_.n_vocab) * sizeof(float),
                                cudaMemcpyDeviceToHost, compute_stream_));
    }
    AXD_F1_CK(cudaStreamSynchronize(compute_stream_));
    const int32_t next_tok = h_argmax_pin_[0];
    seq_len_ += 1;
    max_seq_since_reset_ = std::max(max_seq_since_reset_, seq_len_);
    slot_seq_len_[0] = seq_len_;
    slot_max_seq_[0] = max_seq_since_reset_;
    const auto t1 = std::chrono::steady_clock::now();
    stats_.decode_steps += 1;
    stats_.decode_tokens += 1;
    stats_.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return next_tok;
  }

  void evaluate_tree(const TreeWindow& tree,
                     int32_t* argmax_per_node,
                     float* logits_out,
                     Top20Row* top20_out,
                     bool keep_device_logits) override {
    AXD_F1_CK(cudaSetDevice(cfg_.device));
    const int M = static_cast<int>(tree.tokens.size());
    if (M <= 0 || M > kMaxSpecWindow) {
      vx::fail("Fitq1EngineBackend::evaluate_tree: M={} out of [1, {}]", M, kMaxSpecWindow);
    }
    if (static_cast<int>(tree.parent.size()) != M) {
      vx::fail("Fitq1EngineBackend::evaluate_tree: parent.size() != tokens.size()");
    }
    if (seq_len_ >= cfg_.max_context) {
      vx::fail("Fitq1EngineBackend::evaluate_tree: seq_len {} reached max_context {}",
               seq_len_, cfg_.max_context);
    }
    if (static_cast<int64_t>(seq_len_) + M >
        static_cast<int64_t>(cfg_.max_context) + kMaxSpecWindow) {
      vx::fail("Fitq1EngineBackend::evaluate_tree: seq_len {} + M {} exceeds KV buffer capacity",
               seq_len_, M);
    }
    if (use_paged_kv_) {
      BatchSeqWindow w;
      w.slot_id = 0;
      w.tokens = tree.tokens;
      w.parent = tree.parent;
      evaluate_batch_internal(std::span<const BatchSeqWindow>(&w, 1), argmax_per_node,
                              keep_device_logits || (logits_out != nullptr), nullptr, nullptr, top20_out);
      last_tree_m_ = M;
      if (logits_out) {
        for (int m = 0; m < M; ++m) {
          copy_logit_row(m, logits_out + static_cast<size_t>(m) * spec_.n_vocab);
        }
      }
      return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int32_t> depth(static_cast<size_t>(M), 0);
    std::vector<int32_t> pos(static_cast<size_t>(M), 0);
    std::vector<uint32_t> mask(static_cast<size_t>(M), 0u);
    last_slots_swa_.resize(static_cast<size_t>(M));
    last_slots_glob_.resize(static_cast<size_t>(M));

    int swa_ring = std::max(1024, kPrefillChunkSize);
    for (int l = 0; l < spec_.n_layer; ++l) {
      if (spec_.layers[static_cast<size_t>(l)].is_sliding && layers_[static_cast<size_t>(l)].swa_ring_cap > 0) {
        swa_ring = layers_[static_cast<size_t>(l)].swa_ring_cap;
        break;
      }
    }
    for (int m = 0; m < M; ++m) {
      if (m == 0) {
        depth[0] = 0;
        mask[0] = 1u;
      } else {
        const int p = tree.parent[static_cast<size_t>(m)];
        if (p < 0 || p >= m) vx::fail("evaluate_tree: invalid parent[{}] = {}", m, p);
        depth[static_cast<size_t>(m)] = depth[static_cast<size_t>(p)] + 1;
        mask[static_cast<size_t>(m)] = mask[static_cast<size_t>(p)] | (1u << m);
      }
      pos[static_cast<size_t>(m)] = seq_len_ + depth[static_cast<size_t>(m)];
      last_slots_swa_[static_cast<size_t>(m)] = swa_ring + m;
      last_slots_glob_[static_cast<size_t>(m)] = seq_len_ + m;
    }
    last_tree_m_ = M;

    const bool want_top20 = (top20_out != nullptr);
    forward_body(tree.tokens.data(), M, seq_len_,
                 pos.data(), last_slots_swa_.data(), last_slots_glob_.data(),
                 mask.data(), /*is_prefill_chunk=*/false, /*last_token_logits_only=*/false,
                 /*need_host_logits=*/(logits_out != nullptr), want_top20,
                 /*skip_lm_head=*/false, {}, keep_device_logits, nullptr, nullptr, nullptr, nullptr, nullptr,
                 /*need_argmax=*/(argmax_per_node != nullptr));

    if (argmax_per_node) {
      AXD_F1_CK(cudaMemcpyAsync(h_argmax_pin_, d_argmax_,
                                static_cast<size_t>(M) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, compute_stream_));
    }
    if (want_top20) {
      const size_t k_cnt = static_cast<size_t>(M) * kern::gpu::kTopK20;
      AXD_F1_CK(cudaMemcpyAsync(h_top20_val_pin_, d_top20_val_,
                                k_cnt * sizeof(float), cudaMemcpyDeviceToHost, compute_stream_));
      AXD_F1_CK(cudaMemcpyAsync(h_top20_idx_pin_, d_top20_idx_,
                                k_cnt * sizeof(int32_t), cudaMemcpyDeviceToHost, compute_stream_));
    }
    if (logits_out) {
      AXD_F1_CK(cudaMemcpyAsync(logits_out, d_logits_,
                                static_cast<size_t>(M) * spec_.n_vocab * sizeof(float),
                                cudaMemcpyDeviceToHost, compute_stream_));
    }
    AXD_F1_CK(cudaStreamSynchronize(compute_stream_));
    if (argmax_per_node) {
      std::memcpy(argmax_per_node, h_argmax_pin_, static_cast<size_t>(M) * sizeof(int32_t));
    }
    if (want_top20) {
      for (int m = 0; m < M; ++m) {
        std::memcpy(top20_out[m].vals, h_top20_val_pin_ + static_cast<size_t>(m) * Top20Row::kK,
                    Top20Row::kK * sizeof(float));
        std::memcpy(top20_out[m].ids, h_top20_idx_pin_ + static_cast<size_t>(m) * Top20Row::kK,
                    Top20Row::kK * sizeof(int32_t));
      }
    }
    const auto t1 = std::chrono::steady_clock::now();
    stats_.decode_steps += 1;
    stats_.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
  }

  void copy_logit_row(int row, float* dst_host) override {
    AXD_F1_CK(cudaSetDevice(cfg_.device));
    if (row < 0 || row >= logit_row_cap_ || !dst_host) {
      vx::fail("Fitq1EngineBackend::copy_logit_row: invalid row {} (cap={})", row, logit_row_cap_);
    }
    const float eff_mult = last_logits_scaled_ ? 1.0f : spec_.output_multiplier;
    const float eff_cap = last_logits_scaled_ ? 0.0f : spec_.final_logit_softcap;
    AXD_F1_CK(kern::gpu::gpu_copy_logit_row(
        compute_stream_, gpu_sampler_, d_logits_, row, spec_.n_vocab, eff_mult, eff_cap, dst_host));
  }

  RowLogprobsResult query_gpu_row_top_logprobs(int row, int32_t chosen_tok, int top_k) override {
    AXD_F1_CK(cudaSetDevice(cfg_.device));
    if (row < 0 || row >= logit_row_cap_) {
      vx::fail("Fitq1EngineBackend::query_gpu_row_top_logprobs: invalid row {} (cap={})", row, logit_row_cap_);
    }
    RowLogprobsResult res;
    int32_t ids[kern::gpu::kTopK20] = {};
    float lps[kern::gpu::kTopK20] = {};
    int cnt = 0;
    const float eff_mult = last_logits_scaled_ ? 1.0f : spec_.output_multiplier;
    const float eff_cap = last_logits_scaled_ ? 0.0f : spec_.final_logit_softcap;
    AXD_F1_CK(kern::gpu::gpu_query_row_top_logprobs(
        compute_stream_, gpu_sampler_, d_logits_, row, spec_.n_vocab,
        eff_mult, eff_cap, chosen_tok, top_k, res.chosen_logprob, ids, lps, cnt));
    res.top.reserve(static_cast<size_t>(cnt));
    for (int i = 0; i < cnt; ++i) {
      res.top.push_back(TopLogprobItem{ids[i], lps[i]});
    }
    return res;
  }

  void pipeline_prefill_chunk(int slot_id,
                              std::span<const int32_t> tokens,
                              std::span<const MultimodalEmbedSpan> mm_spans,
                              const float* h_in_hidden,
                              float* h_out_hidden,
                              bool is_last_chunk,
                              bool need_logits,
                              float* last_logits_out,
                              bool keep_device_logits,
                              int32_t* out_next_tok) override {
    validate_slot(slot_id);
    AXD_F1_CK(cudaSetDevice(cfg_.device));
    const int chunk = static_cast<int>(tokens.size());
    int& cur_seq = slot_seq_len_[static_cast<size_t>(slot_id)];
    int& cur_max_seq = slot_max_seq_[static_cast<size_t>(slot_id)];
    struct ActiveSlotGuard { int& t; int p; ~ActiveSlotGuard() { t = p; } } sg{active_prefill_slot_, active_prefill_slot_};
    active_prefill_slot_ = slot_id;
    std::vector<int32_t> pos(static_cast<size_t>(chunk));
    std::vector<int32_t> sl_swa, sl_glob;
    if (use_paged_kv_) {
      std::vector<std::pair<int32_t, int32_t>> cow_glob, cow_swa;
      if (!paged_glob_.prepare_write_range(slot_id, cur_seq, chunk, cow_glob)) {
        vx::fail("Fitq1EngineBackend::pipeline_prefill_chunk: paged global pool exhausted");
      }
      if (has_swa_layers_ && !paged_swa_.prepare_write_range(slot_id, cur_seq, chunk, cow_swa)) {
        vx::fail("Fitq1EngineBackend::pipeline_prefill_chunk: paged SWA pool exhausted");
      }
      exec_paged_cow_copies(cow_swa, cow_glob);
      upload_slot_block_table(slot_id);
      sl_glob.resize(static_cast<size_t>(chunk));
      if (has_swa_layers_) sl_swa.resize(static_cast<size_t>(chunk));
    }
    for (int i = 0; i < chunk; ++i) {
      pos[static_cast<size_t>(i)] = cur_seq + i;
      if (use_paged_kv_) {
        sl_glob[static_cast<size_t>(i)] = paged_glob_.physical_row(slot_id, cur_seq + i);
        if (has_swa_layers_) sl_swa[static_cast<size_t>(i)] = paged_swa_.physical_row(slot_id, cur_seq + i);
      }
    }
    const int32_t* d_bt_swa = (use_paged_kv_ && has_swa_layers_)
                                  ? (d_block_tables_swa_ + static_cast<size_t>(slot_id) * bt_stride_)
                                  : nullptr;
    const int32_t* d_bt_glob = use_paged_kv_
                                   ? (d_block_tables_glob_ + static_cast<size_t>(slot_id) * bt_stride_)
                                   : nullptr;
    const bool run_head = stage_.is_last && is_last_chunk && need_logits;
    forward_body(tokens.data(), chunk, cur_seq, pos.data(),
                 sl_swa.empty() ? nullptr : sl_swa.data(),
                 sl_glob.empty() ? nullptr : sl_glob.data(),
                 nullptr, /*is_prefill_chunk=*/(chunk > 16),
                 /*last_token_logits_only=*/true,
                 /*need_host_logits=*/(run_head && last_logits_out != nullptr),
                 /*want_top20=*/false,
                 /*skip_lm_head=*/(!run_head),
                 mm_spans,
                 /*keep_device_logits=*/(run_head && keep_device_logits),
                 nullptr, d_bt_swa, d_bt_glob, h_in_hidden, h_out_hidden);
    cur_seq += chunk;
    cur_max_seq = std::max(cur_max_seq, cur_seq);
    if (slot_id == 0) { seq_len_ = cur_seq; max_seq_since_reset_ = cur_max_seq; }
    if (run_head) {
      if (out_next_tok) {
        AXD_F1_CK(cudaMemcpyAsync(out_next_tok, d_argmax_, sizeof(int32_t),
                                  cudaMemcpyDeviceToHost, compute_stream_));
      }
      if (last_logits_out) {
        AXD_F1_CK(cudaMemcpyAsync(last_logits_out, d_logits_,
                                  static_cast<size_t>(spec_.n_vocab) * sizeof(float),
                                  cudaMemcpyDeviceToHost, compute_stream_));
      }
    }
    AXD_F1_CK(cudaStreamSynchronize(compute_stream_));
  }

  void pipeline_eval_batch(std::span<const BatchSeqWindow> windows,
                           const float* h_in_hidden,
                           float* h_out_hidden,
                           int32_t* argmax_out,
                           bool keep_device_logits) override {
    evaluate_batch_internal(windows, argmax_out, keep_device_logits, h_in_hidden, h_out_hidden);
  }

  void pipeline_extract_hidden(std::span<const int32_t> tokens,
                               const float* h_in_hidden,
                               float* h_out_hidden,
                               bool apply_final_norm) override {
    AXD_F1_CK(cudaSetDevice(cfg_.device));
    const int chunk = static_cast<int>(tokens.size());
    if (chunk <= 0 || chunk > max_batch_) {
      vx::fail("Fitq1EngineBackend::pipeline_extract_hidden: chunk {} out of [1, {}]", chunk, max_batch_);
    }
    int& cur_seq = slot_seq_len_[0];
    if (static_cast<int64_t>(cur_seq) + static_cast<int64_t>(chunk) > static_cast<int64_t>(cfg_.max_context)) {
      vx::fail("Fitq1EngineBackend::pipeline_extract_hidden: seq_len {} + chunk {} > max_context {}",
               cur_seq, chunk, cfg_.max_context);
    }
    std::vector<int32_t> pos(static_cast<size_t>(chunk));
    std::vector<int32_t> sl_swa, sl_glob;
    if (use_paged_kv_) {
      if (!paged_glob_.ensure_capacity(0, cur_seq + chunk)) {
        vx::fail("Fitq1EngineBackend::pipeline_extract_hidden: paged global KV pool exhausted");
      }
      if (has_swa_layers_ && !paged_swa_.ensure_capacity(0, cur_seq + chunk)) {
        vx::fail("Fitq1EngineBackend::pipeline_extract_hidden: paged SWA KV pool exhausted");
      }
      upload_slot_block_table(0);
      sl_glob.resize(static_cast<size_t>(chunk));
      if (has_swa_layers_) sl_swa.resize(static_cast<size_t>(chunk));
    }
    for (int i = 0; i < chunk; ++i) {
      pos[static_cast<size_t>(i)] = cur_seq + i;
      if (use_paged_kv_) {
        sl_glob[static_cast<size_t>(i)] = paged_glob_.physical_row(0, cur_seq + i);
        if (has_swa_layers_) sl_swa[static_cast<size_t>(i)] = paged_swa_.physical_row(0, cur_seq + i);
      }
    }
    forward_body(tokens.data(), chunk, cur_seq, pos.data(),
                 sl_swa.empty() ? nullptr : sl_swa.data(),
                 sl_glob.empty() ? nullptr : sl_glob.data(),
                 nullptr, (chunk > 16), true, false, false, /*skip_lm_head=*/true, {}, false, nullptr,
                 use_paged_kv_ ? d_block_tables_swa_ : nullptr,
                 use_paged_kv_ ? d_block_tables_glob_ : nullptr,
                 h_in_hidden, apply_final_norm ? nullptr : h_out_hidden);
    if (apply_final_norm && h_out_hidden) {
      apply_norm(d_x_, d_output_norm_, d_output_norm_bias_, chunk, d_x_norm_);
      AXD_F1_CK(cudaMemcpyAsync(h_out_hidden, d_x_norm_,
                                static_cast<size_t>(chunk) * spec_.n_embd * sizeof(float),
                                cudaMemcpyDeviceToHost, compute_stream_));
    }
    AXD_F1_CK(cudaStreamSynchronize(compute_stream_));
    cur_seq += chunk;
    seq_len_ = cur_seq;
  }

  void query_gpu_tree_probs(int M, float temperature, float min_p,
                            const GpuLogitQuery& q, GpuRowProbStats& out,
                            const uint64_t* const* row_masks, int mask_words) override {
    query_gpu_tree_probs_offset(0, M, temperature, min_p, q, out, row_masks, mask_words);
  }

  void query_gpu_tree_probs_offset(int row_offset, int M, float temperature, float min_p,
                                   const GpuLogitQuery& q, GpuRowProbStats& out,
                                   const uint64_t* const* row_masks, int mask_words) override {
    AXD_F1_CK(cudaSetDevice(cfg_.device));
    if (row_offset < 0 || M <= 0 || M > kMaxSpecWindow || row_offset + M > logit_row_cap_ ||
        q.count < 0 || q.count > GpuLogitQuery::kMaxEdges) {
      vx::fail("Fitq1EngineBackend::query_gpu_tree_probs_offset: invalid off={} M={} cap={} q.count={}",
               row_offset, M, logit_row_cap_, q.count);
    }
    kern::gpu::DevEdgeQuery64 dq{};
    dq.count = q.count;
    for (int i = 0; i < q.count; ++i) {
      dq.row[i] = q.row[i];
      dq.tok[i] = q.tok[i];
    }
    const float eff_mult = last_logits_scaled_ ? 1.0f : spec_.output_multiplier;
    const float eff_cap = last_logits_scaled_ ? 0.0f : spec_.final_logit_softcap;
    AXD_F1_CK(kern::gpu::gpu_query_tree_probs(
        compute_stream_, gpu_sampler_, d_logits_ + static_cast<size_t>(row_offset) * spec_.n_vocab, M, spec_.n_vocab,
        eff_mult, eff_cap, temperature, min_p, dq,
        out.row_max, out.row_Z, out.edge_prob, row_masks, mask_words));
  }

  void query_gpu_row_tok_probs(int row, float temperature, float min_p,
                               float row_max, double row_Z,
                               const int32_t* tok_ids, int n_toks, float* probs_out,
                               const uint64_t* row_mask, int mask_words) override {
    AXD_F1_CK(cudaSetDevice(cfg_.device));
    if (row < 0 || row >= logit_row_cap_ || n_toks < 0 || n_toks > GpuLogitQuery::kMaxEdges) {
      vx::fail("Fitq1EngineBackend::query_gpu_row_tok_probs: invalid row={} (cap={}) n_toks={}",
               row, logit_row_cap_, n_toks);
    }
    if (n_toks == 0) return;
    kern::gpu::DevTokList64 dl{};
    dl.count = n_toks;
    for (int i = 0; i < n_toks; ++i) dl.ids[i] = tok_ids[i];
    const float eff_mult = last_logits_scaled_ ? 1.0f : spec_.output_multiplier;
    const float eff_cap = last_logits_scaled_ ? 0.0f : spec_.final_logit_softcap;
    AXD_F1_CK(kern::gpu::gpu_query_row_tok_probs(
        compute_stream_, gpu_sampler_, d_logits_, row, spec_.n_vocab,
        eff_mult, eff_cap, temperature, min_p, row_max, row_Z, dl, probs_out, row_mask, mask_words));
  }

  int32_t sample_gpu_residual_row(int row, float temperature, float min_p,
                                  float row_max, double row_Z,
                                  const GpuSparseSub& sub, double u_rand,
                                  const uint64_t* row_mask, int mask_words) override {
    AXD_F1_CK(cudaSetDevice(cfg_.device));
    if (row < 0 || row >= logit_row_cap_ || sub.count < 0 || sub.count > GpuSparseSub::kMaxEntries) {
      vx::fail("Fitq1EngineBackend::sample_gpu_residual_row: invalid row={} (cap={}) sub.count={}",
               row, logit_row_cap_, sub.count);
    }
    kern::gpu::DevSparseSub64 dsub{};
    dsub.count = sub.count;
    for (int i = 0; i < sub.count; ++i) {
      dsub.ids[i] = sub.ids[i];
      dsub.probs[i] = sub.probs[i];
    }
    const float eff_mult = last_logits_scaled_ ? 1.0f : spec_.output_multiplier;
    const float eff_cap = last_logits_scaled_ ? 0.0f : spec_.final_logit_softcap;
    int32_t out_tok = 0;
    AXD_F1_CK(kern::gpu::gpu_sample_residual_row(
        compute_stream_, gpu_sampler_, d_logits_, row, spec_.n_vocab,
        eff_mult, eff_cap, temperature, min_p, row_max, row_Z,
        dsub, u_rand, out_tok, row_mask, mask_words));
    return out_tok;
  }

  bool supports_gpu_dense_residual(int draft_device) const override {
    return stage_.is_last && (cfg_.device == draft_device);
  }

  int32_t sample_gpu_dense_residual_row(int row, const float* d_draft_row,
                                        float draft_mult, float draft_softcap,
                                        float draft_row_max, double draft_row_Z,
                                        float temperature, float min_p,
                                        float target_row_max, double target_row_Z,
                                        double u_rand,
                                        const uint64_t* row_mask, int mask_words) override {
    AXD_F1_CK(cudaSetDevice(cfg_.device));
    if (row < 0 || row >= logit_row_cap_) {
      vx::fail("Fitq1EngineBackend::sample_gpu_dense_residual_row: invalid row={} (cap={})", row, logit_row_cap_);
    }
    const float eff_mult = last_logits_scaled_ ? 1.0f : spec_.output_multiplier;
    const float eff_cap = last_logits_scaled_ ? 0.0f : spec_.final_logit_softcap;
    int32_t out_tok = 0;
    AXD_F1_CK(kern::gpu::gpu_sample_dense_residual_row(
        compute_stream_, gpu_sampler_, d_logits_, row, spec_.n_vocab,
        eff_mult, eff_cap, d_draft_row, draft_mult, draft_softcap,
        temperature, min_p, target_row_max, target_row_Z, draft_row_max, draft_row_Z,
        u_rand, out_tok, row_mask, mask_words));
    return out_tok;
  }

  void commit_tree_path(std::span<const int32_t> accepted_nodes) override {
    if (accepted_nodes.empty()) return;
    if (use_paged_kv_) {
      BatchSlotCommit c{0, std::vector<int32_t>(accepted_nodes.begin(), accepted_nodes.end())};
      commit_batch_paths(std::span<const BatchSlotCommit>(&c, 1));
      return;
    }
    AXD_F1_CK(cudaSetDevice(cfg_.device));
    const int K = static_cast<int>(accepted_nodes.size());
    if (K > kMaxSpecWindow) vx::fail("commit_tree_path: accepted_nodes.size() {} > {}", K, kMaxSpecWindow);
    if (seq_len_ + K > cfg_.max_context) {
      vx::fail("commit_tree_path: seq_len {} + K {} exceeds max_context {}",
               seq_len_, K, cfg_.max_context);
    }
    Fitq1TreeCommitPlan32 cplan{};
    cplan.seq_base = seq_len_;
    for (int step = 0; step < K; ++step) {
      const int node = accepted_nodes[static_cast<size_t>(step)];
      if (node < 0 || node >= last_tree_m_) vx::fail("commit_tree_path: node {} out of range", node);
      cplan.src_swa[step] = last_slots_swa_[static_cast<size_t>(node)];
      cplan.src_glob[step] = last_slots_glob_[static_cast<size_t>(node)];
    }
    const int max_kv_blocks = (max_kv_dim_ + 255) / 256;
    const dim3 grid(static_cast<unsigned>(std::max(1, max_kv_blocks)),
                    static_cast<unsigned>(stage_.l_end - stage_.l_begin));
    if (kv_fp4_) {
      k_fitq1_commit_kv_all_layers<2><<<grid, 256, 0, compute_stream_>>>(d_kv_commit_descs_, cplan, K);
    } else if (kv_int8_) {
      k_fitq1_commit_kv_all_layers<1><<<grid, 256, 0, compute_stream_>>>(d_kv_commit_descs_, cplan, K);
    } else {
      k_fitq1_commit_kv_all_layers<0><<<grid, 256, 0, compute_stream_>>>(d_kv_commit_descs_, cplan, K);
    }
    seq_len_ += K;
    max_seq_since_reset_ = std::max(max_seq_since_reset_, seq_len_);
    slot_seq_len_[0] = seq_len_;
    slot_max_seq_[0] = max_seq_since_reset_;
    stats_.decode_tokens += accepted_nodes.size();
  }

  void evaluate_batch(std::span<const BatchSeqWindow> windows,
                      int32_t* argmax_out,
                      bool keep_device_logits) override {
    evaluate_batch_internal(windows, argmax_out, keep_device_logits, nullptr, nullptr);
  }

  void evaluate_batch_internal(std::span<const BatchSeqWindow> windows,
                               int32_t* argmax_out,
                               bool keep_device_logits,
                               const float* h_in_hidden,
                               float* h_out_hidden,
                               Top20Row* top20_out = nullptr) {
    AXD_F1_CK(cudaSetDevice(cfg_.device));
    const int n_seqs = static_cast<int>(windows.size());
    if (n_seqs <= 0 || n_seqs > max_slots_) {
      vx::fail("Fitq1EngineBackend::evaluate_batch: n_seqs={} out of [1, {}]", n_seqs, max_slots_);
    }
    const int max_total_m = std::min(kMaxBatchTokens, max_batch_);
    int total_m = 0;
    int max_seq_toks = 0;
    int max_prefix_len = 0;
    uint8_t used_slots[kMaxBatchSlots] = {};
    for (int s = 0; s < n_seqs; ++s) {
      const auto& w = windows[static_cast<size_t>(s)];
      validate_slot(w.slot_id);
      if (used_slots[static_cast<size_t>(w.slot_id)] != 0u) {
        vx::fail("Fitq1EngineBackend::evaluate_batch: duplicate slot_id {}", w.slot_id);
      }
      used_slots[static_cast<size_t>(w.slot_id)] = 1u;
      const int mc = static_cast<int>(w.tokens.size());
      if (mc <= 0 || mc > kMaxSpecWindow) {
        vx::fail("Fitq1EngineBackend::evaluate_batch: slot {} tokens.size()={} out of [1, {}]",
                 w.slot_id, mc, kMaxSpecWindow);
      }
      if (!w.parent.empty() && static_cast<int>(w.parent.size()) != mc) {
        vx::fail("Fitq1EngineBackend::evaluate_batch: slot {} parent.size() != tokens.size()", w.slot_id);
      }
      const int sl = slot_seq_len_[static_cast<size_t>(w.slot_id)];
      if (sl >= cfg_.max_context) {
        vx::fail("Fitq1EngineBackend::evaluate_batch: slot {} seq_len {} reached max_context {}",
                 w.slot_id, sl, cfg_.max_context);
      }
      if (static_cast<int64_t>(sl) + mc > static_cast<int64_t>(cfg_.max_context) + kMaxSpecWindow) {
        vx::fail("Fitq1EngineBackend::evaluate_batch: slot {} seq_len {} + M {} exceeds KV capacity",
                 w.slot_id, sl, mc);
      }
      total_m += mc;
      max_seq_toks = std::max(max_seq_toks, mc);
      max_prefix_len = std::max(max_prefix_len, sl);
    }
    if (total_m > max_total_m) {
      vx::fail("Fitq1EngineBackend::evaluate_batch: total tokens {} exceeds max_batch_tokens {}",
               total_m, max_total_m);
    }
    if (stage_.is_last && keep_device_logits && total_m > logit_row_cap_) {
      vx::fail("Fitq1EngineBackend::evaluate_batch: keep_device_logits requested for M={} > logit_row_cap {}",
               total_m, logit_row_cap_);
    }

    // Fast path when `max_slots_ == 1` and single sequence on slot 0 (full single-GPU model):
    if (h_in_hidden == nullptr && h_out_hidden == nullptr && stage_.is_first && stage_.is_last &&
        max_slots_ == 1 && n_seqs == 1 && windows[0].slot_id == 0) {
      TreeWindow tw;
      tw.tokens = windows[0].tokens;
      if (!windows[0].parent.empty()) {
        tw.parent = windows[0].parent;
      } else {
        tw.parent.resize(tw.tokens.size(), 0);
        for (size_t i = 1; i < tw.tokens.size(); ++i) tw.parent[i] = static_cast<int32_t>(i - 1);
      }
      evaluate_tree(tw, argmax_out, nullptr, nullptr, keep_device_logits);
      last_batch_recs_.clear();
      LastBatchRec rec;
      rec.slot_id = 0;
      rec.tok_offset = 0;
      rec.tok_count = static_cast<int>(tw.tokens.size());
      rec.slots_swa = last_slots_swa_;
      rec.slots_glob = last_slots_glob_;
      last_batch_recs_.push_back(std::move(rec));
      return;
    }

    const auto t0 = std::chrono::steady_clock::now();
    if (embd_pin_pending_ && ev_embd_copied_) {
      host_spin_wait_event(ev_embd_copied_);
      embd_pin_pending_ = false;
    }
    std::vector<int32_t> flat_tokens(static_cast<size_t>(total_m));
    std::vector<int32_t> flat_pos(static_cast<size_t>(total_m));
    std::vector<int32_t> flat_slots_swa(static_cast<size_t>(total_m));
    std::vector<int32_t> flat_slots_glob(static_cast<size_t>(total_m));
    std::vector<uint32_t> flat_mask(static_cast<size_t>(total_m));

    last_batch_recs_.clear();
    last_batch_recs_.reserve(static_cast<size_t>(n_seqs));

    const int swa_ring = (uniform_swa_ring_cap_ > 0) ? uniform_swa_ring_cap_ : std::max(1024, kPrefillChunkSize);
    const int swa_stride = uniform_swa_slot_stride_;
    const int glob_stride = uniform_glob_slot_stride_;
    const int paged_glob_scratch_base = paged_glob_blocks_ * kKvBlockSize;
    const int paged_swa_scratch_base = paged_swa_blocks_ * kKvBlockSize;

    int cur_off = 0;
    for (int s = 0; s < n_seqs; ++s) {
      const auto& w = windows[static_cast<size_t>(s)];
      const int sid = w.slot_id;
      const int mc = static_cast<int>(w.tokens.size());
      const int sl = slot_seq_len_[static_cast<size_t>(sid)];
      const bool direct_ar = (mc == 1 && w.parent.empty());
      if (use_paged_kv_) {
        if (direct_ar) {
          std::vector<std::pair<int32_t, int32_t>> cow_glob, cow_swa;
          if (!paged_glob_.prepare_write_range(sid, sl, 1, cow_glob)) {
            vx::fail("Fitq1EngineBackend::evaluate_batch: paged global KV pool exhausted for slot {}", sid);
          }
          if (has_swa_layers_ && !paged_swa_.prepare_write_range(sid, sl, 1, cow_swa)) {
            vx::fail("Fitq1EngineBackend::evaluate_batch: paged SWA KV pool exhausted for slot {}", sid);
          }
          exec_paged_cow_copies(cow_swa, cow_glob);
        }
        upload_slot_block_table(sid);
      }
      const int base_swa = use_paged_kv_ ? sid : (sid * swa_stride);
      const int base_glob = use_paged_kv_ ? sid : (sid * glob_stride);
      h_batch_seqs_swa_pin_[s] = kern::gpu::BatchSeqDesc{cur_off, mc, base_swa, sl};
      h_batch_seqs_glob_pin_[s] = kern::gpu::BatchSeqDesc{cur_off, mc, base_glob, sl};

      LastBatchRec rec;
      rec.slot_id = sid;
      rec.tok_offset = cur_off;
      rec.tok_count = mc;
      rec.slots_swa.resize(static_cast<size_t>(mc));
      rec.slots_glob.resize(static_cast<size_t>(mc));

      std::vector<int32_t> depth(static_cast<size_t>(mc), 0);
      for (int j = 0; j < mc; ++j) {
        uint32_t m_bit = 0u;
        if (j == 0) {
          depth[0] = 0;
          m_bit = 1u;
        } else if (w.parent.empty()) {
          depth[static_cast<size_t>(j)] = j;
          m_bit = (j < 31) ? ((2u << j) - 1u) : 0xFFFFFFFFu;
        } else {
          const int p = w.parent[static_cast<size_t>(j)];
          if (p < 0 || p >= j) vx::fail("evaluate_batch: invalid parent[{}] = {}", j, p);
          depth[static_cast<size_t>(j)] = depth[static_cast<size_t>(p)] + 1;
          m_bit = flat_mask[static_cast<size_t>(cur_off + p)] | (1u << j);
        }
        const int pos_j = sl + depth[static_cast<size_t>(j)];
        int dst_swa = 0;
        int dst_glob = 0;
        if (use_paged_kv_) {
          dst_glob = direct_ar ? paged_glob_.physical_row(sid, pos_j)
                               : (paged_glob_scratch_base + sid * kMaxSpecWindow + j);
          dst_swa = has_swa_layers_
                        ? (direct_ar ? paged_swa_.physical_row(sid, pos_j)
                                     : (paged_swa_scratch_base + sid * kMaxSpecWindow + j))
                        : 0;
        } else {
          dst_swa = direct_ar ? (base_swa + (pos_j % swa_ring)) : (base_swa + swa_ring + j);
          dst_glob = base_glob + sl + j;
        }
        const size_t gi = static_cast<size_t>(cur_off + j);
        flat_tokens[gi] = w.tokens[static_cast<size_t>(j)];
        flat_pos[gi] = pos_j;
        flat_slots_swa[gi] = dst_swa;
        flat_slots_glob[gi] = dst_glob;
        flat_mask[gi] = m_bit;
        h_tok_seq_id_pin_[gi] = s;
        rec.slots_swa[static_cast<size_t>(j)] = dst_swa;
        rec.slots_glob[static_cast<size_t>(j)] = dst_glob;
      }
      last_batch_recs_.push_back(std::move(rec));
      cur_off += mc;
    }

    AXD_F1_CK(cudaMemcpyAsync(d_batch_seqs_swa_, h_batch_seqs_swa_pin_,
                              static_cast<size_t>(n_seqs) * sizeof(kern::gpu::BatchSeqDesc),
                              cudaMemcpyHostToDevice, compute_stream_));
    AXD_F1_CK(cudaMemcpyAsync(d_batch_seqs_glob_, h_batch_seqs_glob_pin_,
                              static_cast<size_t>(n_seqs) * sizeof(kern::gpu::BatchSeqDesc),
                              cudaMemcpyHostToDevice, compute_stream_));
    AXD_F1_CK(cudaMemcpyAsync(d_tok_seq_id_, h_tok_seq_id_pin_,
                              static_cast<size_t>(total_m) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, compute_stream_));

    BatchRunArgs bargs{};
    bargs.n_seqs = n_seqs;
    bargs.max_seq_toks = max_seq_toks;
    bargs.max_prefix_len = max_prefix_len;
    bargs.d_seqs_swa = d_batch_seqs_swa_;
    bargs.d_seqs_glob = d_batch_seqs_glob_;
    bargs.d_tok_seq_id = d_tok_seq_id_;
    bargs.d_bt_swa = use_paged_kv_ ? d_block_tables_swa_ : nullptr;
    bargs.d_bt_glob = use_paged_kv_ ? d_block_tables_glob_ : nullptr;
    bargs.bt_stride = use_paged_kv_ ? bt_stride_ : 0;

    const bool want_top20 = (stage_.is_last && top20_out != nullptr);
    forward_body(flat_tokens.data(), total_m, max_prefix_len,
                 flat_pos.data(), flat_slots_swa.data(), flat_slots_glob.data(),
                 flat_mask.data(), /*is_prefill_chunk=*/false, /*last_token_logits_only=*/false,
                 /*need_host_logits=*/false, want_top20,
                 /*skip_lm_head=*/(!stage_.is_last), {}, keep_device_logits, &bargs,
                 nullptr, nullptr, h_in_hidden, h_out_hidden,
                 /*need_argmax=*/(argmax_out != nullptr));

    if (stage_.is_last && argmax_out) {
      AXD_F1_CK(cudaMemcpyAsync(h_argmax_pin_, d_argmax_,
                                static_cast<size_t>(total_m) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, compute_stream_));
    }
    if (want_top20) {
      const size_t k_cnt = static_cast<size_t>(total_m) * kern::gpu::kTopK20;
      AXD_F1_CK(cudaMemcpyAsync(h_top20_val_pin_, d_top20_val_,
                                k_cnt * sizeof(float), cudaMemcpyDeviceToHost, compute_stream_));
      AXD_F1_CK(cudaMemcpyAsync(h_top20_idx_pin_, d_top20_idx_,
                                k_cnt * sizeof(int32_t), cudaMemcpyDeviceToHost, compute_stream_));
    }
    AXD_F1_CK(cudaStreamSynchronize(compute_stream_));
    if (stage_.is_last && argmax_out) {
      std::memcpy(argmax_out, h_argmax_pin_, static_cast<size_t>(total_m) * sizeof(int32_t));
    }
    if (want_top20) {
      for (int m = 0; m < total_m; ++m) {
        std::memcpy(top20_out[m].vals, h_top20_val_pin_ + static_cast<size_t>(m) * Top20Row::kK,
                    Top20Row::kK * sizeof(float));
        std::memcpy(top20_out[m].ids, h_top20_idx_pin_ + static_cast<size_t>(m) * Top20Row::kK,
                    Top20Row::kK * sizeof(int32_t));
      }
    }
    const auto t1 = std::chrono::steady_clock::now();
    stats_.decode_steps += 1;
    stats_.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
  }

  void commit_batch_paths(std::span<const BatchSlotCommit> commits) override {
    if (commits.empty()) return;
    if (stage_.is_first && stage_.is_last && max_slots_ == 1 && commits.size() == 1 && commits[0].slot_id == 0 && last_batch_recs_.empty()) {
      commit_tree_path(commits[0].accepted_nodes);
      return;
    }
    AXD_F1_CK(cudaSetDevice(cfg_.device));
    const int swa_ring = (uniform_swa_ring_cap_ > 0) ? uniform_swa_ring_cap_ : std::max(1024, kPrefillChunkSize);
    const int swa_stride = uniform_swa_slot_stride_;
    const int glob_stride = uniform_glob_slot_stride_;

    std::vector<int32_t> src_swa, dst_swa, src_glob, dst_glob;
    size_t total_accepted = 0;

    for (const auto& c : commits) {
      if (c.accepted_nodes.empty()) continue;
      validate_slot(c.slot_id);
      const LastBatchRec* rec = nullptr;
      for (const auto& r : last_batch_recs_) {
        if (r.slot_id == c.slot_id) { rec = &r; break; }
      }
      if (!rec) vx::fail("commit_batch_paths: slot {} not in last evaluate_batch()", c.slot_id);
      const int K = static_cast<int>(c.accepted_nodes.size());
      int& sl = slot_seq_len_[static_cast<size_t>(c.slot_id)];
      if (sl + K > cfg_.max_context) {
        vx::fail("commit_batch_paths: slot {} seq_len {} + K {} exceeds max_context {}",
                 c.slot_id, sl, K, cfg_.max_context);
      }
      const int base_swa = c.slot_id * swa_stride;
      const int base_glob = c.slot_id * glob_stride;
      if (use_paged_kv_) {
        std::vector<std::pair<int32_t, int32_t>> cow_glob, cow_swa;
        if (!paged_glob_.prepare_write_range(c.slot_id, sl, K, cow_glob)) {
          vx::fail("commit_batch_paths: paged global KV pool exhausted for slot {}", c.slot_id);
        }
        if (has_swa_layers_ && !paged_swa_.prepare_write_range(c.slot_id, sl, K, cow_swa)) {
          vx::fail("commit_batch_paths: paged SWA KV pool exhausted for slot {}", c.slot_id);
        }
        exec_paged_cow_copies(cow_swa, cow_glob);
      }
      for (int step = 0; step < K; ++step) {
        const int node = c.accepted_nodes[static_cast<size_t>(step)];
        if (node < 0 || node >= rec->tok_count) {
          vx::fail("commit_batch_paths: slot {} node {} out of [0, {})", c.slot_id, node, rec->tok_count);
        }
        const int s_swa = rec->slots_swa[static_cast<size_t>(node)];
        const int d_swa = use_paged_kv_
                              ? (has_swa_layers_ ? paged_swa_.physical_row(c.slot_id, sl + step) : 0)
                              : (base_swa + ((sl + step) % swa_ring));
        if ((!use_paged_kv_ || has_swa_layers_) && s_swa != d_swa) {
          src_swa.push_back(s_swa);
          dst_swa.push_back(d_swa);
        }
        const int s_glob = rec->slots_glob[static_cast<size_t>(node)];
        const int d_glob = use_paged_kv_ ? paged_glob_.physical_row(c.slot_id, sl + step)
                                         : (base_glob + (sl + step));
        if (s_glob != d_glob) {
          src_glob.push_back(s_glob);
          dst_glob.push_back(d_glob);
        }
      }
      sl += K;
      slot_max_seq_[static_cast<size_t>(c.slot_id)] = std::max(slot_max_seq_[static_cast<size_t>(c.slot_id)], sl);
      if (use_paged_kv_ && has_swa_layers_ && sl > uniform_swa_win_ + kPrefillChunkSize) {
        paged_swa_.trim_swa_prefix(c.slot_id, sl - uniform_swa_win_);
      }
      if (use_paged_kv_) {
        upload_slot_block_table(c.slot_id);
      }
      if (c.slot_id == 0) {
        seq_len_ = sl;
        max_seq_since_reset_ = slot_max_seq_[0];
      }
      total_accepted += static_cast<size_t>(K);
    }

    const int n_swa = static_cast<int>(src_swa.size());
    const int n_glob = static_cast<int>(src_glob.size());
    if (n_swa > 0 || n_glob > 0) {
      if (embd_pin_pending_ && ev_embd_copied_) {
        host_spin_wait_event(ev_embd_copied_);
        embd_pin_pending_ = false;
      }
      if (n_swa > 0) {
        std::memcpy(h_batch_commit_src_swa_pin_, src_swa.data(), static_cast<size_t>(n_swa) * sizeof(int32_t));
        std::memcpy(h_batch_commit_dst_swa_pin_, dst_swa.data(), static_cast<size_t>(n_swa) * sizeof(int32_t));
        AXD_F1_CK(cudaMemcpyAsync(d_batch_commit_src_swa_, h_batch_commit_src_swa_pin_,
                                  static_cast<size_t>(n_swa) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, compute_stream_));
        AXD_F1_CK(cudaMemcpyAsync(d_batch_commit_dst_swa_, h_batch_commit_dst_swa_pin_,
                                  static_cast<size_t>(n_swa) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, compute_stream_));
      }
      if (n_glob > 0) {
        std::memcpy(h_batch_commit_src_glob_pin_, src_glob.data(), static_cast<size_t>(n_glob) * sizeof(int32_t));
        std::memcpy(h_batch_commit_dst_glob_pin_, dst_glob.data(), static_cast<size_t>(n_glob) * sizeof(int32_t));
        AXD_F1_CK(cudaMemcpyAsync(d_batch_commit_src_glob_, h_batch_commit_src_glob_pin_,
                                  static_cast<size_t>(n_glob) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, compute_stream_));
        AXD_F1_CK(cudaMemcpyAsync(d_batch_commit_dst_glob_, h_batch_commit_dst_glob_pin_,
                                  static_cast<size_t>(n_glob) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, compute_stream_));
      }
      if (ev_embd_copied_) {
        AXD_F1_CK(cudaEventRecord(ev_embd_copied_, compute_stream_));
        embd_pin_pending_ = true;
      }
      const int max_kv_blocks = (max_kv_dim_ + 255) / 256;
      const dim3 grid(static_cast<unsigned>(std::max(1, max_kv_blocks)),
                      static_cast<unsigned>(stage_.l_end - stage_.l_begin));
      if (kv_fp4_) {
        k_fitq1_commit_kv_batch_all_layers<2><<<grid, 256, 0, compute_stream_>>>(
            d_kv_commit_descs_, d_batch_commit_src_swa_, d_batch_commit_dst_swa_, n_swa,
            d_batch_commit_src_glob_, d_batch_commit_dst_glob_, n_glob);
      } else if (kv_int8_) {
        k_fitq1_commit_kv_batch_all_layers<1><<<grid, 256, 0, compute_stream_>>>(
            d_kv_commit_descs_, d_batch_commit_src_swa_, d_batch_commit_dst_swa_, n_swa,
            d_batch_commit_src_glob_, d_batch_commit_dst_glob_, n_glob);
      } else {
        k_fitq1_commit_kv_batch_all_layers<0><<<grid, 256, 0, compute_stream_>>>(
            d_kv_commit_descs_, d_batch_commit_src_swa_, d_batch_commit_dst_swa_, n_swa,
            d_batch_commit_src_glob_, d_batch_commit_dst_glob_, n_glob);
      }
    }
    last_batch_recs_.clear();
    stats_.decode_tokens += total_accepted;
  }

 private:
  void stage_embeddings_to_dev(const int32_t* token_ids, int M, float* d_dst) {
    if (embd_pin_pending_ && ev_embd_copied_) {
      host_spin_wait_event(ev_embd_copied_);
      embd_pin_pending_ = false;
    }
    auto fill_embeds = [&](float* dst_buf) {
      const int hw_t = static_cast<int>(std::thread::hardware_concurrency());
      const int nt = (M >= 128 && hw_t > 1) ? std::min({8, hw_t, M / 32}) : 1;
      if (nt <= 1) {
        for (int m = 0; m < M; ++m) {
          dequant_token_embedding(token_ids[m],
                                  dst_buf + static_cast<size_t>(m) * spec_.n_embd,
                                  spec_.embd_scale);
        }
      } else {
        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(nt - 1));
        for (int t = 1; t < nt; ++t) {
          const int m0 = (M * t) / nt;
          const int m1 = (M * (t + 1)) / nt;
          workers.emplace_back([&, m0, m1]() {
            for (int m = m0; m < m1; ++m) {
              dequant_token_embedding(token_ids[m],
                                      dst_buf + static_cast<size_t>(m) * spec_.n_embd,
                                      spec_.embd_scale);
            }
          });
        }
        const int m1_0 = M / nt;
        for (int m = 0; m < m1_0; ++m) {
          dequant_token_embedding(token_ids[m],
                                  dst_buf + static_cast<size_t>(m) * spec_.n_embd,
                                  spec_.embd_scale);
        }
        for (auto& w : workers) w.join();
      }
    };
    if (M <= h_embd_stage_cap_ && h_embd_stage_pin_) {
      fill_embeds(h_embd_stage_pin_);
      AXD_F1_CK(cudaMemcpyAsync(d_dst, h_embd_stage_pin_,
                                static_cast<size_t>(M) * spec_.n_embd * sizeof(float),
                                cudaMemcpyHostToDevice, compute_stream_));
      AXD_F1_CK(cudaEventRecord(ev_embd_copied_, compute_stream_));
      embd_pin_pending_ = true;
    } else {
      h_embd_dyn_.resize(static_cast<size_t>(M) * spec_.n_embd);
      fill_embeds(h_embd_dyn_.data());
      AXD_F1_CK(cudaMemcpyAsync(d_dst, h_embd_dyn_.data(),
                                static_cast<size_t>(M) * spec_.n_embd * sizeof(float),
                                cudaMemcpyHostToDevice, compute_stream_));
    }
    if (spec_.has_embed_norm) {
      kern::gpu::k_rmsnorm_rows<<<M, 256, 0, compute_stream_>>>(
          d_dst, spec_.n_embd, nullptr, spec_.n_embd, spec_.rms_eps, false, d_dst, spec_.n_embd);
    }
  }

  bool use_a16_for_rot(int rot_in) const noexcept {
    // FORMAT.md §9.2: matrices with rot_in == 1 MUST use the A16 (FP32) route even on the A8 route.
    return fitq1_a16_ || (rot_in <= 1);
  }

  bool layer_ffn_requires_gpu_a16(const model::LayerSpec& ls, const Fitq1LayerRuntime& rt) const noexcept {
    // CPU AVX2 FFN pool is A8-only; any FFN layer requiring A16 (meta.activation_route="a16", --exact, or rot_in<=1)
    // must execute its offloaded CPU slab on the GPU A16 streaming path instead of quantizing to A8.
    return use_a16_for_rot(rt.ffn_up_rot_in) ||
           use_a16_for_rot(rt.dn_rot_in) ||
           (ls.has_ffn_gate && use_a16_for_rot(rt.ffn_gate_rot_in));
  }

  void rotate_input(const float* d_in, const uint32_t* d_sign_in, int R, int K, int rot_in,
                    int8_t* dst_i8, float* dst_scale, int32_t* dst_sum, float* dst_f32,
                    float* dst_wsum = nullptr) {
    if (is_fitq2_) {
      if (use_a16_for_rot(rot_in)) {
        vx::dense_fitq2::launch_fitq2_rot_f32(
            d_in, d_sign_in, R, K, rot_in, dst_f32, compute_stream_);
      } else {
        vx::dense_fitq2::launch_fitq2_rot_a8(
            d_in, d_sign_in, R, K, rot_in, a8_block_size_,
            dst_i8, dst_scale, dst_sum, dst_wsum ? dst_wsum : d_act_wsum_,
            dst_f32, compute_stream_);
      }
      return;
    }
    if (use_a16_for_rot(rot_in)) {
      vx::dense_fitq1::launch_m5_fitq1_rot_f32(
          d_in, d_sign_in, R, K, rot_in, false, 0.0f, dst_f32, compute_stream_);
    } else {
      vx::dense_fitq1::launch_m5_fitq1_rot_a8(
          d_in, d_sign_in, R, K, rot_in, false, 0.0f,
          dst_i8, dst_scale, dst_sum, dst_f32, compute_stream_);
    }
  }

  void apply_norm(const float* d_in, const float* d_w, const float* d_b, int M, float* d_out) {
    if (spec_.norm_kind == model::NormKind::LayerNorm) {
      kern::gpu::k_layernorm_rows<<<M, 256, 0, compute_stream_>>>(
          d_in, spec_.n_embd, d_w, d_b, spec_.n_embd, spec_.rms_eps, d_out, spec_.n_embd);
    } else {
      kern::gpu::k_rmsnorm_rows<<<M, 256, 0, compute_stream_>>>(
          d_in, spec_.n_embd, d_w, spec_.n_embd, spec_.rms_eps, spec_.norm_add_unit_offset, d_out, spec_.n_embd);
    }
  }

  void add_bias(float* d_y, int ldy, const float* d_bias, int M, int cols) {
    if (!d_bias || M <= 0 || cols <= 0) return;
    const int tot = M * cols;
    kern::gpu::k_add_bias_rows<<<(tot + 255) / 256, 256, 0, compute_stream_>>>(d_y, ldy, d_bias, M, cols);
  }

  void run_exact_linear(const DevFitq1Mat& w, int R, const float* d_x_raw, int ldx,
                        float* y_out, int ld_y, bool add_to_y) {
    const int dt_code = (w.exact_dtype == vx::fitq::ExactDtype::F16)
                            ? 0
                            : ((w.exact_dtype == vx::fitq::ExactDtype::BF16) ? 1 : 2);
    const int grid = (w.nrows + 7) / 8;
    k_fitq1_exact_linear<<<grid, 256, 0, compute_stream_>>>(
        dt_code, w.d_exact_data, w.nrows, w.ncols, d_x_raw, ldx, R, y_out, ld_y, add_to_y);
  }

  void linear_prerot(const DevFitq1Mat& w, int R,
                     const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
                     const float* x_rot_f32,
                     float* y_out, int ld_y, bool add_to_y, float* y_tmp_opt = nullptr,
                     const float* x_raw_opt = nullptr, int ldx_raw = 0,
                     bool allow_imma4 = false,
                     const float* x_wsum = nullptr) {
    if (w.is_exact) {
      run_exact_linear(w, R, x_raw_opt, ldx_raw > 0 ? ldx_raw : w.ncols, y_out, ld_y, add_to_y);
      return;
    }
    const bool use_a16 = use_a16_for_rot(w.rot_in);
    const float* x_f32_eff = use_a16 ? (x_rot_f32 ? x_rot_f32 : x_raw_opt) : nullptr;
    if (w.is_fitq2) {
      if (w.is_plain8) {
        vx::dense_fitq2::launch_fitq2_plain8_linear(
            w.d_u8, w.d_s_row_f32, w.d_out_signs, w.rot_out, w.a8_block_size,
            x_i8, x_scale, x_f32_eff,
            R, w.nrows, w.ncols, ld_y, add_to_y, use_a16, false,
            y_out, y_tmp_opt, compute_stream_);
      } else {
        vx::dense_fitq2::launch_fitq2_packed_linear(
            w.code, w.d_streams, w.d_s_row_f32, w.d_out_signs, w.unit, w.rot_out, w.a8_block_size,
            x_i8, x_scale, x_sum, x_wsum ? x_wsum : d_act_wsum_, x_f32_eff,
            R, w.nrows, w.ncols, ld_y, add_to_y, use_a16, false,
            y_out, y_tmp_opt, compute_stream_);
      }
      return;
    }
    if (w.is_scaled_plain8 && !use_a16) {
      vx::dense_fitq1::launch_m5_fitq1_plain8_scaled_linear(
          w.d_u8, w.d_s_row, w.d_out_signs, w.unit, w.c256, w.rot_out,
          x_i8, x_scale, x_sum,
          R, w.nrows, w.ncols, ld_y, add_to_y, y_out, y_tmp_opt, compute_stream_);
      return;
    }
    if (w.is_plain8) {
      vx::dense_fitq1::launch_m5_fitq1_plain8_linear(
          w.d_u8, w.d_s_row, w.d_out_signs, w.rot_out,
          x_i8, x_scale, x_sum, x_f32_eff,
          R, w.nrows, w.ncols, ld_y, add_to_y, use_a16, false,
          y_out, y_tmp_opt, compute_stream_);
    } else {
      vx::dense_fitq1::launch_m5_fitq1_packed_linear(
          w.code, w.d_streams, w.d_s_row, w.d_out_signs, w.unit, w.c256, w.rot_out,
          x_i8, x_scale, x_sum, x_f32_eff,
          R, w.nrows, w.ncols, ld_y, add_to_y, use_a16, false,
          y_out, y_tmp_opt, compute_stream_, allow_imma4);
    }
  }

  static bool imma4_attn_prefill_enabled() {
    return vx::dense_fitq1::fitq1_imma4_mode_active() >= 2;
  }

  void run_gpu_ffn_dev_mats(const model::LayerSpec& ls, const Fitq1LayerRuntime& rt, int M,
                            const float* d_x_in, float* d_out, bool allow_imma4 = false) {
    const int n_ff = ls.n_ff;
    auto proj_in = [&](const DevFitq1Mat& w, float* dst) {
      if (!w.is_exact) {
        rotate_input(d_x_in, w.d_sign_in, M, spec_.n_embd, w.rot_in,
                     d_act_i8_, d_act_scale_, d_act_sum_, d_rot_f32_tmp_);
      }
      linear_prerot(w, M, d_act_i8_, d_act_scale_, d_act_sum_,
                    use_a16_for_rot(w.rot_in) ? d_rot_f32_tmp_ : nullptr,
                    dst, n_ff, false, nullptr, d_x_in, spec_.n_embd, allow_imma4);
    };
    if (ls.has_ffn_gate) {
      proj_in(rt.ffn_gate_mat, d_gate_buf_);
      add_bias(d_gate_buf_, n_ff, rt.d_b_ffn_gate, M, n_ff);
      apply_lora_target(rt, model::LoraTarget::FfnGate, d_x_in, spec_.n_embd, M, d_gate_buf_, n_ff);
      proj_in(rt.ffn_up_mat, d_up_buf_);
      add_bias(d_up_buf_, n_ff, rt.d_b_ffn_up, M, n_ff);
      apply_lora_target(rt, model::LoraTarget::FfnUp, d_x_in, spec_.n_embd, M, d_up_buf_, n_ff);
      if (!rt.ffn_down_mat.is_exact && !fitq1_a16_ &&
          rt.lora[static_cast<size_t>(model::LoraTarget::FfnDown)].empty() &&
          (is_fitq2_
               ? ((rt.ffn_down_mat.rot_in == 128 && (n_ff & 127) == 0) ||
                  (rt.ffn_down_mat.rot_in == 256 && (n_ff & 255) == 0) ||
                  (rt.ffn_down_mat.rot_in == 512 && (n_ff & 511) == 0))
               : ((rt.ffn_down_mat.rot_in == 512 && (n_ff & 511) == 0) ||
                  (rt.ffn_down_mat.rot_in == 256 && (n_ff & 255) == 0)))) {
        if (is_fitq2_) {
          vx::dense_fitq2::launch_fitq2_glu_rot_a8(
              d_gate_buf_, d_up_buf_, rt.ffn_down_mat.d_sign_in, M, n_ff, rt.ffn_down_mat.rot_in,
              a8_block_size_, spec_.act == model::ActKind::GeGLU,
              d_act_i8_, d_act_scale_, d_act_sum_, d_act_wsum_, d_up_buf_, compute_stream_);
        } else {
          vx::dense_fitq1::launch_m5_fitq1_glu_rot_a8(
              d_gate_buf_, d_up_buf_, rt.ffn_down_mat.d_sign_in, M, n_ff, rt.ffn_down_mat.rot_in,
              spec_.act == model::ActKind::GeGLU,
              d_act_i8_, d_act_scale_, d_act_sum_, d_up_buf_, compute_stream_);
        }
      } else {
        const int tot = M * n_ff;
        kern::gpu::k_glu_activate<<<(tot + 255) / 256, 256, 0, compute_stream_>>>(
            d_gate_buf_, d_up_buf_, tot, spec_.act == model::ActKind::GeGLU, d_gate_buf_);
        if (!rt.ffn_down_mat.is_exact) {
          rotate_input(d_gate_buf_, rt.ffn_down_mat.d_sign_in, M, n_ff, rt.ffn_down_mat.rot_in,
                       d_act_i8_, d_act_scale_, d_act_sum_, d_up_buf_);
        }
      }
    } else {
      proj_in(rt.ffn_up_mat, d_up_buf_);
      add_bias(d_up_buf_, n_ff, rt.d_b_ffn_up, M, n_ff);
      apply_lora_target(rt, model::LoraTarget::FfnUp, d_x_in, spec_.n_embd, M, d_up_buf_, n_ff);
      const int tot = M * n_ff;
      const int act_mode = (spec_.act == model::ActKind::GELU || spec_.act == model::ActKind::GeGLU)
                               ? 0
                               : ((spec_.act == model::ActKind::ReLU) ? 2 : 1);
      kern::gpu::k_mlp_activate_nongated<<<(tot + 255) / 256, 256, 0, compute_stream_>>>(
          d_up_buf_, tot, act_mode, d_gate_buf_);
      if (!rt.ffn_down_mat.is_exact) {
        rotate_input(d_gate_buf_, rt.ffn_down_mat.d_sign_in, M, n_ff, rt.ffn_down_mat.rot_in,
                     d_act_i8_, d_act_scale_, d_act_sum_, d_up_buf_);
      }
    }
    linear_prerot(rt.ffn_down_mat, M, d_act_i8_, d_act_scale_, d_act_sum_,
                  use_a16_for_rot(rt.ffn_down_mat.rot_in) ? d_up_buf_ : nullptr,
                  d_out, spec_.n_embd, false, nullptr, d_gate_buf_, n_ff, allow_imma4);
    add_bias(d_out, spec_.n_embd, rt.d_b_ffn_down, M, spec_.n_embd);
    apply_lora_target(rt, model::LoraTarget::FfnDown, d_gate_buf_, n_ff, M, d_out, spec_.n_embd);
  }

  // Runs one GPU FFN slice (`[gate]`, `up`, GLU/Act, `down`) from a contiguous device slab (`d_slab`).
  // When `apply_dn_rot_out` is false (multi-slab offload), accumulates `y_tilde` (`rot_out = 1`) into `d_ytilde_out`.
  // When `apply_dn_rot_out` is true (single-slab Full-VRAM), applies `dn_rot_out` (fused in IMMA epilogue!) and optionally adds into `d_ytilde_out`.
  void apply_lora_target(const Fitq1LayerRuntime& rt, model::LoraTarget tgt,
                         const float* d_in, int ldin, int M, float* d_out, int ldout,
                         int col_off = 0, int col_len = 0, int row_off = 0, int row_len = 0) {
    const auto& vec = rt.lora[static_cast<size_t>(tgt)];
    if (vec.empty() || !d_lora_tmp_) return;
    for (const auto& lp : vec) {
      const int eff_in = (col_len > 0) ? col_len : lp.in_dim;
      const int eff_out = (row_len > 0) ? row_len : lp.out_dim;
      const float* d_a = lp.d_A + col_off;
      const float* d_b = lp.d_B + static_cast<size_t>(row_off) * lp.rank;
      kern::gpu::launch_lora_add(compute_stream_, d_in, ldin, d_a, d_b, d_lora_tmp_,
                                 M, lp.rank, eff_in, eff_out, lp.scale, d_out, ldout, lp.in_dim);
    }
  }

  void run_gpu_ffn_slab(const model::LayerSpec& ls, const Fitq1LayerRuntime& rt,
                        const uint8_t* d_slab, const FfnSlabLayout& lo, int r0_slice, int n_slice,
                        int M, const float* d_x_norm_for_up_re_rot,
                        const int8_t* d_in_i8, const float* d_in_scale, const int32_t* d_in_sum,
                        const float* d_in_f32,
                        bool acc_init, float* d_ytilde_out,
                        bool apply_dn_rot_out = false, float* d_dn_tmp = nullptr,
                        bool allow_imma4 = false) {
    if (n_slice <= 0) return;
    const auto* u_st = reinterpret_cast<const uint32_t*>(d_slab + lo.off_up_streams);
    const auto* u_sr = reinterpret_cast<const uint16_t*>(d_slab + lo.off_up_srow);
    const auto* u_os = rt.up_has_osigns ? reinterpret_cast<const uint32_t*>(d_slab + lo.off_up_osigns) : nullptr;
    const auto* d_st = reinterpret_cast<const uint32_t*>(d_slab + lo.off_dn_streams);
    const auto* d_si = rt.dn_has_signin ? reinterpret_cast<const uint32_t*>(d_slab + lo.off_dn_signin) : nullptr;

    const bool gate_a16 = use_a16_for_rot(rt.ffn_gate_rot_in);
    const bool up_a16 = use_a16_for_rot(rt.ffn_up_rot_in);
    const bool dn_a16 = use_a16_for_rot(rt.dn_rot_in);

    if (ls.has_ffn_gate && lo.gu_fused_ok) {
      const auto* g_st = reinterpret_cast<const uint32_t*>(d_slab + lo.off_gate_streams);
      const auto* g_os = rt.gate_has_osigns ? reinterpret_cast<const uint32_t*>(d_slab + lo.off_gate_osigns) : nullptr;
      if (is_fitq2_) {
        const auto* g_sr_f32 = reinterpret_cast<const float*>(d_slab + lo.off_gate_srow);
        vx::dense_fitq2::Fitq2OutSeg4 segs2{};
        segs2.y[0] = d_gate_buf_; segs2.end_row[0] = n_slice;     segs2.ldy[0] = n_slice;
        segs2.y[1] = d_up_buf_;   segs2.end_row[1] = 2 * n_slice; segs2.ldy[1] = n_slice;
        segs2.nseg = 2;
        vx::dense_fitq2::launch_fitq2_packed_linear_segs(
            rt.gate_code, g_st, g_sr_f32, g_os, rt.gate_unit, rt.gate_rot_out, a8_block_size_,
            d_in_i8, d_in_scale, d_in_sum, d_ffn_in_wsum_, gate_a16 ? d_in_f32 : nullptr,
            M, 2 * n_slice, spec_.n_embd, segs2, /*add_to_y=*/false, gate_a16, false,
            compute_stream_);
      } else {
        const auto* g_sr = reinterpret_cast<const uint16_t*>(d_slab + lo.off_gate_srow);
        vx::dense_fitq1::Fitq1OutSeg4 segs{};
        segs.y[0] = d_gate_buf_; segs.end_row[0] = n_slice;     segs.ldy[0] = n_slice;
        segs.y[1] = d_up_buf_;   segs.end_row[1] = 2 * n_slice; segs.ldy[1] = n_slice;
        segs.nseg = 2;
        if (rt.d_gu_u8 && d_slab == rt.d_vram_slab && !gate_a16) {
          vx::dense_fitq1::launch_m5_fitq1_plain8_scaled_linear_segs(
              rt.d_gu_u8, g_sr, g_os, rt.gate_unit, rt.gate_c256, rt.gate_rot_out,
              d_in_i8, d_in_scale, d_in_sum,
              M, 2 * n_slice, spec_.n_embd, segs, /*add_to_y=*/false, compute_stream_);
        } else {
          vx::dense_fitq1::launch_m5_fitq1_packed_linear_segs(
              rt.gate_code, g_st, g_sr, g_os, rt.gate_unit, rt.gate_c256, rt.gate_rot_out,
              d_in_i8, d_in_scale, d_in_sum, gate_a16 ? d_in_f32 : nullptr,
              M, 2 * n_slice, spec_.n_embd, segs, /*add_to_y=*/false, gate_a16, false,
              compute_stream_, allow_imma4);
        }
      }
      if (rt.d_b_ffn_gate) add_bias(d_gate_buf_, n_slice, rt.d_b_ffn_gate + r0_slice, M, n_slice);
      if (rt.d_b_ffn_up) add_bias(d_up_buf_, n_slice, rt.d_b_ffn_up + r0_slice, M, n_slice);
    } else {
      if (ls.has_ffn_gate) {
        const auto* g_st = reinterpret_cast<const uint32_t*>(d_slab + lo.off_gate_streams);
        const auto* g_os = rt.gate_has_osigns ? reinterpret_cast<const uint32_t*>(d_slab + lo.off_gate_osigns) : nullptr;
        if (is_fitq2_) {
          const auto* g_sr_f32 = reinterpret_cast<const float*>(d_slab + lo.off_gate_srow);
          vx::dense_fitq2::launch_fitq2_packed_linear(
              rt.gate_code, g_st, g_sr_f32, g_os, rt.gate_unit, rt.gate_rot_out, a8_block_size_,
              d_in_i8, d_in_scale, d_in_sum, d_ffn_in_wsum_, gate_a16 ? d_in_f32 : nullptr,
              M, n_slice, spec_.n_embd, n_slice, /*add_to_y=*/false, gate_a16, false,
              d_gate_buf_, nullptr, compute_stream_);
        } else {
          const auto* g_sr = reinterpret_cast<const uint16_t*>(d_slab + lo.off_gate_srow);
          vx::dense_fitq1::launch_m5_fitq1_packed_linear(
              rt.gate_code, g_st, g_sr, g_os, rt.gate_unit, rt.gate_c256, rt.gate_rot_out,
              d_in_i8, d_in_scale, d_in_sum, gate_a16 ? d_in_f32 : nullptr,
              M, n_slice, spec_.n_embd, n_slice, /*add_to_y=*/false, gate_a16, false,
              d_gate_buf_, nullptr, compute_stream_, allow_imma4);
        }
        if (rt.d_b_ffn_gate) add_bias(d_gate_buf_, n_slice, rt.d_b_ffn_gate + r0_slice, M, n_slice);
      }

      const int8_t* up_i8 = d_in_i8;
      const float* up_sc = d_in_scale;
      const int32_t* up_sm = d_in_sum;
      const float* up_ws = d_ffn_in_wsum_;
      const float* up_f32 = d_in_f32;
      if (!rt.gu_share_rot) {
        rotate_input(d_x_norm_for_up_re_rot, rt.d_ffn_up_sign_in, M, spec_.n_embd, rt.ffn_up_rot_in,
                     d_act_i8_, d_act_scale_, d_act_sum_, d_rot_f32_tmp_, d_act_wsum_);
        up_i8 = d_act_i8_;
        up_sc = d_act_scale_;
        up_sm = d_act_sum_;
        up_ws = d_act_wsum_;
        up_f32 = d_rot_f32_tmp_;
      }
      if (is_fitq2_) {
        const auto* u_sr_f32 = reinterpret_cast<const float*>(d_slab + lo.off_up_srow);
        vx::dense_fitq2::launch_fitq2_packed_linear(
            rt.up_code, u_st, u_sr_f32, u_os, rt.up_unit, rt.up_rot_out, a8_block_size_,
            up_i8, up_sc, up_sm, up_ws, up_a16 ? up_f32 : nullptr,
            M, n_slice, spec_.n_embd, n_slice, /*add_to_y=*/false, up_a16, false,
            d_up_buf_, nullptr, compute_stream_);
      } else {
        vx::dense_fitq1::launch_m5_fitq1_packed_linear(
            rt.up_code, u_st, u_sr, u_os, rt.up_unit, rt.up_c256, rt.up_rot_out,
            up_i8, up_sc, up_sm, up_a16 ? up_f32 : nullptr,
            M, n_slice, spec_.n_embd, n_slice, /*add_to_y=*/false, up_a16, false,
            d_up_buf_, nullptr, compute_stream_, allow_imma4);
      }
      if (rt.d_b_ffn_up) add_bias(d_up_buf_, n_slice, rt.d_b_ffn_up + r0_slice, M, n_slice);
    }

    if (rt.has_ffn_in_lora) {
      if (ls.has_ffn_gate) {
        apply_lora_target(rt, model::LoraTarget::FfnGate, d_x_norm_for_up_re_rot, spec_.n_embd,
                          M, d_gate_buf_, n_slice, 0, 0, r0_slice, n_slice);
      }
      apply_lora_target(rt, model::LoraTarget::FfnUp, d_x_norm_for_up_re_rot, spec_.n_embd,
                        M, d_up_buf_, n_slice, 0, 0, r0_slice, n_slice);
    }

    if (ls.has_ffn_gate && !rt.has_ffn_dn_lora && !dn_a16 &&
        (is_fitq2_
             ? ((rt.dn_rot_in == 128 && (n_slice & 127) == 0) ||
                (rt.dn_rot_in == 256 && (n_slice & 255) == 0) ||
                (rt.dn_rot_in == 512 && (n_slice & 511) == 0))
             : ((rt.dn_rot_in == 512 && (n_slice & 511) == 0) ||
                (rt.dn_rot_in == 256 && (n_slice & 255) == 0)))) {
      if (is_fitq2_) {
        vx::dense_fitq2::launch_fitq2_glu_rot_a8(
            d_gate_buf_, d_up_buf_, d_si, M, n_slice, rt.dn_rot_in, a8_block_size_,
            spec_.act == model::ActKind::GeGLU,
            d_act_i8_, d_act_scale_, d_act_sum_, d_act_wsum_, d_up_buf_, compute_stream_);
      } else {
        vx::dense_fitq1::launch_m5_fitq1_glu_rot_a8(
            d_gate_buf_, d_up_buf_, d_si, M, n_slice, rt.dn_rot_in, spec_.act == model::ActKind::GeGLU,
            d_act_i8_, d_act_scale_, d_act_sum_, d_up_buf_, compute_stream_);
      }
    } else {
      const int glu_tot = M * n_slice;
      if (ls.has_ffn_gate) {
        kern::gpu::k_glu_activate<<<(glu_tot + 255) / 256, 256, 0, compute_stream_>>>(
            d_gate_buf_, d_up_buf_, glu_tot, spec_.act == model::ActKind::GeGLU, d_gate_buf_);
      } else {
        const int act_mode = (spec_.act == model::ActKind::GELU || spec_.act == model::ActKind::GeGLU)
                                 ? 0
                                 : ((spec_.act == model::ActKind::ReLU) ? 2 : 1);
        kern::gpu::k_mlp_activate_nongated<<<(glu_tot + 255) / 256, 256, 0, compute_stream_>>>(
            d_up_buf_, glu_tot, act_mode, d_gate_buf_);
      }
      rotate_input(d_gate_buf_, d_si, M, n_slice, rt.dn_rot_in,
                   d_act_i8_, d_act_scale_, d_act_sum_, d_up_buf_, d_act_wsum_);
    }

    if (is_fitq2_) {
      vx::dense_fitq2::launch_fitq2_packed_linear(
          rt.dn_code, d_st, rt.d_dn_s_row_f32,
          apply_dn_rot_out ? rt.d_dn_out_signs : nullptr,
          rt.dn_unit,
          apply_dn_rot_out ? rt.dn_rot_out : 1,
          a8_block_size_,
          d_act_i8_, d_act_scale_, d_act_sum_, d_act_wsum_, dn_a16 ? d_up_buf_ : nullptr,
          M, spec_.n_embd, n_slice, spec_.n_embd, /*add_to_y=*/acc_init, dn_a16, false,
          d_ytilde_out, d_dn_tmp, compute_stream_);
    } else if (rt.d_dn_u8 && d_slab == rt.d_vram_slab && !dn_a16) {
      vx::dense_fitq1::launch_m5_fitq1_plain8_scaled_linear(
          rt.d_dn_u8, rt.d_dn_s_row,
          apply_dn_rot_out ? rt.d_dn_out_signs : nullptr,
          rt.dn_unit, rt.dn_c256,
          apply_dn_rot_out ? rt.dn_rot_out : 1,
          d_act_i8_, d_act_scale_, d_act_sum_,
          M, spec_.n_embd, n_slice, spec_.n_embd, /*add_to_y=*/acc_init,
          d_ytilde_out, d_dn_tmp, compute_stream_);
    } else {
      vx::dense_fitq1::launch_m5_fitq1_packed_linear(
          rt.dn_code, d_st, rt.d_dn_s_row,
          apply_dn_rot_out ? rt.d_dn_out_signs : nullptr,
          rt.dn_unit, rt.dn_c256,
          apply_dn_rot_out ? rt.dn_rot_out : 1,
          d_act_i8_, d_act_scale_, d_act_sum_, dn_a16 ? d_up_buf_ : nullptr,
          M, spec_.n_embd, n_slice, spec_.n_embd, /*add_to_y=*/acc_init, dn_a16, false,
          d_ytilde_out, d_dn_tmp, compute_stream_, allow_imma4);
    }
    if (rt.has_ffn_dn_lora && apply_dn_rot_out) {
      apply_lora_target(rt, model::LoraTarget::FfnDown, d_gate_buf_, n_slice,
                        M, d_ytilde_out, spec_.n_embd, r0_slice, n_slice, 0, 0);
    }
  }

  struct BatchRunArgs {
    int n_seqs = 0;
    int max_seq_toks = 0;
    int max_prefix_len = 0;
    const kern::gpu::BatchSeqDesc* d_seqs_swa = nullptr;
    const kern::gpu::BatchSeqDesc* d_seqs_glob = nullptr;
    const int32_t* d_tok_seq_id = nullptr;
    const int32_t* d_bt_swa = nullptr;
    const int32_t* d_bt_glob = nullptr;
    int bt_stride = 0;
  };

  struct LastBatchRec {
    int slot_id = 0;
    int tok_offset = 0;
    int tok_count = 0;
    std::vector<int32_t> slots_swa;
    std::vector<int32_t> slots_glob;
  };

  void run_lm_head_slice(const float* d_final_in, int logit_rows, int argmax_off,
                         bool need_host_logits, bool want_top20, bool keep_device_logits,
                         bool need_argmax = true) {
    const bool head_a16 = use_a16_for_rot(head_.rot_in);
    bool fused_norm_rot = false;
    if (!head_.is_exact && !head_a16 && spec_.norm_kind == model::NormKind::RMSNorm && !d_output_norm_bias_) {
      if (is_fitq2_) {
        fused_norm_rot = vx::dense_fitq2::launch_fitq2_rmsnorm_rot_a8(
            d_final_in, d_output_norm_, spec_.rms_eps, spec_.norm_add_unit_offset,
            head_.d_sign_in, logit_rows, spec_.n_embd, head_.rot_in, head_.a8_block_size,
            d_act_i8_, d_act_scale_, d_act_sum_, d_act_wsum_, nullptr, compute_stream_);
      } else {
        fused_norm_rot = vx::dense_fitq1::launch_m5_fitq1_rmsnorm_rot_a8(
            d_final_in, d_output_norm_, spec_.rms_eps, spec_.norm_add_unit_offset,
            head_.d_sign_in, logit_rows, spec_.n_embd, head_.rot_in,
            d_act_i8_, d_act_scale_, d_act_sum_, nullptr, compute_stream_);
      }
    }
    if (!fused_norm_rot) {
      apply_norm(d_final_in, d_output_norm_, d_output_norm_bias_, logit_rows, d_x_norm_);
    }

    if (!head_.is_exact) {
      if (!fused_norm_rot) {
        rotate_input(d_x_norm_, head_.d_sign_in, logit_rows, spec_.n_embd, head_.rot_in,
                     d_act_i8_, d_act_scale_, d_act_sum_, d_rot_f32_tmp_, d_act_wsum_);
      }

      // Fast fused Packed FITQ 2.0 LM Head + 2-Stage Argmax (`rot_out == 1`, zero `d_logits` DRAM writeback!)
      if (head_.is_fitq2 && !head_.is_plain8 && head_.rot_out == 1 && !head_a16 &&
          !need_host_logits && !want_top20 && !keep_device_logits &&
          spec_.output_multiplier > 0.0f && (spec_.n_embd & 15) == 0 && (spec_.n_vocab & 15) == 0 &&
          logit_rows <= 8 && logit_rows <= kMaxBatchTokens) {
        vx::dense_fitq2::launch_fitq2_packed_lm_head_argmax(
            head_.code, head_.d_streams, head_.d_s_row_f32, head_.unit, head_.a8_block_size,
            d_act_i8_, d_act_scale_, d_act_sum_, d_act_wsum_,
            logit_rows, spec_.n_vocab, /*v0_offset=*/0, spec_.n_embd,
            spec_.output_multiplier, spec_.final_logit_softcap,
            d_lm_blk_val_, d_lm_blk_idx_,
            d_argmax_ + argmax_off, d_lm_max_val_, compute_stream_);
        return;
      }

      // Fast fused Plain8 LM Head + 2-Stage Argmax (zero global `d_logits` traffic across ALL batch sizes!)
      if (head_.is_plain8 && head_.rot_out == 1 && !need_host_logits && !want_top20 && !keep_device_logits &&
          spec_.output_multiplier > 0.0f) {
        if (head_.is_fitq2) {
          if (!head_a16 && (spec_.n_embd & 15) == 0 && logit_rows <= kMaxBatchTokens) {
            vx::dense_fitq2::launch_fitq2_plain8_lm_head_argmax(
                head_.d_u8, head_.d_s_row_f32, head_.a8_block_size,
                d_act_i8_, d_act_scale_,
                logit_rows, spec_.n_vocab, spec_.n_embd,
                d_lm_blk_val_, d_lm_blk_idx_,
                d_argmax_ + argmax_off, d_lm_max_val_, compute_stream_);
            return;
          }
        } else {
          if (logit_rows >= 2 && !head_a16 && (spec_.n_embd & 31) == 0 &&
              logit_rows <= kMaxBatchTokens) {
            const bool ok = vx::dense_fitq1::launch_m5_fitq1_plain8_imma_lm_argmax(
                head_.d_u8, head_.d_s_row,
                d_act_i8_, d_act_scale_, d_act_sum_,
                logit_rows, spec_.n_vocab, 0, spec_.n_embd,
                d_lm_blk_val_, d_lm_blk_idx_, d_lm_max_val_, d_argmax_ + argmax_off, compute_stream_);
            if (ok) return;
          }
          if (logit_rows <= 4 && (spec_.n_embd & 15) == 0) {
            const bool ok = vx::dense_fitq1::launch_m5_fitq1_plain8_lm_argmax(
                head_.d_u8, head_.d_s_row,
                d_act_i8_, d_act_scale_, d_act_sum_,
                head_a16 ? d_rot_f32_tmp_ : nullptr,
                logit_rows, spec_.n_vocab, 0, spec_.n_embd, head_a16,
                d_lm_blk_val_, d_lm_blk_idx_, d_lm_max_val_, d_argmax_ + argmax_off, compute_stream_);
            if (ok) return;
          }
        }
      }
    }

    linear_prerot(head_, logit_rows,
                  d_act_i8_, d_act_scale_, d_act_sum_,
                  head_a16 ? d_rot_f32_tmp_ : nullptr,
                  d_logits_, spec_.n_vocab, /*add_to_y=*/false, nullptr, d_x_norm_, spec_.n_embd);

    if (want_top20) {
      kern::gpu::launch_logit_softcap_and_topk20(
          compute_stream_, d_logits_, logit_rows, spec_.n_vocab,
          spec_.final_logit_softcap, spec_.output_multiplier, need_host_logits,
          d_top20_s1_val_, d_top20_s1_idx_, d_top20_val_, d_top20_idx_, d_argmax_ + argmax_off);
    } else if (need_argmax || need_host_logits || !keep_device_logits) {
      kern::gpu::launch_logit_softcap_and_argmax(
          compute_stream_, d_logits_, logit_rows, spec_.n_vocab,
          spec_.final_logit_softcap, d_argmax_ + argmax_off, spec_.output_multiplier,
          need_host_logits, d_argmax_pval_, d_argmax_pidx_);
    }
  }

  void run_lm_head(const float* d_final_in, int logit_rows, bool need_host_logits, bool want_top20,
                   bool keep_device_logits = false, bool need_argmax = true) {
    if (logit_rows <= logit_row_cap_) {
      run_lm_head_slice(d_final_in, logit_rows, 0, need_host_logits, want_top20, keep_device_logits, need_argmax);
      return;
    }
    if (need_host_logits || want_top20 || keep_device_logits) {
      vx::fail("Fitq1EngineBackend::run_lm_head: logit_rows {} > logit_row_cap {} with resident/host logits requested",
               logit_rows, logit_row_cap_);
    }
    for (int off = 0; off < logit_rows; off += logit_row_cap_) {
      const int chunk = std::min(logit_row_cap_, logit_rows - off);
      run_lm_head_slice(d_final_in + static_cast<size_t>(off) * spec_.n_embd,
                        chunk, off, false, false, false);
    }
  }

  void run_attention_sublayer(int l, float* d_xt, int M, int prefix_before,
                              const int32_t* d_pos, const int32_t* d_slots_swa,
                              const int32_t* d_slots_glob, const uint32_t* d_tree_mask,
                              const int32_t* d_prefix_len_ptr = nullptr,
                              bool attn_in_ready = false,
                              const float* next_ffn_norm_w = nullptr,
                              const uint32_t* next_ffn_sign_in = nullptr,
                              int next_ffn_rot_in = 1,
                              bool* out_ffn_in_ready = nullptr,
                              const BatchRunArgs* batch_args = nullptr,
                              const int32_t* single_bt_swa = nullptr,
                              const int32_t* single_bt_glob = nullptr,
                              const int32_t* d_vision_block_id = nullptr,
                              bool allow_attn_imma4 = false) {
    const auto& ls = spec_.layers[static_cast<size_t>(l)];
    const auto& rt = layers_[static_cast<size_t>(l)];

    // 1) Attn Norm (RMSNorm or LayerNorm) + Q/K/V/Gate Projection
    const DevFitq1Mat* shared_in = rt.shared_attn_in_mat(ls.k_eq_v, ls.has_attn_gate);
    bool shared_rot_ready = false;
    if (shared_in != nullptr) {
      const bool shared_a16 = use_a16_for_rot(shared_in->rot_in);
      if (attn_in_ready && !rt.has_qkv_lora && !shared_a16) {
        shared_rot_ready = true;
      } else {
        const bool fused_attn_nr =
            !rt.has_qkv_lora && !shared_a16 && spec_.norm_kind == model::NormKind::RMSNorm && !rt.d_attn_norm_bias &&
            (is_fitq2_
                 ? vx::dense_fitq2::launch_fitq2_rmsnorm_rot_a8(
                       d_xt, rt.d_attn_norm, spec_.rms_eps, spec_.norm_add_unit_offset,
                       shared_in->d_sign_in, M, spec_.n_embd, shared_in->rot_in, a8_block_size_,
                       d_act_i8_, d_act_scale_, d_act_sum_, d_act_wsum_, nullptr, compute_stream_)
                 : vx::dense_fitq1::launch_m5_fitq1_rmsnorm_rot_a8(
                       d_xt, rt.d_attn_norm, spec_.rms_eps, spec_.norm_add_unit_offset,
                       shared_in->d_sign_in, M, spec_.n_embd, shared_in->rot_in,
                       d_act_i8_, d_act_scale_, d_act_sum_, nullptr, compute_stream_));
        if (fused_attn_nr) {
          shared_rot_ready = true;
        } else {
          apply_norm(d_xt, rt.d_attn_norm, rt.d_attn_norm_bias, M, d_x_norm_);
          rotate_input(d_x_norm_, shared_in->d_sign_in, M, spec_.n_embd, shared_in->rot_in,
                       d_act_i8_, d_act_scale_, d_act_sum_, d_rot_f32_tmp_);
          shared_rot_ready = true;
        }
      }
    }

    if (rt.wqkvg.valid) {
      const bool qkvg_a16 = use_a16_for_rot(rt.wqkvg.rot_in);
      if (rt.wqkvg.is_fitq2) {
        vx::dense_fitq2::Fitq2OutSeg4 segs2{};
        segs2.nseg = rt.qkvg_nseg;
        for (int i = 0; i < rt.qkvg_nseg; ++i) {
          const uint8_t kind = rt.qkvg_seg_kind[i];
          segs2.y[i] = (kind == 0) ? d_q_
                       : ((kind == 1) ? d_k_raw_
                          : ((kind == 2) ? d_v_raw_ : d_attn_gate_));
          segs2.end_row[i] = rt.qkvg_end_row[i];
          segs2.ldy[i] = rt.qkvg_ldy[i];
        }
        vx::dense_fitq2::launch_fitq2_packed_linear_segs(
            rt.wqkvg.code, rt.wqkvg.d_streams, rt.wqkvg.d_s_row_f32, rt.wqkvg.d_out_signs,
            rt.wqkvg.unit, rt.wqkvg.rot_out, rt.wqkvg.a8_block_size,
            d_act_i8_, d_act_scale_, d_act_sum_, d_act_wsum_,
            qkvg_a16 ? d_rot_f32_tmp_ : nullptr,
            M, rt.wqkvg.nrows, rt.wqkvg.ncols, segs2, /*add_to_y=*/false,
            qkvg_a16, false, compute_stream_);
      } else {
        vx::dense_fitq1::Fitq1OutSeg4 segs{};
        segs.nseg = rt.qkvg_nseg;
        for (int i = 0; i < rt.qkvg_nseg; ++i) {
          const uint8_t kind = rt.qkvg_seg_kind[i];
          segs.y[i] = (kind == 0) ? d_q_
                      : ((kind == 1) ? d_k_raw_
                         : ((kind == 2) ? d_v_raw_ : d_attn_gate_));
          segs.end_row[i] = rt.qkvg_end_row[i];
          segs.ldy[i] = rt.qkvg_ldy[i];
        }
        const bool attn_imma4 = allow_attn_imma4 && (M >= 65);
        if (rt.wqkvg.is_scaled_plain8 && !qkvg_a16) {
          vx::dense_fitq1::launch_m5_fitq1_plain8_scaled_linear_segs(
              rt.wqkvg.d_u8, rt.wqkvg.d_s_row, rt.wqkvg.d_out_signs,
              rt.wqkvg.unit, rt.wqkvg.c256, rt.wqkvg.rot_out,
              d_act_i8_, d_act_scale_, d_act_sum_,
              M, rt.wqkvg.nrows, rt.wqkvg.ncols, segs, /*add_to_y=*/false, compute_stream_);
        } else {
          vx::dense_fitq1::launch_m5_fitq1_packed_linear_segs(
              rt.wqkvg.code, rt.wqkvg.d_streams, rt.wqkvg.d_s_row, rt.wqkvg.d_out_signs,
              rt.wqkvg.unit, rt.wqkvg.c256, rt.wqkvg.rot_out,
              d_act_i8_, d_act_scale_, d_act_sum_,
              qkvg_a16 ? d_rot_f32_tmp_ : nullptr,
              M, rt.wqkvg.nrows, rt.wqkvg.ncols, segs, /*add_to_y=*/false,
              qkvg_a16, false, compute_stream_, attn_imma4);
        }
      }
    } else if (rt.wqkv.valid) {
      if (!shared_rot_ready) {
        apply_norm(d_xt, rt.d_attn_norm, rt.d_attn_norm_bias, M, d_x_norm_);
        if (!rt.wqkv.is_exact) {
          rotate_input(d_x_norm_, rt.wqkv.d_sign_in, M, spec_.n_embd, rt.wqkv.rot_in,
                       d_act_i8_, d_act_scale_, d_act_sum_, d_rot_f32_tmp_);
        }
      }
      const bool attn_imma4 = allow_attn_imma4 && (M >= 65);
      linear_prerot(rt.wqkv, M, d_act_i8_, d_act_scale_, d_act_sum_,
                    use_a16_for_rot(rt.wqkv.rot_in) ? d_rot_f32_tmp_ : nullptr,
                    d_qkv_tmp_, rt.wqkv.nrows, false, nullptr, d_x_norm_, spec_.n_embd, attn_imma4);
      const int tot_qkv = M * (ls.q_dim() + 2 * ls.kv_dim());
      kern::gpu::k_split_qkv_rows<<<(tot_qkv + 255) / 256, 256, 0, compute_stream_>>>(
          d_qkv_tmp_, M, ls.q_dim(), ls.kv_dim(), d_q_, d_k_raw_, d_v_raw_);
      if (ls.has_attn_gate && rt.wgate.valid) {
        if (!shared_rot_ready && !rt.wgate.is_exact && (!rt.qkvg_share_rot || rt.wqkv.is_exact)) {
          rotate_input(d_x_norm_, rt.wgate.d_sign_in, M, spec_.n_embd, rt.wgate.rot_in,
                       d_act_i8_, d_act_scale_, d_act_sum_, d_rot_f32_tmp_);
        }
        linear_prerot(rt.wgate, M, d_act_i8_, d_act_scale_, d_act_sum_,
                      use_a16_for_rot(rt.wgate.rot_in) ? d_rot_f32_tmp_ : nullptr,
                      d_attn_gate_, rt.wgate.nrows, false, nullptr, d_x_norm_, spec_.n_embd, attn_imma4);
      }
    } else {
      bool rot_valid = shared_rot_ready;
      if (!shared_rot_ready) {
        apply_norm(d_xt, rt.d_attn_norm, rt.d_attn_norm_bias, M, d_x_norm_);
        if (!rt.wq.is_exact) {
          rotate_input(d_x_norm_, rt.wq.d_sign_in, M, spec_.n_embd, rt.wq.rot_in,
                       d_act_i8_, d_act_scale_, d_act_sum_, d_rot_f32_tmp_);
          rot_valid = true;
        }
      }
      const bool attn_imma4 = allow_attn_imma4 && (M >= 65);
      auto proj_attn = [&](const DevFitq1Mat& w, float* y_dst) {
        if (!w.valid) return;
        if (!w.is_exact && (!rot_valid || (!rt.qkvg_share_rot && &w != &rt.wq))) {
          rotate_input(d_x_norm_, w.d_sign_in, M, spec_.n_embd, w.rot_in,
                       d_act_i8_, d_act_scale_, d_act_sum_, d_rot_f32_tmp_);
          rot_valid = true;
        }
        linear_prerot(w, M, d_act_i8_, d_act_scale_, d_act_sum_,
                      use_a16_for_rot(w.rot_in) ? d_rot_f32_tmp_ : nullptr,
                      y_dst, w.nrows, false, nullptr, d_x_norm_, spec_.n_embd, attn_imma4);
      };
      proj_attn(rt.wq, d_q_);
      proj_attn(rt.wk, d_k_raw_);
      if (!ls.k_eq_v) proj_attn(rt.wv, d_v_raw_);
      if (ls.has_attn_gate) proj_attn(rt.wgate, d_attn_gate_);
    }

    if (rt.has_qkv_lora) {
      apply_lora_target(rt, model::LoraTarget::AttnQ, d_x_norm_, spec_.n_embd, M, d_q_, ls.q_dim());
      apply_lora_target(rt, model::LoraTarget::AttnK, d_x_norm_, spec_.n_embd, M, d_k_raw_, ls.kv_dim());
      if (!ls.k_eq_v) {
        apply_lora_target(rt, model::LoraTarget::AttnV, d_x_norm_, spec_.n_embd, M, d_v_raw_, ls.kv_dim());
      }
    }

    // 2) QK-Norm + RoPE (Standard / Llama3 / Linear / YaRN / LongRoPE) + KV Cache Write + FlashAttention
    const bool use_long_rope = (rt.d_rope_inv_freq_long != nullptr) &&
                               ((prefix_before + M) > ls.rope_llama3_orig_ctx);
    const float* d_rope_tbl = use_long_rope ? rt.d_rope_inv_freq_long : rt.d_rope_inv_freq_short;
    const float rope_mscale = use_long_rope ? rt.rope_mscale_long : rt.rope_mscale_short;

    const int32_t* d_layer_slots = ls.is_sliding ? d_slots_swa : d_slots_glob;
    const int32_t* d_layer_bt_single = ls.is_sliding ? single_bt_swa : single_bt_glob;
    const int32_t* d_layer_bt_batch = batch_args ? (ls.is_sliding ? batch_args->d_bt_swa : batch_args->d_bt_glob) : nullptr;
    const int bt_stride_batch = batch_args ? batch_args->bt_stride : 0;
    const int32_t* d_attn_slots = (batch_args == nullptr && d_layer_bt_single != nullptr && d_tree_mask == nullptr)
                                      ? nullptr
                                      : d_layer_slots;
    const int ring_or_cap = ls.is_sliding ? rt.swa_ring_cap : rt.kv_cap_tokens;
    const int prep_items = M * (ls.n_head + ls.n_head_kv);
    const int prep_grid = std::min(1024, (prep_items + 7) / 8);
    const bool can_fuse_comb_sg =
        !kv_fp4_ && !rt.has_o_lora && !rt.wo.is_exact && !fitq1_a16_ &&
        (is_fitq2_
             ? ((ls.head_dim == 128 || ls.head_dim == 256 || ls.head_dim == 512) &&
                ls.n_head <= 64 && ls.q_dim() <= 8192 &&
                ((rt.wo.rot_in == 128 && (ls.q_dim() & 127) == 0) ||
                 (rt.wo.rot_in == 256 && (ls.q_dim() & 255) == 0) ||
                 (rt.wo.rot_in == 512 && (ls.q_dim() & 511) == 0)))
             : ((rt.wo.rot_in == 4096 && ls.q_dim() == 4096 && ls.head_dim == 128 && ls.n_head == 32) ||
                ((ls.head_dim == 128 || ls.head_dim == 256 || ls.head_dim == 512) && ls.q_dim() <= 8192 &&
                 ((rt.wo.rot_in == 512 && (ls.q_dim() & 511) == 0) ||
                  (rt.wo.rot_in == 256 && (ls.q_dim() & 255) == 0)))));
    kern::gpu::FlashSpecDeferCombine defer_comb{};
    const size_t slot_row_off =
        (!use_paged_kv_ && batch_args == nullptr && active_prefill_slot_ > 0)
            ? (static_cast<size_t>(active_prefill_slot_) * static_cast<size_t>(rt.kv_cap_tokens))
            : 0u;
    const size_t kv_row_bytes = kv_fp4_ ? static_cast<size_t>(ls.kv_dim() >> 1)
                                        : (static_cast<size_t>(ls.kv_dim()) * (kv_int8_ ? sizeof(int8_t) : sizeof(__half)));
    const size_t sc_per_row = kv_fp4_ ? static_cast<size_t>(ls.kv_dim() >> 5)
                                      : static_cast<size_t>(ls.n_head_kv);
    void* k_cache_eff = static_cast<uint8_t*>(rt.d_k_cache) + slot_row_off * kv_row_bytes;
    void* v_cache_eff = static_cast<uint8_t*>(rt.d_v_cache) + slot_row_off * kv_row_bytes;
    __half* k_scale_eff = rt.d_k_scale ? (rt.d_k_scale + slot_row_off * sc_per_row) : nullptr;
    __half* v_scale_eff = rt.d_v_scale ? (rt.d_v_scale + slot_row_off * sc_per_row) : nullptr;

    if (kv_fp4_) {
      kern::gpu::launch_qkv_prep_and_cache_write<false>(
          compute_stream_, prep_grid, d_q_, d_k_raw_, ls.k_eq_v ? nullptr : d_v_raw_,
          rt.d_bq, rt.d_bk, rt.d_bv, rt.d_q_norm, rt.d_k_norm,
          M, ls.n_head, ls.n_head_kv, ls.head_dim, ls.rope_dim,
          ls.rope_base, spec_.rope_neox, ls.rope_proportional, spec_.rms_eps, spec_.norm_add_unit_offset,
          ls.k_eq_v, ls.has_v_norm, false, max_batch_,
          d_pos, d_seq_linear_slots_, d_kv_f16_k_tmp_, d_kv_f16_v_tmp_,
          nullptr, nullptr, nullptr, 0, 0,
          ls.rope_llama3_factor, ls.rope_llama3_low_freq, ls.rope_llama3_high_freq, ls.rope_llama3_orig_ctx,
          d_rope_tbl, rope_mscale);
      const int fp4_grid = std::min(1024, (M * (ls.n_head + ls.n_head_kv) + 7) / 8);
      kern::gpu::k_quantize_kv_fp4_fwht32_and_rot_q<<<fp4_grid, 256, 0, compute_stream_>>>(
          d_q_, d_kv_f16_k_tmp_, d_kv_f16_v_tmp_,
          M, ls.n_head, ls.n_head_kv, ls.head_dim, ls.is_sliding, ring_or_cap,
          d_pos, d_layer_slots,
          static_cast<uint8_t*>(k_cache_eff), static_cast<uint8_t*>(v_cache_eff),
          k_scale_eff, v_scale_eff);
      if (batch_args != nullptr) {
        kern::gpu::launch_flash_attention_fp4(
            compute_stream_, d_q_,
            static_cast<const uint8_t*>(rt.d_k_cache), static_cast<const uint8_t*>(rt.d_v_cache),
            rt.d_k_scale, rt.d_v_scale,
            ls.is_sliding ? batch_args->d_seqs_swa : batch_args->d_seqs_glob,
            batch_args->d_tok_seq_id, batch_args->n_seqs, batch_args->max_seq_toks,
            M, batch_args->max_prefix_len,
            ls.n_head, ls.n_head_kv, ls.head_dim,
            ls.attn_scale, ls.attn_softcap, ls.is_sliding, ls.sliding_window, ring_or_cap,
            d_pos, d_layer_slots, d_tree_mask, d_attn_out_,
            d_layer_bt_batch, bt_stride_batch, nullptr, nullptr);
      } else {
        kern::gpu::launch_flash_attention_fp4(
            compute_stream_, d_q_,
            static_cast<const uint8_t*>(k_cache_eff), static_cast<const uint8_t*>(v_cache_eff),
            k_scale_eff, v_scale_eff,
            nullptr, nullptr, 1, M,
            M, prefix_before,
            ls.n_head, ls.n_head_kv, ls.head_dim,
            ls.attn_scale, ls.attn_softcap, ls.is_sliding, ls.sliding_window, ring_or_cap,
            d_pos, d_attn_slots, d_tree_mask, d_attn_out_,
            d_layer_bt_single, d_layer_bt_single ? 1 : 0, d_prefix_len_ptr,
            ls.is_sliding ? d_vision_block_id : nullptr);
      }
    } else if (kv_int8_) {
      kern::gpu::launch_qkv_prep_and_cache_write<true>(
          compute_stream_, prep_grid, d_q_, d_k_raw_, ls.k_eq_v ? nullptr : d_v_raw_,
          rt.d_bq, rt.d_bk, rt.d_bv, rt.d_q_norm, rt.d_k_norm,
          M, ls.n_head, ls.n_head_kv, ls.head_dim, ls.rope_dim,
          ls.rope_base, spec_.rope_neox, ls.rope_proportional, spec_.rms_eps, spec_.norm_add_unit_offset,
          ls.k_eq_v, ls.has_v_norm, ls.is_sliding, ring_or_cap,
          d_pos, d_layer_slots, k_cache_eff, v_cache_eff, k_scale_eff, v_scale_eff,
          nullptr, 0, 0,
          ls.rope_llama3_factor, ls.rope_llama3_low_freq, ls.rope_llama3_high_freq, ls.rope_llama3_orig_ctx,
          d_rope_tbl, rope_mscale);
      if (batch_args != nullptr) {
        kern::gpu::launch_flash_attention_batch<true>(
            compute_stream_, d_q_, rt.d_k_cache, rt.d_v_cache,
            M, ls.is_sliding ? batch_args->d_seqs_swa : batch_args->d_seqs_glob,
            batch_args->d_tok_seq_id, batch_args->n_seqs, batch_args->max_seq_toks, batch_args->max_prefix_len,
            ls.n_head, ls.n_head_kv, ls.head_dim,
            ls.attn_scale, ls.attn_softcap, ls.is_sliding, ls.sliding_window, ring_or_cap,
            d_pos, d_layer_slots, d_tree_mask,
            d_attn_out_, rt.d_k_scale, rt.d_v_scale,
            can_fuse_comb_sg ? &defer_comb : nullptr,
            d_layer_bt_batch, bt_stride_batch);
      } else {
        kern::gpu::launch_flash_attention<true>(
            compute_stream_, d_q_, k_cache_eff, v_cache_eff,
            M, prefix_before, ls.n_head, ls.n_head_kv, ls.head_dim,
            ls.attn_scale, ls.attn_softcap, ls.is_sliding, ls.sliding_window, ring_or_cap,
            d_pos, d_attn_slots, d_tree_mask,
            d_attn_out_, k_scale_eff, v_scale_eff, d_prefix_len_ptr,
            can_fuse_comb_sg ? &defer_comb : nullptr,
            d_layer_bt_single,
            ls.is_sliding ? d_vision_block_id : nullptr);
      }
    } else {
      kern::gpu::launch_qkv_prep_and_cache_write<false>(
          compute_stream_, prep_grid, d_q_, d_k_raw_, ls.k_eq_v ? nullptr : d_v_raw_,
          rt.d_bq, rt.d_bk, rt.d_bv, rt.d_q_norm, rt.d_k_norm,
          M, ls.n_head, ls.n_head_kv, ls.head_dim, ls.rope_dim,
          ls.rope_base, spec_.rope_neox, ls.rope_proportional, spec_.rms_eps, spec_.norm_add_unit_offset,
          ls.k_eq_v, ls.has_v_norm, ls.is_sliding, ring_or_cap,
          d_pos, d_layer_slots, k_cache_eff, v_cache_eff, nullptr, nullptr,
          nullptr, 0, 0,
          ls.rope_llama3_factor, ls.rope_llama3_low_freq, ls.rope_llama3_high_freq, ls.rope_llama3_orig_ctx,
          d_rope_tbl, rope_mscale);
      if (batch_args != nullptr) {
        kern::gpu::launch_flash_attention_batch<false>(
            compute_stream_, d_q_, rt.d_k_cache, rt.d_v_cache,
            M, ls.is_sliding ? batch_args->d_seqs_swa : batch_args->d_seqs_glob,
            batch_args->d_tok_seq_id, batch_args->n_seqs, batch_args->max_seq_toks, batch_args->max_prefix_len,
            ls.n_head, ls.n_head_kv, ls.head_dim,
            ls.attn_scale, ls.attn_softcap, ls.is_sliding, ls.sliding_window, ring_or_cap,
            d_pos, d_layer_slots, d_tree_mask,
            d_attn_out_, nullptr, nullptr,
            can_fuse_comb_sg ? &defer_comb : nullptr,
            d_layer_bt_batch, bt_stride_batch);
      } else {
        kern::gpu::launch_flash_attention<false>(
            compute_stream_, d_q_, k_cache_eff, v_cache_eff,
            M, prefix_before, ls.n_head, ls.n_head_kv, ls.head_dim,
            ls.attn_scale, ls.attn_softcap, ls.is_sliding, ls.sliding_window, ring_or_cap,
            d_pos, d_attn_slots, d_tree_mask,
            d_attn_out_, nullptr, nullptr, d_prefix_len_ptr,
            can_fuse_comb_sg ? &defer_comb : nullptr,
            d_layer_bt_single,
            ls.is_sliding ? d_vision_block_id : nullptr);
      }
    }

    // 3) Optional Sigmoid Attention Gate (+ Fused Split-KV Combine!) + `o_proj` + Optional `bo` + Post-Attn RMSNorm & Residual Add
    bool fused_gate_rot = false;
    if (can_fuse_comb_sg && defer_comb.n_splits > 1) {
      fused_gate_rot = is_fitq2_
                           ? vx::dense_fitq2::launch_fitq2_flash_combine_rot_a8(
                                 defer_comb.part_o, defer_comb.part_m, defer_comb.part_l, defer_comb.n_splits,
                                 ls.n_head, ls.head_dim, ls.has_attn_gate ? d_attn_gate_ : nullptr, rt.wo.d_sign_in,
                                 M, ls.q_dim(), rt.wo.rot_in, a8_block_size_,
                                 d_act_i8_, d_act_scale_, d_act_sum_, d_act_wsum_, compute_stream_)
                           : vx::dense_fitq1::launch_m5_fitq1_flash_combine_rot_a8(
                                 defer_comb.part_o, defer_comb.part_m, defer_comb.part_l, defer_comb.n_splits,
                                 ls.n_head, ls.head_dim, ls.has_attn_gate ? d_attn_gate_ : nullptr, rt.wo.d_sign_in,
                                 M, ls.q_dim(), rt.wo.rot_in,
                                 d_act_i8_, d_act_scale_, d_act_sum_, compute_stream_);
    } else if (!rt.has_o_lora && ls.has_attn_gate && !rt.wo.is_exact && !use_a16_for_rot(rt.wo.rot_in)) {
      fused_gate_rot = is_fitq2_
                           ? vx::dense_fitq2::launch_fitq2_sigmoid_gate_rot_a8(
                                 d_attn_out_, d_attn_gate_, rt.wo.d_sign_in, M, ls.q_dim(), rt.wo.rot_in,
                                 a8_block_size_, d_act_i8_, d_act_scale_, d_act_sum_, d_act_wsum_, compute_stream_)
                           : vx::dense_fitq1::launch_m5_fitq1_sigmoid_gate_rot_a8(
                                 d_attn_out_, d_attn_gate_, rt.wo.d_sign_in, M, ls.q_dim(), rt.wo.rot_in,
                                 d_act_i8_, d_act_scale_, d_act_sum_, compute_stream_);
    }
    if (!fused_gate_rot) {
      if (defer_comb.n_splits > 1) {
        const int tot_q = M * ls.n_head;
        const unsigned cg = static_cast<unsigned>((tot_q + 7) / 8);
        if (ls.head_dim == 128) {
          kern::gpu::k_flash_spec_combine_d128<<<cg, 256, 0, compute_stream_>>>(
              defer_comb.part_o, defer_comb.part_m, defer_comb.part_l,
              tot_q, defer_comb.n_splits, d_attn_out_);
        } else if (ls.head_dim == 256) {
          kern::gpu::k_flash_spec_combine_wide<256><<<cg, 256, 0, compute_stream_>>>(
              defer_comb.part_o, defer_comb.part_m, defer_comb.part_l,
              tot_q, defer_comb.n_splits, d_attn_out_);
        } else {
          kern::gpu::k_flash_spec_combine_wide<512><<<cg, 256, 0, compute_stream_>>>(
              defer_comb.part_o, defer_comb.part_m, defer_comb.part_l,
              tot_q, defer_comb.n_splits, d_attn_out_);
        }
      }
      if (ls.has_attn_gate) {
        const int gtot = M * ls.q_dim();
        kern::gpu::k_sigmoid_gate_mul_inplace<<<(gtot + 255) / 256, 256, 0, compute_stream_>>>(
            d_attn_out_, d_attn_gate_, gtot);
      }
      if (!rt.wo.is_exact) {
        rotate_input(d_attn_out_, rt.wo.d_sign_in, M, ls.q_dim(), rt.wo.rot_in,
                     d_act_i8_, d_act_scale_, d_act_sum_, d_rot_f32_tmp_);
      }
    }

    const bool fuse_wo_res = !ls.has_post_attn_norm;
    float* wo_dst = fuse_wo_res ? d_xt : d_proj_tmp_;
    linear_prerot(rt.wo, M, d_act_i8_, d_act_scale_, d_act_sum_,
                  use_a16_for_rot(rt.wo.rot_in) ? d_rot_f32_tmp_ : nullptr,
                  wo_dst, spec_.n_embd, fuse_wo_res,
                  fuse_wo_res ? d_proj_tmp_ : nullptr, d_attn_out_, ls.q_dim(),
                  allow_attn_imma4 && (M >= 65));
    if (rt.has_o_lora) {
      apply_lora_target(rt, model::LoraTarget::AttnO, d_attn_out_, ls.q_dim(), M, wo_dst, spec_.n_embd);
    }

    if (fuse_wo_res) {
      add_bias(d_xt, spec_.n_embd, rt.d_bo, M, spec_.n_embd);
    } else {
      add_bias(d_proj_tmp_, spec_.n_embd, rt.d_bo, M, spec_.n_embd);
      const bool fused_post_ffn =
          (out_ffn_in_ready != nullptr) &&
          (is_fitq2_
               ? vx::dense_fitq2::launch_fitq2_postnorm_res_rmsnorm_rot_a8(
                     d_xt, d_proj_tmp_, nullptr,
                     rt.d_post_attn_norm, nullptr, spec_.effective_post_rms_eps(),
                     next_ffn_norm_w, spec_.rms_eps, spec_.norm_add_unit_offset,
                     next_ffn_sign_in, M, spec_.n_embd, next_ffn_rot_in, a8_block_size_,
                     d_ffn_in_i8_, d_ffn_in_scale_, d_ffn_in_sum_, d_ffn_in_wsum_, compute_stream_)
               : vx::dense_fitq1::launch_m5_fitq1_postnorm_res_rmsnorm_rot_a8(
                     d_xt, d_proj_tmp_, nullptr,
                     rt.d_post_attn_norm, nullptr, spec_.effective_post_rms_eps(),
                     next_ffn_norm_w, spec_.rms_eps, spec_.norm_add_unit_offset,
                     next_ffn_sign_in, M, spec_.n_embd, next_ffn_rot_in,
                     d_ffn_in_i8_, d_ffn_in_scale_, d_ffn_in_sum_, compute_stream_));
      if (fused_post_ffn) {
        *out_ffn_in_ready = true;
      } else {
        kern::gpu::k_sublayer_postnorm_residual<<<M, 256, 0, compute_stream_>>>(
            d_xt, spec_.n_embd, d_proj_tmp_, spec_.n_embd, nullptr, 0,
            rt.d_post_attn_norm, nullptr, spec_.n_embd,
            spec_.effective_post_rms_eps(), spec_.norm_add_unit_offset);
      }
    }
  }

  void invalidate_cuda_graphs() noexcept {
    for (auto& g : cuda_graphs_) {
      if (g.exec) {
        (void)cudaGraphExecDestroy(g.exec);
        g.exec = nullptr;
      }
    }
    cuda_graphs_.clear();
  }

  void run_full_vram_body_kernels(int M, int prefix_before,
                                  bool has_slots_swa, bool has_slots_glob, bool has_tree_mask,
                                  bool last_token_logits_only, bool need_host_logits,
                                  bool want_top20, bool skip_lm_head,
                                  const int32_t* d_prefix_len_ptr,
                                  bool keep_device_logits,
                                  const BatchRunArgs* batch_args = nullptr,
                                  bool need_argmax = true) {
    const float post_eps = spec_.effective_post_rms_eps();
    const int32_t* d_ss = has_slots_swa ? d_slots_swa_ : nullptr;
    const int32_t* d_sg = has_slots_glob ? d_slots_glob_ : nullptr;
    const uint32_t* d_tm = has_tree_mask ? d_tree_mask_ : nullptr;

    bool next_attn_in_ready = false;
    for (int l = 0; l < spec_.n_layer; ++l) {
      const auto& ls = spec_.layers[static_cast<size_t>(l)];
      const auto& rt = layers_[static_cast<size_t>(l)];
      const bool cur_attn_in_ready = next_attn_in_ready;
      next_attn_in_ready = false;

      const bool can_fuse_post_attn_ffn =
          !rt.has_ffn_in_lora && !rt.ffn_uses_dev_mats && !fitq1_a16_ && rt.gu_share_rot &&
          spec_.norm_kind == model::NormKind::RMSNorm && !rt.d_ffn_norm_bias &&
          (is_fitq2_
               ? (rt.ffn_gate_rot_in == 128 || rt.ffn_gate_rot_in == 256 || rt.ffn_gate_rot_in == 512)
               : (rt.ffn_gate_rot_in == 512 || rt.ffn_gate_rot_in == 256));
      bool ffn_in_ready = false;
      run_attention_sublayer(l, d_x_, M, prefix_before, d_positions_, d_ss, d_sg, d_tm,
                             batch_args ? nullptr : d_prefix_len_ptr,
                             cur_attn_in_ready,
                             can_fuse_post_attn_ffn ? rt.d_ffn_norm : nullptr,
                             can_fuse_post_attn_ffn ? rt.d_ffn_gate_sign_in : nullptr,
                             can_fuse_post_attn_ffn ? rt.ffn_gate_rot_in : 1,
                             can_fuse_post_attn_ffn ? &ffn_in_ready : nullptr,
                             batch_args);

      if (rt.ffn_uses_dev_mats) {
        apply_norm(d_x_, rt.d_ffn_norm, rt.d_ffn_norm_bias, M, d_x_norm_);
        run_gpu_ffn_dev_mats(ls, rt, M, d_x_norm_, d_ffn_accum_);
        kern::gpu::k_sublayer_postnorm_residual<<<M, 256, 0, compute_stream_>>>(
            d_x_, spec_.n_embd, d_ffn_accum_, spec_.n_embd, nullptr, 0,
            ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr,
            rt.d_layer_scalar, spec_.n_embd, post_eps, spec_.norm_add_unit_offset);
      } else {
        const bool ffn_in_a16 = use_a16_for_rot(rt.ffn_gate_rot_in);
        if (!ffn_in_ready) {
          const bool fused_ffn_nr =
              !rt.has_ffn_in_lora && !ffn_in_a16 && rt.gu_share_rot && spec_.norm_kind == model::NormKind::RMSNorm && !rt.d_ffn_norm_bias &&
              (is_fitq2_
                   ? vx::dense_fitq2::launch_fitq2_rmsnorm_rot_a8(
                         d_x_, rt.d_ffn_norm, spec_.rms_eps, spec_.norm_add_unit_offset,
                         rt.d_ffn_gate_sign_in, M, spec_.n_embd, rt.ffn_gate_rot_in, a8_block_size_,
                         d_ffn_in_i8_, d_ffn_in_scale_, d_ffn_in_sum_, d_ffn_in_wsum_, nullptr, compute_stream_)
                   : vx::dense_fitq1::launch_m5_fitq1_rmsnorm_rot_a8(
                         d_x_, rt.d_ffn_norm, spec_.rms_eps, spec_.norm_add_unit_offset,
                         rt.d_ffn_gate_sign_in, M, spec_.n_embd, rt.ffn_gate_rot_in,
                         d_ffn_in_i8_, d_ffn_in_scale_, d_ffn_in_sum_, nullptr, compute_stream_));
          if (!fused_ffn_nr) {
            apply_norm(d_x_, rt.d_ffn_norm, rt.d_ffn_norm_bias, M, d_x_norm_);
            rotate_input(d_x_norm_, rt.d_ffn_gate_sign_in, M, spec_.n_embd, rt.ffn_gate_rot_in,
                         d_ffn_in_i8_, d_ffn_in_scale_, d_ffn_in_sum_,
                         ffn_in_a16 ? d_ffn_in_rot_f32_ : d_rot_f32_tmp_, d_ffn_in_wsum_);
          }
        }
        if (rt.n_vram > 0) {
          const bool fuse_ffn_res = !ls.has_post_ffn_norm && (rt.d_layer_scalar == nullptr);
          run_gpu_ffn_slab(ls, rt, rt.d_vram_slab, rt.vram_lo, 0, rt.n_vram, M, d_x_norm_,
                           d_ffn_in_i8_, d_ffn_in_scale_, d_ffn_in_sum_,
                           ffn_in_a16 ? d_ffn_in_rot_f32_ : nullptr,
                           fuse_ffn_res, fuse_ffn_res ? d_x_ : d_ffn_accum_,
                           /*apply_dn_rot_out=*/true,
                           fuse_ffn_res ? d_ffn_accum_ : nullptr);
          if (fuse_ffn_res) {
            if (rt.d_b_ffn_down) add_bias(d_x_, spec_.n_embd, rt.d_b_ffn_down, M, spec_.n_embd);
          } else {
            if (rt.d_b_ffn_down) add_bias(d_ffn_accum_, spec_.n_embd, rt.d_b_ffn_down, M, spec_.n_embd);
            bool fused_post_next = false;
            if (l + 1 < spec_.n_layer && !fitq1_a16_ && spec_.norm_kind == model::NormKind::RMSNorm) {
              const auto& ls_next = spec_.layers[static_cast<size_t>(l + 1)];
              const auto& rt_next = layers_[static_cast<size_t>(l + 1)];
              const DevFitq1Mat* next_in = rt_next.shared_attn_in_mat(ls_next.k_eq_v, ls_next.has_attn_gate);
              if (next_in && !rt_next.has_qkv_lora && !rt_next.d_attn_norm_bias &&
                  (is_fitq2_
                       ? (next_in->rot_in == 128 || next_in->rot_in == 256 || next_in->rot_in == 512)
                       : (next_in->rot_in == 512 || next_in->rot_in == 256))) {
                fused_post_next =
                    is_fitq2_
                        ? vx::dense_fitq2::launch_fitq2_postnorm_res_rmsnorm_rot_a8(
                              d_x_, d_ffn_accum_, nullptr,
                              ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr,
                              rt.d_layer_scalar, post_eps,
                              rt_next.d_attn_norm, spec_.rms_eps, spec_.norm_add_unit_offset,
                              next_in->d_sign_in, M, spec_.n_embd, next_in->rot_in, a8_block_size_,
                              d_act_i8_, d_act_scale_, d_act_sum_, d_act_wsum_, compute_stream_)
                        : vx::dense_fitq1::launch_m5_fitq1_postnorm_res_rmsnorm_rot_a8(
                              d_x_, d_ffn_accum_, nullptr,
                              ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr,
                              rt.d_layer_scalar, post_eps,
                              rt_next.d_attn_norm, spec_.rms_eps, spec_.norm_add_unit_offset,
                              next_in->d_sign_in, M, spec_.n_embd, next_in->rot_in,
                              d_act_i8_, d_act_scale_, d_act_sum_, compute_stream_);
              }
            }
            if (fused_post_next) {
              next_attn_in_ready = true;
            } else {
              kern::gpu::k_sublayer_postnorm_residual<<<M, 256, 0, compute_stream_>>>(
                  d_x_, spec_.n_embd, d_ffn_accum_, spec_.n_embd, nullptr, 0,
                  ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr,
                  rt.d_layer_scalar, spec_.n_embd, post_eps, spec_.norm_add_unit_offset);
            }
          }
        }
      }

      if (d_tap_bf16_ != nullptr && !tap_layer_ids_.empty()) {
        const int num_taps = static_cast<int>(tap_layer_ids_.size());
        for (int ts = 0; ts < num_taps; ++ts) {
          if (tap_layer_ids_[static_cast<size_t>(ts)] == l) {
            const int tot_el = M * spec_.n_embd;
            k_fitq1_pack_layer_tap_bf16<<<(tot_el + 255) / 256, 256, 0, compute_stream_>>>(
                d_x_, spec_.n_embd, M, ts, num_taps, d_tap_bf16_);
          }
        }
      }
    }

    if (!skip_lm_head) {
      const int logit_rows = last_token_logits_only ? 1 : M;
      const float* d_final_in = last_token_logits_only
                                    ? (d_x_ + static_cast<size_t>(M - 1) * spec_.n_embd)
                                    : d_x_;
      run_lm_head(d_final_in, logit_rows, need_host_logits, want_top20, keep_device_logits, need_argmax);
    }
  }

  void forward_body(const int32_t* token_ids, int M, int prefix_before,
                    const int32_t* h_positions,
                    const int32_t* h_slots_swa,
                    const int32_t* h_slots_glob,
                    const uint32_t* h_tree_mask,
                    bool is_prefill_chunk,
                    bool last_token_logits_only,
                    bool need_host_logits,
                    bool want_top20,
                    bool skip_lm_head,
                    std::span<const MultimodalEmbedSpan> chunk_mm_spans,
                    bool keep_device_logits = false,
                    const BatchRunArgs* batch_args = nullptr,
                    const int32_t* single_bt_swa = nullptr,
                    const int32_t* single_bt_glob = nullptr,
                    const float* h_in_hidden_override = nullptr,
                    float* h_out_hidden_override = nullptr,
                    bool need_argmax = true) {
    AXD_F1_CK(cudaSetDevice(cfg_.device));
    if (!skip_lm_head) last_logits_scaled_ = need_host_logits;

    if (h_in_hidden_override != nullptr) {
      AXD_F1_CK(cudaMemcpyAsync(d_x_, h_in_hidden_override,
                                static_cast<size_t>(M) * spec_.n_embd * sizeof(float),
                                cudaMemcpyHostToDevice, compute_stream_));
    } else {
      stage_embeddings_to_dev(token_ids, M, d_x_);
      for (const auto& sp : chunk_mm_spans) {
        if (sp.num_tokens > 0 && sp.embeds_f32 && sp.token_offset >= 0 && sp.token_offset + sp.num_tokens <= M) {
          AXD_F1_CK(cudaMemcpyAsync(d_x_ + static_cast<size_t>(sp.token_offset) * spec_.n_embd,
                                    sp.embeds_f32,
                                    static_cast<size_t>(sp.num_tokens) * spec_.n_embd * sizeof(float),
                                    cudaMemcpyHostToDevice, compute_stream_));
        }
      }
    }

    const bool use_pin_meta = (h_positions_pin_ != nullptr && M <= h_positions_pin_cap_ &&
                               M <= std::max({kMaxSpecWindow, kMaxBatchTokens, max_batch_}));
    if (use_pin_meta) {
      std::memcpy(h_positions_pin_, h_positions, static_cast<size_t>(M) * sizeof(int32_t));
      AXD_F1_CK(cudaMemcpyAsync(d_positions_, h_positions_pin_, static_cast<size_t>(M) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, compute_stream_));
      if (h_slots_swa) {
        std::memcpy(h_slots_swa_pin_, h_slots_swa, static_cast<size_t>(M) * sizeof(int32_t));
        AXD_F1_CK(cudaMemcpyAsync(d_slots_swa_, h_slots_swa_pin_, static_cast<size_t>(M) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, compute_stream_));
      }
      if (h_slots_glob) {
        std::memcpy(h_slots_glob_pin_, h_slots_glob, static_cast<size_t>(M) * sizeof(int32_t));
        AXD_F1_CK(cudaMemcpyAsync(d_slots_glob_, h_slots_glob_pin_, static_cast<size_t>(M) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, compute_stream_));
      }
      if (h_tree_mask) {
        std::memcpy(h_tree_mask_pin_, h_tree_mask, static_cast<size_t>(M) * sizeof(uint32_t));
        AXD_F1_CK(cudaMemcpyAsync(d_tree_mask_, h_tree_mask_pin_, static_cast<size_t>(M) * sizeof(uint32_t),
                                  cudaMemcpyHostToDevice, compute_stream_));
      }
      if (h_step_meta_pin_ && d_step_meta_ && batch_args == nullptr) {
        h_step_meta_pin_->prefix_len = prefix_before;
        AXD_F1_CK(cudaMemcpyAsync(d_step_meta_, h_step_meta_pin_, sizeof(Fitq1StepMeta),
                                  cudaMemcpyHostToDevice, compute_stream_));
      }
      if (ev_embd_copied_) {
        AXD_F1_CK(cudaEventRecord(ev_embd_copied_, compute_stream_));
        embd_pin_pending_ = true;
      }
    } else {
      if (M <= h_positions_pin_cap_ && h_positions_pin_ != nullptr) {
        std::memcpy(h_positions_pin_, h_positions, static_cast<size_t>(M) * sizeof(int32_t));
        AXD_F1_CK(cudaMemcpyAsync(d_positions_, h_positions_pin_, static_cast<size_t>(M) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, compute_stream_));
        if (ev_embd_copied_) {
          AXD_F1_CK(cudaEventRecord(ev_embd_copied_, compute_stream_));
          embd_pin_pending_ = true;
        }
      } else {
        AXD_F1_CK(cudaMemcpyAsync(d_positions_, h_positions, static_cast<size_t>(M) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, compute_stream_));
      }
      if (h_slots_swa) {
        AXD_F1_CK(cudaMemcpyAsync(d_slots_swa_, h_slots_swa, static_cast<size_t>(M) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, compute_stream_));
      }
      if (h_slots_glob) {
        AXD_F1_CK(cudaMemcpyAsync(d_slots_glob_, h_slots_glob, static_cast<size_t>(M) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, compute_stream_));
      }
      if (h_tree_mask) {
        AXD_F1_CK(cudaMemcpyAsync(d_tree_mask_, h_tree_mask, static_cast<size_t>(M) * sizeof(uint32_t),
                                  cudaMemcpyHostToDevice, compute_stream_));
      }
    }

    const int32_t* eff_d_vision_block_id = nullptr;
    if (M >= 1 && spec_.family == model::Family::Gemma4 && !chunk_mm_spans.empty() &&
        d_vision_block_id_ != nullptr && M <= static_cast<int>(h_vision_block_id_.size())) {
      std::fill_n(h_vision_block_id_.data(), M, -1);
      int next_bid = 0;
      for (const auto& sp : chunk_mm_spans) {
        if (sp.num_tokens > 0 && sp.embeds_f32 != nullptr &&
            sp.token_offset >= 0 && sp.token_offset + sp.num_tokens <= M) {
          std::fill_n(h_vision_block_id_.data() + sp.token_offset, sp.num_tokens, next_bid++);
        }
      }
      if (next_bid > 0) {
        AXD_F1_CK(cudaMemcpyAsync(d_vision_block_id_, h_vision_block_id_.data(),
                                  static_cast<size_t>(M) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, compute_stream_));
        eff_d_vision_block_id = d_vision_block_id_;
      }
    }

    const bool prof_dec = dec_prof_enabled_ && !is_prefill_chunk && (stats_.decode_steps == 2);
    const bool prof_pf = pf_prof_enabled_ && is_prefill_chunk && (pf_prof_printed_ < 2);
    const bool prof_step = prof_dec || prof_pf;

    // Universal Full-VRAM CUDA Graph capture & replay (Single-Slot + Multi-Slot Batched + Dynamic Paged KV!).
    const bool single_graph_ok = (!use_paged_kv_ && batch_args == nullptr && M <= kMaxSpecWindow &&
                                  d_step_meta_ != nullptr && active_prefill_slot_ == 0);
    const bool batch_graph_ok = (batch_args != nullptr && M <= kMaxBatchTokens && batch_args->max_seq_toks <= 32);
    if (!any_offload_ && !is_prefill_chunk && !last_token_logits_only && !prof_step &&
        !cuda_graph_disabled_ && !kv_fp4_ && max_lora_rank_ == 0 &&
        stage_.l_begin == 0 && stage_.l_end == spec_.n_layer &&
        h_in_hidden_override == nullptr && h_out_hidden_override == nullptr &&
        chunk_mm_spans.empty() && (single_graph_ok || batch_graph_ok)) {
      uint64_t lr_mask = 0;
      uint64_t sp_hash = 0;
      for (int l = 0; l < spec_.n_layer; ++l) {
        const auto& ls = spec_.layers[static_cast<size_t>(l)];
        const auto& rt = layers_[static_cast<size_t>(l)];
        if (rt.d_rope_inv_freq_long != nullptr &&
            (prefix_before + M) > ls.rope_llama3_orig_ctx) {
          lr_mask ^= (0x9E3779B97F4A7C15ULL + static_cast<uint64_t>(l) * 0xBF58476D1CE4E5B9ULL);
        }
        if (batch_args != nullptr) {
          const int ns = kern::gpu::compute_flash_batch_splits(
              M, batch_args->n_seqs, batch_args->max_seq_toks, batch_args->max_prefix_len,
              ls.n_head, ls.n_head_kv, ls.head_dim, ls.is_sliding, ls.sliding_window,
              h_tree_mask != nullptr);
          sp_hash ^= (static_cast<uint64_t>(ns) + 1ULL) *
                     (0x9E3779B97F4A7C15ULL + static_cast<uint64_t>(l) * 0x94D049BB133111EBULL);
        }
      }
      const Fitq1GraphKey gkey{
          M,
          batch_args ? batch_args->n_seqs : 1,
          batch_args ? batch_args->max_seq_toks : M,
          static_cast<uint8_t>(batch_args != nullptr),
          static_cast<uint8_t>(use_paged_kv_),
          static_cast<uint8_t>(h_slots_swa != nullptr),
          static_cast<uint8_t>(h_slots_glob != nullptr),
          static_cast<uint8_t>(h_tree_mask != nullptr),
          static_cast<uint8_t>(last_token_logits_only),
          static_cast<uint8_t>(need_host_logits),
          static_cast<uint8_t>(want_top20),
          static_cast<uint8_t>(skip_lm_head),
          static_cast<uint8_t>(d_tap_bf16_ != nullptr && !tap_layer_ids_.empty()),
          static_cast<uint8_t>(keep_device_logits),
          static_cast<uint8_t>(need_argmax),
          lr_mask,
          sp_hash};

      Fitq1GraphEntry* ent = nullptr;
      for (auto& g : cuda_graphs_) {
        if (g.key == gkey) { ent = &g; break; }
      }
      if (!ent && cuda_graphs_.size() < 32u) {
        cuda_graphs_.push_back(Fitq1GraphEntry{gkey, 0, nullptr});
        ent = &cuda_graphs_.back();
      }
      if (ent) {
        if (ent->exec != nullptr) {
          AXD_F1_CK(cudaGraphLaunch(ent->exec, compute_stream_));
          stats_.last_step_cpu_ms = 0.0;
          stats_.last_step_xwait_ms = 0.0;
          return;
        }
        if (ent->seen == 0) {
          ent->seen = 1;
          run_full_vram_body_kernels(M, prefix_before,
                                     h_slots_swa != nullptr, h_slots_glob != nullptr, h_tree_mask != nullptr,
                                     last_token_logits_only, need_host_logits, want_top20, skip_lm_head,
                                     batch_args ? nullptr : &d_step_meta_->prefix_len, keep_device_logits,
                                     batch_args, need_argmax);
          stats_.last_step_cpu_ms = 0.0;
          stats_.last_step_xwait_ms = 0.0;
          return;
        }
        // seen == 1: capture graph cleanly after warmup has initialized all Split-K scratch & SMEM attributes!
#if defined(CX_ARCH_PACK_HOPPER)
        vx::arch::hopper::prealloc_hopper_fa3_splitkv_scratch(cfg_.device, compute_stream_);
#endif
        cudaGraph_t graph = nullptr;
        {
          vx::gpu::ScopedStreamCapture cap(compute_stream_);
          if (cap.active) {
            run_full_vram_body_kernels(M, prefix_before,
                                       h_slots_swa != nullptr, h_slots_glob != nullptr, h_tree_mask != nullptr,
                                       last_token_logits_only, need_host_logits, want_top20, skip_lm_head,
                                       batch_args ? nullptr : &d_step_meta_->prefix_len, keep_device_logits,
                                       batch_args, need_argmax);
            const cudaError_t cap_end = cap.end(&graph);
            if (cap_end == cudaSuccess && graph != nullptr) {
              cudaGraphExec_t exec = nullptr;
              const cudaError_t inst_err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
              (void)cudaGraphDestroy(graph);
              if (inst_err == cudaSuccess && exec != nullptr) {
                ent->exec = exec;
                ent->seen = 2;
                AXD_F1_CK(cudaGraphLaunch(ent->exec, compute_stream_));
                stats_.last_step_cpu_ms = 0.0;
                stats_.last_step_xwait_ms = 0.0;
                return;
              }
            } else if (graph != nullptr) {
              (void)cudaGraphDestroy(graph);
            }
          }
        }
        (void)cudaGetLastError();
        cuda_graph_disabled_ = true;
      }
    }

    // Depth-2 Bubble-Free PCIe DMA Pipeline
    int next_dma_l = stage_.l_begin;
    int next_pf_l = stage_.l_begin;

    auto enqueue_dma_l = [&](int l) {
      if (l < stage_.l_begin || l >= stage_.l_end || l < next_dma_l) return;
      next_dma_l = l + 1;
      const auto& rt = layers_[static_cast<size_t>(l)];
      if (rt.n_dma <= 0) return;
      const int pp = l & 1;
      if (l == 0 && layer0_dma_prefetched_) {
        layer0_dma_prefetched_ = false;
        dma_pp_in_use_[pp] = true;
        return;
      }
      if (dma_pp_in_use_[pp]) {
        AXD_F1_CK(cudaStreamWaitEvent(dma_stream_, ev_dma_consumed_[pp], 0));
      }
      AXD_F1_CK(cudaMemcpyAsync(d_dma_pingpong_[pp], rt.h_dma_slab, rt.dma_lo.total_bytes,
                                cudaMemcpyHostToDevice, dma_stream_));
      AXD_F1_CK(cudaEventRecord(ev_dma_ready_[pp], dma_stream_));
      dma_pp_in_use_[pp] = true;
    };

    auto stream_cpu_on_gpu = [&](int l) -> bool {
      const auto& ls_l = spec_.layers[static_cast<size_t>(l)];
      const auto& rt_l = layers_[static_cast<size_t>(l)];
      if (rt_l.n_cpu <= 0 || !rt_l.h_cpu_slab) return false;
      const bool has_cpu_pool = is_fitq2_ ? (cpu_pool_v2_ != nullptr) : (cpu_pool_ != nullptr);
      return is_prefill_chunk || !has_cpu_pool || layer_ffn_requires_gpu_a16(ls_l, rt_l);
    };

    auto enqueue_pf_l = [&](int l) {
      if (l < stage_.l_begin || l >= stage_.l_end || l < next_pf_l) return;
      next_pf_l = l + 1;
      if (!stream_cpu_on_gpu(l)) return;
      const auto& rt = layers_[static_cast<size_t>(l)];
      const int pp = l & 1;
      if (pf_cpu_pp_in_use_[pp]) {
        if (rt.h_cpu_registered) {
          AXD_F1_CK(cudaStreamWaitEvent(dma_stream_, ev_pf_cpu_consumed_[pp], 0));
        } else {
          host_spin_wait_event(ev_pf_cpu_consumed_[pp]);
        }
      }
      if (rt.h_cpu_registered) {
        AXD_F1_CK(cudaMemcpyAsync(d_pf_cpu_pingpong_[pp], rt.h_cpu_slab, rt.cpu_lo.total_bytes,
                                  cudaMemcpyHostToDevice, dma_stream_));
      } else {
        std::memcpy(h_pf_cpu_stage_[pp], rt.h_cpu_slab, rt.cpu_lo.total_bytes);
        AXD_F1_CK(cudaMemcpyAsync(d_pf_cpu_pingpong_[pp], h_pf_cpu_stage_[pp], rt.cpu_lo.total_bytes,
                                  cudaMemcpyHostToDevice, dma_stream_));
      }
      AXD_F1_CK(cudaEventRecord(ev_pf_cpu_ready_[pp], dma_stream_));
      pf_cpu_pp_in_use_[pp] = true;
    };

    enqueue_dma_l(stage_.l_begin);
    enqueue_dma_l(stage_.l_begin + 1);
    enqueue_pf_l(stage_.l_begin);
    if (stage_.l_begin + 1 < stage_.l_end &&
        stream_cpu_on_gpu(stage_.l_begin + 1) &&
        layers_[static_cast<size_t>(stage_.l_begin + 1)].h_cpu_registered) {
      enqueue_pf_l(stage_.l_begin + 1);
    }
    if (any_offload_) (void)cudaStreamQuery(dma_stream_);

    const float post_eps = spec_.effective_post_rms_eps();
    double step_cpu_ms = 0.0;
    double step_xw_ms = 0.0;
    double dp_attn = 0.0, dp_rot = 0.0, dp_vram = 0.0, dp_dma = 0.0, dp_post = 0.0, dp_head = 0.0;
    auto dp_tic = [&]() {
      if (prof_step) AXD_F1_CK(cudaEventRecord(pf_ev0_, compute_stream_));
    };
    auto dp_toc = [&](double& acc) {
      if (prof_step) {
        AXD_F1_CK(cudaEventRecord(pf_ev1_, compute_stream_));
        AXD_F1_CK(cudaEventSynchronize(pf_ev1_));
        float ms = 0.0f;
        AXD_F1_CK(cudaEventElapsedTime(&ms, pf_ev0_, pf_ev1_));
        acc += static_cast<double>(ms);
      }
    };

    bool next_attn_in_ready = false;
    for (int l = stage_.l_begin; l < stage_.l_end; ++l) {
      const auto& ls = spec_.layers[static_cast<size_t>(l)];
      const auto& rt = layers_[static_cast<size_t>(l)];
      const int pp = l & 1;
      const bool cur_attn_in_ready = next_attn_in_ready;
      next_attn_in_ready = false;

      enqueue_dma_l(l + 1);
      enqueue_pf_l(l + 1);

      const bool can_fuse_post_attn_ffn =
          !rt.has_ffn_in_lora && !rt.ffn_uses_dev_mats && !fitq1_a16_ && rt.gu_share_rot &&
          spec_.norm_kind == model::NormKind::RMSNorm && !rt.d_ffn_norm_bias &&
          (is_fitq2_
               ? (rt.ffn_gate_rot_in == 128 || rt.ffn_gate_rot_in == 256 || rt.ffn_gate_rot_in == 512)
               : (rt.ffn_gate_rot_in == 512 || rt.ffn_gate_rot_in == 256));
      bool ffn_in_ready = false;

      // ---- 1. Attention Sub-Layer ----
      dp_tic();
      run_attention_sublayer(l, d_x_, M, prefix_before, d_positions_,
                             h_slots_swa ? d_slots_swa_ : nullptr,
                             h_slots_glob ? d_slots_glob_ : nullptr,
                             h_tree_mask ? d_tree_mask_ : nullptr,
                             nullptr, cur_attn_in_ready,
                             can_fuse_post_attn_ffn ? rt.d_ffn_norm : nullptr,
                             can_fuse_post_attn_ffn ? rt.d_ffn_gate_sign_in : nullptr,
                             can_fuse_post_attn_ffn ? rt.ffn_gate_rot_in : 1,
                             can_fuse_post_attn_ffn ? &ffn_in_ready : nullptr,
                             batch_args, single_bt_swa, single_bt_glob,
                             eff_d_vision_block_id,
                             is_prefill_chunk && imma4_attn_prefill_enabled());
      dp_toc(dp_attn);

      // ---- 2. FFN Sub-Layer ----
      dp_tic();

      if (rt.ffn_uses_dev_mats) {
        apply_norm(d_x_, rt.d_ffn_norm, rt.d_ffn_norm_bias, M, d_x_norm_);
        run_gpu_ffn_dev_mats(ls, rt, M, d_x_norm_, d_ffn_accum_, /*allow_imma4=*/is_prefill_chunk);
        kern::gpu::k_sublayer_postnorm_residual<<<M, 256, 0, compute_stream_>>>(
            d_x_, spec_.n_embd, d_ffn_accum_, spec_.n_embd, nullptr, 0,
            ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr,
            rt.d_layer_scalar, spec_.n_embd, post_eps, spec_.norm_add_unit_offset);
        const int cur_min_tap_pos =
            (batch_args != nullptr) ? 0 : slot_prefill_tap_min_pos(active_prefill_slot_);
        if (d_tap_bf16_ != nullptr && !tap_layer_ids_.empty() &&
            (!is_prefill_chunk || cur_min_tap_pos <= 0 || (prefix_before + M > cur_min_tap_pos))) {
          const int num_taps = static_cast<int>(tap_layer_ids_.size());
          for (int ts = 0; ts < num_taps; ++ts) {
            if (tap_layer_ids_[static_cast<size_t>(ts)] == l) {
              const int tot_el = M * spec_.n_embd;
              k_fitq1_pack_layer_tap_bf16<<<(tot_el + 255) / 256, 256, 0, compute_stream_>>>(
                  d_x_, spec_.n_embd, M, ts, num_taps, d_tap_bf16_);
            }
          }
        }
        continue;
      }

      const bool ffn_in_a16 = use_a16_for_rot(rt.ffn_gate_rot_in);
      const bool use_gpu_cpu_slab = stream_cpu_on_gpu(l);
      const bool has_cpu_pool = is_fitq2_ ? (cpu_pool_v2_ != nullptr) : (cpu_pool_ != nullptr);
      const bool run_cpu_avx2 = (!use_gpu_cpu_slab && rt.n_cpu > 0 && has_cpu_pool);
      if (!ffn_in_ready) {
        const bool fused_ffn_nr =
            !is_fitq2_ && !ffn_in_a16 && rt.gu_share_rot && spec_.norm_kind == model::NormKind::RMSNorm && !rt.d_ffn_norm_bias &&
            vx::dense_fitq1::launch_m5_fitq1_rmsnorm_rot_a8(
                d_x_, rt.d_ffn_norm, spec_.rms_eps, spec_.norm_add_unit_offset,
                rt.d_ffn_gate_sign_in, M, spec_.n_embd, rt.ffn_gate_rot_in,
                d_ffn_in_i8_, d_ffn_in_scale_, d_ffn_in_sum_, nullptr, compute_stream_);
        if (!fused_ffn_nr) {
          apply_norm(d_x_, rt.d_ffn_norm, rt.d_ffn_norm_bias, M, d_x_norm_);
          rotate_input(d_x_norm_, rt.d_ffn_gate_sign_in, M, spec_.n_embd, rt.ffn_gate_rot_in,
                       d_ffn_in_i8_, d_ffn_in_scale_, d_ffn_in_sum_,
                       ffn_in_a16 ? d_ffn_in_rot_f32_ : d_rot_f32_tmp_, d_ffn_in_wsum_);
        }
      }

      uint32_t expected_tag = 0;
      if (run_cpu_avx2) {
        if (++x_ready_tag_ == 0u) x_ready_tag_ = 1u;
        expected_tag = x_ready_tag_;
        if (is_fitq2_) {
          const int nb_in = vx::dense_fitq2::count_fitq2_a8_blocks(spec_.n_embd, a8_block_size_);
          k_copy_a8_v2_to_mapped_and_ring<<<1, 256, 0, compute_stream_>>>(
              d_ffn_in_i8_, d_ffn_in_scale_, d_ffn_in_sum_, d_ffn_in_wsum_,
              M, spec_.n_embd, nb_in,
              d_cpu_i8_mapped_, d_cpu_scale_mapped_, d_cpu_sum_mapped_, d_cpu_wsum_mapped_,
              d_x_ready_flag_, expected_tag);
        } else {
          k_copy_a8_to_mapped_and_ring<<<1, 256, 0, compute_stream_>>>(
              d_ffn_in_i8_, d_ffn_in_scale_, d_ffn_in_sum_, M, spec_.n_embd,
              d_cpu_i8_mapped_, d_cpu_scale_mapped_, d_cpu_sum_mapped_,
              d_x_ready_flag_, expected_tag);
        }
        (void)cudaStreamQuery(compute_stream_);
      }
      dp_toc(dp_rot);

      // GPU Static VRAM FFN slice [0 .. n_vram) -> fuses inv_rot128+residual directly when single-slab Full-VRAM!
      dp_tic();
      const bool single_vram_slab = (rt.n_vram > 0) && (rt.n_dma == 0) && (rt.n_cpu == 0);
      const bool fuse_ffn_res = single_vram_slab && !ls.has_post_ffn_norm && (rt.d_layer_scalar == nullptr);
      bool gpu_acc_init = false;
      if (rt.n_vram > 0) {
        run_gpu_ffn_slab(ls, rt, rt.d_vram_slab, rt.vram_lo, 0, rt.n_vram, M, d_x_norm_,
                         d_ffn_in_i8_, d_ffn_in_scale_, d_ffn_in_sum_,
                         ffn_in_a16 ? d_ffn_in_rot_f32_ : nullptr,
                         fuse_ffn_res, fuse_ffn_res ? d_x_ : d_ffn_accum_,
                         /*apply_dn_rot_out=*/single_vram_slab,
                         fuse_ffn_res ? d_ffn_accum_ : nullptr,
                         /*allow_imma4=*/is_prefill_chunk);
        gpu_acc_init = true;
      }
      dp_toc(dp_vram);

      // Queue ALL GPU FFN work (DMA slab + next-layer l+2 DMA prefetch + inv_rot_out + bias) and flush WDDM
      // BEFORE spinning on `h_x_ready_flag_` so GPU compute and PCIe DMA NEVER stall behind CPU wait/launch!
      dp_tic();
      if (rt.n_dma > 0) {
        AXD_F1_CK(cudaStreamWaitEvent(compute_stream_, ev_dma_ready_[pp], 0));
        run_gpu_ffn_slab(ls, rt, d_dma_pingpong_[pp], rt.dma_lo, rt.n_vram, rt.n_dma, M, d_x_norm_,
                         d_ffn_in_i8_, d_ffn_in_scale_, d_ffn_in_sum_,
                         ffn_in_a16 ? d_ffn_in_rot_f32_ : nullptr,
                         gpu_acc_init, d_ffn_accum_, false, nullptr, /*allow_imma4=*/is_prefill_chunk);
        gpu_acc_init = true;
        AXD_F1_CK(cudaEventRecord(ev_dma_consumed_[pp], compute_stream_));
        enqueue_dma_l(l + 2);
      }
      dp_toc(dp_dma);

      // CPU-slab streaming over PCIe DMA -> GPU (used for prefill, no CPU pool, or any A16/rot_in<=1 FFN layer)
      if (use_gpu_cpu_slab) {
        AXD_F1_CK(cudaStreamWaitEvent(compute_stream_, ev_pf_cpu_ready_[pp], 0));
        run_gpu_ffn_slab(ls, rt, d_pf_cpu_pingpong_[pp], rt.cpu_lo, rt.n_vram + rt.n_dma, rt.n_cpu, M, d_x_norm_,
                         d_ffn_in_i8_, d_ffn_in_scale_, d_ffn_in_sum_,
                         ffn_in_a16 ? d_ffn_in_rot_f32_ : nullptr,
                         gpu_acc_init, d_ffn_accum_, false, nullptr, /*allow_imma4=*/is_prefill_chunk);
        gpu_acc_init = true;
        AXD_F1_CK(cudaEventRecord(ev_pf_cpu_consumed_[pp], compute_stream_));
        if (l + 2 < stage_.l_end && stream_cpu_on_gpu(l + 2) &&
            layers_[static_cast<size_t>(l + 2)].h_cpu_registered) {
          enqueue_pf_l(l + 2);
        }
      }

      // Single inverse output rotation R_out^-1 on the combined GPU `y_tilde` (`vram + dma [+ pf_cpu]`)!
      dp_tic();
      if (gpu_acc_init && !single_vram_slab && rt.dn_rot_out > 1) {
        if (is_fitq2_) {
          vx::dense_fitq2::launch_fitq2_inv_rot_out(
              d_ffn_accum_, rt.d_dn_out_signs, M, spec_.n_embd, spec_.n_embd, spec_.n_embd,
              rt.dn_rot_out, /*add_to_y=*/false, d_ffn_accum_, compute_stream_);
        } else {
          vx::dense_fitq1::launch_m5_fitq1_inv_rot_out(
              d_ffn_accum_, rt.d_dn_out_signs, M, spec_.n_embd, spec_.n_embd, spec_.n_embd,
              rt.dn_rot_out, /*add_to_y=*/false, d_ffn_accum_, compute_stream_);
        }
      }
      if (gpu_acc_init && rt.d_b_ffn_down) {
        add_bias(fuse_ffn_res ? d_x_ : d_ffn_accum_, spec_.n_embd, rt.d_b_ffn_down, M, spec_.n_embd);
      }

      if (any_offload_ && plan_.hw.is_wddm) {
        (void)cudaStreamQuery(dma_stream_);
        (void)cudaStreamQuery(compute_stream_);
      }

      // Launch Dual-NUMA AVX2 CPU FFN slice IN PARALLEL with GPU VRAM + DMA FFN + Stream-1 PCIe DMA!
      if (run_cpu_avx2) {
        const auto tw0 = std::chrono::steady_clock::now();
        host_spin_wait_flag(h_x_ready_flag_, expected_tag, compute_stream_);
        const auto tw1 = std::chrono::steady_clock::now();
        step_xw_ms += std::chrono::duration<double, std::milli>(tw1 - tw0).count();

        if (is_fitq2_) {
          vx::dense_fitq2_cpu::DenseFfnJob2 job2;
          job2.gate_streams = ls.has_ffn_gate
                                  ? reinterpret_cast<const uint32_t*>(rt.h_cpu_slab + rt.cpu_lo.off_gate_streams)
                                  : nullptr;
          job2.gate_s_row = ls.has_ffn_gate
                                ? reinterpret_cast<const float*>(rt.h_cpu_slab + rt.cpu_lo.off_gate_srow)
                                : nullptr;
          job2.gate_out_signs = rt.gate_has_osigns
                                    ? reinterpret_cast<const uint32_t*>(rt.h_cpu_slab + rt.cpu_lo.off_gate_osigns)
                                    : nullptr;
          job2.gate_unit = rt.gate_unit;
          job2.gate_code = rt.gate_code;
          job2.gate_rot_out = static_cast<uint16_t>(rt.gate_rot_out);

          job2.up_streams = reinterpret_cast<const uint32_t*>(rt.h_cpu_slab + rt.cpu_lo.off_up_streams);
          job2.up_s_row = reinterpret_cast<const float*>(rt.h_cpu_slab + rt.cpu_lo.off_up_srow);
          job2.up_out_signs = rt.up_has_osigns
                                  ? reinterpret_cast<const uint32_t*>(rt.h_cpu_slab + rt.cpu_lo.off_up_osigns)
                                  : nullptr;
          job2.up_unit = rt.up_unit;
          job2.up_code = rt.up_code;
          job2.up_rot_out = static_cast<uint16_t>(rt.up_rot_out);

          job2.dn_streams = reinterpret_cast<const uint32_t*>(rt.h_cpu_slab + rt.cpu_lo.off_dn_streams);
          job2.dn_s_row = rt.h_dn_s_row_f32.data();
          job2.dn_out_signs = rt.h_dn_out_signs.empty() ? nullptr : rt.h_dn_out_signs.data();
          job2.dn_sign_in = rt.dn_has_signin
                                ? reinterpret_cast<const uint32_t*>(rt.h_cpu_slab + rt.cpu_lo.off_dn_signin)
                                : nullptr;
          job2.dn_unit = rt.dn_unit;
          job2.dn_code = rt.dn_code;
          job2.dn_rot_in = static_cast<uint16_t>(rt.dn_rot_in);
          job2.dn_rot_out = static_cast<uint16_t>(rt.dn_rot_out);

          job2.x_i8 = h_cpu_i8_pin_;
          job2.x_scale = h_cpu_scale_pin_;
          job2.x_sum = h_cpu_sum_pin_;
          job2.x_wsum = h_cpu_wsum_pin_;
          job2.R = M;
          job2.n_embd = spec_.n_embd;
          job2.n_cpu = rt.n_cpu;
          job2.a8_block_size = a8_block_size_;
          job2.is_geglu = (spec_.act == model::ActKind::GeGLU);
          job2.has_gate = ls.has_ffn_gate;
          job2.apply_dn_rot_out = true;
          if (!rt.cpu_fq2_stripes.empty()) {
            job2.numa_stripes = rt.cpu_fq2_stripes.data();
            job2.num_numa_stripes = static_cast<int>(rt.cpu_fq2_stripes.size());
          }
          job2.y_out = h_y_cpu_pin_;
          cpu_pool_v2_->submit(job2);
          step_cpu_ms += cpu_pool_v2_->wait();
        } else {
          vx::dense_fitq1_cpu::DenseFfnJob job;
          job.gate_streams = reinterpret_cast<const uint32_t*>(rt.h_cpu_slab + rt.cpu_lo.off_gate_streams);
          job.gate_s_row = reinterpret_cast<const uint16_t*>(rt.h_cpu_slab + rt.cpu_lo.off_gate_srow);
          job.gate_out_signs = rt.gate_has_osigns
                                   ? reinterpret_cast<const uint32_t*>(rt.h_cpu_slab + rt.cpu_lo.off_gate_osigns)
                                   : nullptr;
          job.gate_unit = rt.gate_unit;
          job.gate_c256 = rt.gate_c256;
          job.gate_code = rt.gate_code;
          job.gate_rot_out = static_cast<uint16_t>(rt.gate_rot_out);

          job.up_streams = reinterpret_cast<const uint32_t*>(rt.h_cpu_slab + rt.cpu_lo.off_up_streams);
          job.up_s_row = reinterpret_cast<const uint16_t*>(rt.h_cpu_slab + rt.cpu_lo.off_up_srow);
          job.up_out_signs = rt.up_has_osigns
                                 ? reinterpret_cast<const uint32_t*>(rt.h_cpu_slab + rt.cpu_lo.off_up_osigns)
                                 : nullptr;
          job.up_unit = rt.up_unit;
          job.up_c256 = rt.up_c256;
          job.up_code = rt.up_code;
          job.up_rot_out = static_cast<uint16_t>(rt.up_rot_out);

          job.dn_streams = reinterpret_cast<const uint32_t*>(rt.h_cpu_slab + rt.cpu_lo.off_dn_streams);
          job.dn_s_row = rt.h_dn_s_row.data();
          job.dn_out_signs = rt.h_dn_out_signs.empty() ? nullptr : rt.h_dn_out_signs.data();
          job.dn_sign_in = rt.dn_has_signin
                               ? reinterpret_cast<const uint32_t*>(rt.h_cpu_slab + rt.cpu_lo.off_dn_signin)
                               : nullptr;
          job.dn_unit = rt.dn_unit;
          job.dn_c256 = rt.dn_c256;
          job.dn_code = rt.dn_code;
          job.dn_rot_in = static_cast<uint16_t>(rt.dn_rot_in);
          job.dn_rot_out = static_cast<uint16_t>(rt.dn_rot_out);

          job.x_i8 = h_cpu_i8_pin_;
          job.x_scale = h_cpu_scale_pin_;
          job.x_sum = h_cpu_sum_pin_;
          if (!rt.cpu_u8_stripes.empty()) {
            job.u8_stripes = rt.cpu_u8_stripes.data();
            job.num_u8_stripes = static_cast<int>(rt.cpu_u8_stripes.size());
          } else if (rt.h_cpu_u8_slab) {
            job.gate_u8 = rt.h_cpu_u8_slab + rt.off_u8_gate;
            job.up_u8 = rt.h_cpu_u8_slab + rt.off_u8_up;
            job.dn_u8 = rt.h_cpu_u8_slab + rt.off_u8_dn;
          }
          job.R = M;
          job.n_embd = spec_.n_embd;
          job.n_cpu = rt.n_cpu;
          job.is_geglu = (spec_.act == model::ActKind::GeGLU);
          job.y_out = h_y_cpu_pin_;
          job.ld_y = spec_.n_embd;
          cpu_pool_->submit(job);
          step_cpu_ms += cpu_pool_->wait();
        }
        if (!gpu_acc_init && rt.d_b_ffn_down) {
          add_bias(d_y_cpu_mapped_, spec_.n_embd, rt.d_b_ffn_down, M, spec_.n_embd);
        }
      }

      // Join GPU FFN (`d_ffn_accum_`) + Zero-Copy Mapped CPU FFN (`d_y_cpu_mapped_`) + Post-FFN RMSNorm + Residual (+ Next Pre-Attn Norm/Rot)!
      if (!fuse_ffn_res) {
        const float* p_a = gpu_acc_init ? d_ffn_accum_ : (run_cpu_avx2 ? d_y_cpu_mapped_ : nullptr);
        const float* p_b = (gpu_acc_init && run_cpu_avx2) ? d_y_cpu_mapped_ : nullptr;
        if (p_a) {
          bool fused_post_next = false;
          if (!is_fitq2_ && l + 1 < stage_.l_end && !fitq1_a16_ && spec_.norm_kind == model::NormKind::RMSNorm) {
            const auto& ls_next = spec_.layers[static_cast<size_t>(l + 1)];
            const auto& rt_next = layers_[static_cast<size_t>(l + 1)];
            const DevFitq1Mat* next_in = rt_next.shared_attn_in_mat(ls_next.k_eq_v, ls_next.has_attn_gate);
            if (next_in && !rt_next.has_qkv_lora && !rt_next.d_attn_norm_bias &&
                (next_in->rot_in == 512 || next_in->rot_in == 256)) {
              fused_post_next = vx::dense_fitq1::launch_m5_fitq1_postnorm_res_rmsnorm_rot_a8(
                  d_x_, p_a, p_b,
                  ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr,
                  rt.d_layer_scalar, post_eps,
                  rt_next.d_attn_norm, spec_.rms_eps, spec_.norm_add_unit_offset,
                  next_in->d_sign_in, M, spec_.n_embd, next_in->rot_in,
                  d_act_i8_, d_act_scale_, d_act_sum_, compute_stream_);
            }
          }
          if (fused_post_next) {
            next_attn_in_ready = true;
          } else {
            kern::gpu::k_sublayer_postnorm_residual<<<M, 256, 0, compute_stream_>>>(
                d_x_, spec_.n_embd, p_a, spec_.n_embd, p_b, p_b ? spec_.n_embd : 0,
                ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr,
                rt.d_layer_scalar, spec_.n_embd, post_eps, spec_.norm_add_unit_offset);
          }
        }
      }
      dp_toc(dp_post);

      // Capture DFlash Target Taps if enabled
      const int cur_min_tap_pos_off =
          (batch_args != nullptr) ? 0 : slot_prefill_tap_min_pos(active_prefill_slot_);
      if (d_tap_bf16_ != nullptr && !tap_layer_ids_.empty() &&
          (!is_prefill_chunk || cur_min_tap_pos_off <= 0 || (prefix_before + M > cur_min_tap_pos_off))) {
        const int num_taps = static_cast<int>(tap_layer_ids_.size());
        for (int ts = 0; ts < num_taps; ++ts) {
          if (tap_layer_ids_[static_cast<size_t>(ts)] == l) {
            const int tot_el = M * spec_.n_embd;
            k_fitq1_pack_layer_tap_bf16<<<(tot_el + 255) / 256, 256, 0, compute_stream_>>>(
                d_x_, spec_.n_embd, M, ts, num_taps, d_tap_bf16_);
          }
        }
      }
    }

    if (!is_prefill_chunk) {
      stats_.last_step_cpu_ms = step_cpu_ms;
      stats_.last_step_xwait_ms = step_xw_ms;
    }

    if (h_out_hidden_override != nullptr) {
      AXD_F1_CK(cudaMemcpyAsync(h_out_hidden_override, d_x_,
                                static_cast<size_t>(M) * spec_.n_embd * sizeof(float),
                                cudaMemcpyDeviceToHost, compute_stream_));
    }
    if (!skip_lm_head && stage_.is_last) {
      dp_tic();
      const int logit_rows = last_token_logits_only ? 1 : M;
      const float* d_final_in = last_token_logits_only
                                    ? (d_x_ + static_cast<size_t>(M - 1) * spec_.n_embd)
                                    : d_x_;
      run_lm_head(d_final_in, logit_rows, need_host_logits, want_top20, keep_device_logits, need_argmax);
      dp_toc(dp_head);
    }
    if (prof_dec) {
      std::printf("[FITQ1-DECODE-PROF] M=%d | attn=%.1f ms | rot=%.1f ms | vram_ffn=%.1f ms | dma_wait+ffn=%.1f ms | post=%.1f ms | head=%.1f ms | cpu=%.1f ms | xw=%.1f ms\n",
                  M, dp_attn, dp_rot, dp_vram, dp_dma, dp_post, dp_head, step_cpu_ms, step_xw_ms);
    } else if (prof_pf) {
      ++pf_prof_printed_;
      std::printf("[FITQ1-PREFILL-PROF] M=%d | attn=%.1f ms | rot=%.1f ms | vram_ffn=%.1f ms | dma_wait+ffn=%.1f ms | post=%.1f ms | head=%.1f ms\n",
                  M, dp_attn, dp_rot, dp_vram, dp_dma, dp_post, dp_head);
    }
  }

  // Layer-First Super-Chunk Offload Prefill for FITQ 1.0 (streams each layer's offload ONCE per 1024..4096 tokens!).
  bool try_prefill_layer_first_superchunk(std::span<const int32_t> prompt_tokens,
                                          float* last_logits_out,
                                          std::span<const MultimodalEmbedSpan> mm_spans,
                                          int micro_tile,
                                          int32_t& out_next_tok,
                                          bool keep_device_logits) {
    const size_t total = prompt_tokens.size();
    if (total <= static_cast<size_t>(micro_tile)) return false;

    const size_t bytes_per_tok = 2ull * static_cast<size_t>(spec_.n_embd) * sizeof(float) + sizeof(int32_t);
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    const uint64_t nvml_free = plan::query_physical_free_vram_bytes(cfg_.device, dev_pci_bus_id_);
    if (nvml_free > 0) free_b = static_cast<size_t>(nvml_free);
    const size_t base_guard = plan_.hw.is_wddm ? (320ull << 20) : (160ull << 20);
    const size_t safety_reserve = std::max<size_t>(base_guard, cfg_.reserved_vram_after_engine + (192ull << 20));
    if (free_b <= safety_reserve) return false;
    const size_t avail_b = free_b - safety_reserve;

    const size_t aligned_total = ((total + static_cast<size_t>(micro_tile) - 1) / static_cast<size_t>(micro_tile)) *
                                 static_cast<size_t>(micro_tile);
    const size_t max_sc = std::min<size_t>(4096ull, aligned_total);
    size_t sc_cap = 0;
    for (size_t cand = max_sc; cand >= static_cast<size_t>(2 * micro_tile); cand -= static_cast<size_t>(micro_tile)) {
      if (cand * bytes_per_tok <= avail_b) {
        sc_cap = cand;
        break;
      }
    }
    if (sc_cap < static_cast<size_t>(2 * micro_tile)) return false;

    struct ScVramGuard {
      float* d_sc_x = nullptr;
      float* d_sc_ffn = nullptr;
      int32_t* d_sc_pos = nullptr;
      ~ScVramGuard() {
        if (d_sc_x) (void)cudaFree(d_sc_x);
        if (d_sc_ffn) (void)cudaFree(d_sc_ffn);
        if (d_sc_pos) (void)cudaFree(d_sc_pos);
      }
    } sc;

    if (cudaMalloc(&sc.d_sc_x, sc_cap * static_cast<size_t>(spec_.n_embd) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&sc.d_sc_ffn, sc_cap * static_cast<size_t>(spec_.n_embd) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&sc.d_sc_pos, sc_cap * sizeof(int32_t)) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }

    const bool want_taps = ((on_slot_prefill_tap_chunk_ || on_prefill_tap_chunk_) &&
                            d_tap_bf16_ != nullptr && !tap_layer_ids_.empty());
    const int num_taps = want_taps ? static_cast<int>(tap_layer_ids_.size()) : 0;
    std::vector<std::vector<uint16_t>> h_sc_taps_slot;
    std::vector<uint16_t> h_tap_interleave;
    if (want_taps) {
      h_sc_taps_slot.resize(static_cast<size_t>(num_taps));
      for (int ts = 0; ts < num_taps; ++ts) {
        h_sc_taps_slot[static_cast<size_t>(ts)].resize(sc_cap * static_cast<size_t>(spec_.n_embd));
      }
      h_tap_interleave.resize(static_cast<size_t>(kPrefillChunkSize) * static_cast<size_t>(num_taps) *
                              static_cast<size_t>(spec_.n_embd));
    }

    if (pf_prof_enabled_) {
      std::printf("[FITQ1-PREFILL-SC] total=%zu sc_cap=%zu micro=%d vram=%.1f MiB\n",
                  total, sc_cap, micro_tile, (sc_cap * bytes_per_tok) / 1048576.0);
    }

    std::vector<int32_t> h_sc_pos(sc_cap);
    const float post_eps = spec_.effective_post_rms_eps();

    for (size_t sc_off = 0; sc_off < total; sc_off += sc_cap) {
      const int S_len = static_cast<int>(std::min<size_t>(sc_cap, total - sc_off));
      const bool is_last_sc = (sc_off + static_cast<size_t>(S_len) == total);
      const int sc_base_pos = slot_seq_len_[static_cast<size_t>(active_prefill_slot_)];
      const int n_tiles = (S_len + micro_tile - 1) / micro_tile;

      for (int i = 0; i < S_len; ++i) h_sc_pos[static_cast<size_t>(i)] = sc_base_pos + i;
      AXD_F1_CK(cudaMemcpyAsync(sc.d_sc_pos, h_sc_pos.data(),
                                static_cast<size_t>(S_len) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, compute_stream_));

      // 1. Stage Embeddings + Multimodal scatter into `sc.d_sc_x`
      for (int t = 0; t < n_tiles; ++t) {
        const int t_off = t * micro_tile;
        const int m_t = std::min(micro_tile, S_len - t_off);
        float* d_xt = sc.d_sc_x + static_cast<size_t>(t_off) * spec_.n_embd;
        stage_embeddings_to_dev(prompt_tokens.data() + sc_off + static_cast<size_t>(t_off), m_t, d_xt);
      }
      const int sc_lo = static_cast<int>(sc_off);
      const int sc_hi = sc_lo + S_len;
      for (const auto& sp : mm_spans) {
        if (sp.num_tokens <= 0 || !sp.embeds_f32) continue;
        const int s_lo = std::max(sc_lo, sp.token_offset);
        const int s_hi = std::min(sc_hi, sp.token_offset + sp.num_tokens);
        if (s_lo < s_hi) {
          const size_t rskip = static_cast<size_t>(s_lo - sp.token_offset);
          AXD_F1_CK(cudaMemcpyAsync(
              sc.d_sc_x + static_cast<size_t>(s_lo - sc_lo) * spec_.n_embd,
              sp.embeds_f32 + rskip * static_cast<size_t>(spec_.n_embd),
              static_cast<size_t>(s_hi - s_lo) * spec_.n_embd * sizeof(float),
              cudaMemcpyHostToDevice, compute_stream_));
        }
      }

      // Depth-2 PCIe DMA pipeline for this SuperChunk
      int next_dma_l = 0;
      int next_pf_l = 0;
      auto enqueue_dma_l = [&](int l) {
        if (l < 0 || l >= spec_.n_layer || l < next_dma_l) return;
        next_dma_l = l + 1;
        const auto& rt = layers_[static_cast<size_t>(l)];
        if (rt.n_dma <= 0) return;
        const int pp = l & 1;
        if (l == 0 && layer0_dma_prefetched_) {
          layer0_dma_prefetched_ = false;
          dma_pp_in_use_[pp] = true;
          return;
        }
        if (dma_pp_in_use_[pp]) AXD_F1_CK(cudaStreamWaitEvent(dma_stream_, ev_dma_consumed_[pp], 0));
        AXD_F1_CK(cudaMemcpyAsync(d_dma_pingpong_[pp], rt.h_dma_slab, rt.dma_lo.total_bytes,
                                  cudaMemcpyHostToDevice, dma_stream_));
        AXD_F1_CK(cudaEventRecord(ev_dma_ready_[pp], dma_stream_));
        dma_pp_in_use_[pp] = true;
      };
      auto enqueue_pf_l = [&](int l) {
        if (l < 0 || l >= spec_.n_layer || l < next_pf_l) return;
        next_pf_l = l + 1;
        const auto& rt = layers_[static_cast<size_t>(l)];
        if (rt.n_cpu <= 0 || !rt.h_cpu_slab) return;
        const int pp = l & 1;
        if (pf_cpu_pp_in_use_[pp]) {
          if (rt.h_cpu_registered) AXD_F1_CK(cudaStreamWaitEvent(dma_stream_, ev_pf_cpu_consumed_[pp], 0));
          else host_spin_wait_event(ev_pf_cpu_consumed_[pp]);
        }
        if (rt.h_cpu_registered) {
          AXD_F1_CK(cudaMemcpyAsync(d_pf_cpu_pingpong_[pp], rt.h_cpu_slab, rt.cpu_lo.total_bytes,
                                    cudaMemcpyHostToDevice, dma_stream_));
        } else {
          std::memcpy(h_pf_cpu_stage_[pp], rt.h_cpu_slab, rt.cpu_lo.total_bytes);
          AXD_F1_CK(cudaMemcpyAsync(d_pf_cpu_pingpong_[pp], h_pf_cpu_stage_[pp], rt.cpu_lo.total_bytes,
                                    cudaMemcpyHostToDevice, dma_stream_));
        }
        AXD_F1_CK(cudaEventRecord(ev_pf_cpu_ready_[pp], dma_stream_));
        pf_cpu_pp_in_use_[pp] = true;
      };

      enqueue_dma_l(0);
      enqueue_dma_l(1);
      enqueue_pf_l(0);
      if (spec_.n_layer > 1 && layers_[1].h_cpu_registered) enqueue_pf_l(1);
      (void)cudaStreamQuery(dma_stream_);

      // 2. Layer-First Super-Chunk Loop
      for (int l = 0; l < spec_.n_layer; ++l) {
        const auto& ls = spec_.layers[static_cast<size_t>(l)];
        const auto& rt = layers_[static_cast<size_t>(l)];
        const int pp = l & 1;
        const bool has_offload_l = (rt.n_dma > 0) || (rt.n_cpu > 0);

        enqueue_dma_l(l + 1);
        enqueue_pf_l(l + 1);

        // Phase A: Attention + Static VRAM FFN across all `n_tiles` (hides 100% of Layer `l` PCIe DMA!)
        for (int t = 0; t < n_tiles; ++t) {
          const int t_off = t * micro_tile;
          const int m_t = std::min(micro_tile, S_len - t_off);
          float* d_xt = sc.d_sc_x + static_cast<size_t>(t_off) * spec_.n_embd;
          float* d_ft = sc.d_sc_ffn + static_cast<size_t>(t_off) * spec_.n_embd;
          const int32_t* d_pos_t = sc.d_sc_pos + t_off;

          const bool can_fuse_sc_attn_ffn =
              !is_fitq2_ && !rt.has_ffn_in_lora && !rt.ffn_uses_dev_mats && (rt.n_vram > 0) &&
              !fitq1_a16_ && rt.gu_share_rot &&
              spec_.norm_kind == model::NormKind::RMSNorm && !rt.d_ffn_norm_bias &&
              (rt.ffn_gate_rot_in == 512 || rt.ffn_gate_rot_in == 256);
          bool sc_ffn_in_ready = false;
          run_attention_sublayer(l, d_xt, m_t, sc_base_pos + t_off, d_pos_t, nullptr, nullptr, nullptr,
                                 nullptr, /*attn_in_ready=*/false,
                                 can_fuse_sc_attn_ffn ? rt.d_ffn_norm : nullptr,
                                 can_fuse_sc_attn_ffn ? rt.d_ffn_gate_sign_in : nullptr,
                                 can_fuse_sc_attn_ffn ? rt.ffn_gate_rot_in : 1,
                                 can_fuse_sc_attn_ffn ? &sc_ffn_in_ready : nullptr,
                                 nullptr, nullptr, nullptr, nullptr,
                                 imma4_attn_prefill_enabled());

          if (rt.ffn_uses_dev_mats) {
            apply_norm(d_xt, rt.d_ffn_norm, rt.d_ffn_norm_bias, m_t, d_x_norm_);
            run_gpu_ffn_dev_mats(ls, rt, m_t, d_x_norm_, d_ft, /*allow_imma4=*/true);
            kern::gpu::k_sublayer_postnorm_residual<<<m_t, 256, 0, compute_stream_>>>(
                d_xt, spec_.n_embd, d_ft, spec_.n_embd, nullptr, 0,
                ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr,
                rt.d_layer_scalar, spec_.n_embd, post_eps, spec_.norm_add_unit_offset);
            continue;
          }

          if (rt.n_vram > 0) {
            const bool sc_ffn_a16 = use_a16_for_rot(rt.ffn_gate_rot_in);
            const bool sc_fuse_res = !has_offload_l && !ls.has_post_ffn_norm && (rt.d_layer_scalar == nullptr);
            if (!sc_ffn_in_ready) {
              const bool fused_sc_nr =
                  !is_fitq2_ && !rt.has_ffn_in_lora && !sc_ffn_a16 && rt.gu_share_rot &&
                  spec_.norm_kind == model::NormKind::RMSNorm && !rt.d_ffn_norm_bias &&
                  vx::dense_fitq1::launch_m5_fitq1_rmsnorm_rot_a8(
                      d_xt, rt.d_ffn_norm, spec_.rms_eps, spec_.norm_add_unit_offset,
                      rt.d_ffn_gate_sign_in, m_t, spec_.n_embd, rt.ffn_gate_rot_in,
                      d_ffn_in_i8_, d_ffn_in_scale_, d_ffn_in_sum_, nullptr, compute_stream_);
              if (!fused_sc_nr) {
                apply_norm(d_xt, rt.d_ffn_norm, rt.d_ffn_norm_bias, m_t, d_x_norm_);
                rotate_input(d_x_norm_, rt.d_ffn_gate_sign_in, m_t, spec_.n_embd, rt.ffn_gate_rot_in,
                             d_ffn_in_i8_, d_ffn_in_scale_, d_ffn_in_sum_,
                             sc_ffn_a16 ? d_ffn_in_rot_f32_ : d_rot_f32_tmp_, d_ffn_in_wsum_);
              }
            }
            run_gpu_ffn_slab(ls, rt, rt.d_vram_slab, rt.vram_lo, 0, rt.n_vram, m_t, d_x_norm_,
                             d_ffn_in_i8_, d_ffn_in_scale_, d_ffn_in_sum_,
                             sc_ffn_a16 ? d_ffn_in_rot_f32_ : nullptr,
                             sc_fuse_res, sc_fuse_res ? d_xt : d_ft,
                             /*apply_dn_rot_out=*/!has_offload_l,
                             sc_fuse_res ? d_ft : nullptr,
                             /*allow_imma4=*/true);
            if (!has_offload_l) {
              if (sc_fuse_res) {
                add_bias(d_xt, spec_.n_embd, rt.d_b_ffn_down, m_t, spec_.n_embd);
              } else {
                add_bias(d_ft, spec_.n_embd, rt.d_b_ffn_down, m_t, spec_.n_embd);
                kern::gpu::k_sublayer_postnorm_residual<<<m_t, 256, 0, compute_stream_>>>(
                    d_xt, spec_.n_embd, d_ft, spec_.n_embd, nullptr, 0,
                    ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr,
                    rt.d_layer_scalar, spec_.n_embd, post_eps, spec_.norm_add_unit_offset);
              }
            }
          } else if (!has_offload_l) {
            AXD_F1_CK(cudaMemsetAsync(d_ft, 0, static_cast<size_t>(m_t) * spec_.n_embd * sizeof(float), compute_stream_));
            add_bias(d_ft, spec_.n_embd, rt.d_b_ffn_down, m_t, spec_.n_embd);
            kern::gpu::k_sublayer_postnorm_residual<<<m_t, 256, 0, compute_stream_>>>(
                d_xt, spec_.n_embd, d_ft, spec_.n_embd, nullptr, 0,
                ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr,
                rt.d_layer_scalar, spec_.n_embd, post_eps, spec_.norm_add_unit_offset);
          }
        }

        // Phase B: Streamed DMA + PF-CPU FFN across ALL `n_tiles` (reuses Layer `l` DMA buffer `n_tiles`x!)
        if (has_offload_l) {
          if (rt.n_dma > 0) AXD_F1_CK(cudaStreamWaitEvent(compute_stream_, ev_dma_ready_[pp], 0));
          if (rt.n_cpu > 0) AXD_F1_CK(cudaStreamWaitEvent(compute_stream_, ev_pf_cpu_ready_[pp], 0));

          for (int t = 0; t < n_tiles; ++t) {
            const int t_off = t * micro_tile;
            const int m_t = std::min(micro_tile, S_len - t_off);
            float* d_xt = sc.d_sc_x + static_cast<size_t>(t_off) * spec_.n_embd;
            float* d_ft = sc.d_sc_ffn + static_cast<size_t>(t_off) * spec_.n_embd;

            const bool sc_ffn_a16 = use_a16_for_rot(rt.ffn_gate_rot_in);
            const bool fused_sc_nr_b =
                !is_fitq2_ && !rt.has_ffn_in_lora && !sc_ffn_a16 && rt.gu_share_rot &&
                spec_.norm_kind == model::NormKind::RMSNorm && !rt.d_ffn_norm_bias &&
                vx::dense_fitq1::launch_m5_fitq1_rmsnorm_rot_a8(
                    d_xt, rt.d_ffn_norm, spec_.rms_eps, spec_.norm_add_unit_offset,
                    rt.d_ffn_gate_sign_in, m_t, spec_.n_embd, rt.ffn_gate_rot_in,
                    d_ffn_in_i8_, d_ffn_in_scale_, d_ffn_in_sum_, nullptr, compute_stream_);
            if (!fused_sc_nr_b) {
              apply_norm(d_xt, rt.d_ffn_norm, rt.d_ffn_norm_bias, m_t, d_x_norm_);
              rotate_input(d_x_norm_, rt.d_ffn_gate_sign_in, m_t, spec_.n_embd, rt.ffn_gate_rot_in,
                           d_ffn_in_i8_, d_ffn_in_scale_, d_ffn_in_sum_,
                           sc_ffn_a16 ? d_ffn_in_rot_f32_ : d_rot_f32_tmp_, d_ffn_in_wsum_);
            }

            bool acc_init = (rt.n_vram > 0);
            if (rt.n_dma > 0) {
              run_gpu_ffn_slab(ls, rt, d_dma_pingpong_[pp], rt.dma_lo, rt.n_vram, rt.n_dma, m_t, d_x_norm_,
                               d_ffn_in_i8_, d_ffn_in_scale_, d_ffn_in_sum_,
                               sc_ffn_a16 ? d_ffn_in_rot_f32_ : nullptr,
                               acc_init, d_ft, false, nullptr, /*allow_imma4=*/true);
              acc_init = true;
            }
            if (rt.n_cpu > 0) {
              run_gpu_ffn_slab(ls, rt, d_pf_cpu_pingpong_[pp], rt.cpu_lo, rt.n_vram + rt.n_dma, rt.n_cpu, m_t, d_x_norm_,
                               d_ffn_in_i8_, d_ffn_in_scale_, d_ffn_in_sum_,
                               sc_ffn_a16 ? d_ffn_in_rot_f32_ : nullptr,
                               acc_init, d_ft, false, nullptr, /*allow_imma4=*/true);
              acc_init = true;
            }
            if (acc_init && rt.dn_rot_out > 1) {
              if (is_fitq2_) {
                vx::dense_fitq2::launch_fitq2_inv_rot_out(
                    d_ft, rt.d_dn_out_signs, m_t, spec_.n_embd, spec_.n_embd, spec_.n_embd,
                    rt.dn_rot_out, false, d_ft, compute_stream_);
              } else {
                vx::dense_fitq1::launch_m5_fitq1_inv_rot_out(
                    d_ft, rt.d_dn_out_signs, m_t, spec_.n_embd, spec_.n_embd, spec_.n_embd,
                    rt.dn_rot_out, false, d_ft, compute_stream_);
              }
            }
            add_bias(d_ft, spec_.n_embd, rt.d_b_ffn_down, m_t, spec_.n_embd);
            kern::gpu::k_sublayer_postnorm_residual<<<m_t, 256, 0, compute_stream_>>>(
                d_xt, spec_.n_embd, d_ft, spec_.n_embd, nullptr, 0,
                ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr,
                rt.d_layer_scalar, spec_.n_embd, post_eps, spec_.norm_add_unit_offset);
          }

          if (rt.n_dma > 0) {
            AXD_F1_CK(cudaEventRecord(ev_dma_consumed_[pp], compute_stream_));
            enqueue_dma_l(l + 2);
          }
          if (rt.n_cpu > 0) {
            AXD_F1_CK(cudaEventRecord(ev_pf_cpu_consumed_[pp], compute_stream_));
            if (l + 2 < spec_.n_layer && layers_[static_cast<size_t>(l + 2)].h_cpu_registered) {
              enqueue_pf_l(l + 2);
            }
          }
          if (plan_.hw.is_wddm) {
            (void)cudaStreamQuery(dma_stream_);
            (void)cudaStreamQuery(compute_stream_);
          }
        }

        if (want_taps) {
          for (int ts = 0; ts < num_taps; ++ts) {
            if (tap_layer_ids_[static_cast<size_t>(ts)] == l) {
              for (int t = 0; t < n_tiles; ++t) {
                const int t_off = t * micro_tile;
                const int m_t = std::min(micro_tile, S_len - t_off);
                const int n_el = m_t * spec_.n_embd;
                k_fitq1_pack_single_tap_bf16<<<(n_el + 255) / 256, 256, 0, compute_stream_>>>(
                    sc.d_sc_x + static_cast<size_t>(t_off) * spec_.n_embd, n_el, d_tap_bf16_);
                AXD_F1_CK(cudaMemcpyAsync(
                    h_sc_taps_slot[static_cast<size_t>(ts)].data() + static_cast<size_t>(t_off) * spec_.n_embd,
                    d_tap_bf16_, static_cast<size_t>(n_el) * sizeof(uint16_t),
                    cudaMemcpyDeviceToHost, compute_stream_));
              }
            }
          }
        }
      }

      int& sc_cur_seq = slot_seq_len_[static_cast<size_t>(active_prefill_slot_)];
      int& sc_cur_max = slot_max_seq_[static_cast<size_t>(active_prefill_slot_)];
      sc_cur_seq += S_len;
      sc_cur_max = std::max(sc_cur_max, sc_cur_seq);
      if (active_prefill_slot_ == 0) {
        seq_len_ = sc_cur_seq;
        max_seq_since_reset_ = sc_cur_max;
      }

      if (want_taps) {
        AXD_F1_CK(cudaStreamSynchronize(compute_stream_));
        const size_t H = static_cast<size_t>(spec_.n_embd);
        const size_t tap_row_elems = static_cast<size_t>(num_taps) * H;
        for (int sub = 0; sub < S_len; sub += kPrefillChunkSize) {
          const int n_sub = std::min(kPrefillChunkSize, S_len - sub);
          for (int m = 0; m < n_sub; ++m) {
            for (int ts = 0; ts < num_taps; ++ts) {
              std::memcpy(h_tap_interleave.data() + (static_cast<size_t>(m) * num_taps + ts) * H,
                          h_sc_taps_slot[static_cast<size_t>(ts)].data() + static_cast<size_t>(sub + m) * H,
                          H * sizeof(uint16_t));
            }
          }
          AXD_F1_CK(cudaMemcpy(d_tap_bf16_, h_tap_interleave.data(),
                               static_cast<size_t>(n_sub) * tap_row_elems * sizeof(uint16_t),
                               cudaMemcpyHostToDevice));
          if (on_slot_prefill_tap_chunk_) {
            on_slot_prefill_tap_chunk_(active_prefill_slot_, d_tap_bf16_, sc_base_pos + sub, n_sub);
          } else if (on_prefill_tap_chunk_) {
            on_prefill_tap_chunk_(d_tap_bf16_, sc_base_pos + sub, n_sub);
          }
        }
      }

      if (is_last_sc) {
        const float* d_final_in = sc.d_sc_x + static_cast<size_t>(S_len - 1) * spec_.n_embd;
        last_logits_scaled_ = (last_logits_out != nullptr);
        run_lm_head(d_final_in, 1, last_logits_out != nullptr, false, keep_device_logits);
        AXD_F1_CK(cudaMemcpyAsync(&out_next_tok, d_argmax_, sizeof(int32_t),
                                  cudaMemcpyDeviceToHost, compute_stream_));
        if (last_logits_out) {
          AXD_F1_CK(cudaMemcpyAsync(last_logits_out, d_logits_,
                                    static_cast<size_t>(spec_.n_vocab) * sizeof(float),
                                    cudaMemcpyDeviceToHost, compute_stream_));
        }
      }
    }

    AXD_F1_CK(cudaStreamSynchronize(compute_stream_));
    return true;
  }

  model::DenseModelSpec spec_;
  plan::SplitPlan plan_;
  EngineConfig cfg_;
  StageSlice stage_{};
  EngineStats stats_{};

  bool is_fitq2_ = false;
  int a8_block_size_ = 128;
  int max_a8_blocks_ = 1;
  int max_ffn_in_blocks_ = 1;
  std::shared_ptr<vx::fitq::FitqFile> fitq_file_;
  std::shared_ptr<vx::fitq2::Fitq2Model> fitq2_file_;
  const vx::fitq::TensorRecord* embed_rec_ = nullptr;
  const vx::fitq2::TensorRecord* embed_rec_v2_ = nullptr;

  bool kv_int8_ = true;
  bool kv_fp4_ = false;
  bool use_paged_kv_ = false;
  bool has_swa_layers_ = false;
  int uniform_swa_win_ = 0;
  int bt_stride_ = 0;
  int paged_glob_blocks_ = 0;
  int paged_swa_blocks_ = 0;
  PagedKvManager paged_glob_;
  PagedKvManager paged_swa_;
  int32_t* d_block_tables_glob_ = nullptr;
  int32_t* d_block_tables_swa_ = nullptr;
  int32_t* h_bt_glob_pin_ = nullptr;
  int32_t* h_bt_swa_pin_ = nullptr;
  std::vector<int32_t> h_bt_stage_;
  __half* d_kv_f16_k_tmp_ = nullptr;
  __half* d_kv_f16_v_tmp_ = nullptr;
  int32_t* d_seq_linear_slots_ = nullptr;
  int max_lora_rank_ = 0;
  float* d_lora_tmp_ = nullptr;
  float* d_embd_pool_ = nullptr;
  bool any_offload_ = false;
  bool any_fused_qkv_ = false;
  bool layer0_dma_prefetched_ = false;
  int seq_len_ = 0;
  int max_seq_since_reset_ = 0;
  int max_slots_ = 1;
  int active_prefill_slot_ = 0;
  int uniform_swa_ring_cap_ = 0;
  int uniform_swa_slot_stride_ = 0;
  int uniform_glob_slot_stride_ = 0;
  bool has_long_rope_ = false;
  int logit_row_cap_ = kMaxSpecWindow;
  std::vector<int> slot_seq_len_;
  std::vector<int> slot_max_seq_;
  std::vector<LastBatchRec> last_batch_recs_;
  int max_batch_ = kPrefillChunkSize;
  int max_q_dim_ = 0;
  int max_kv_dim_ = 0;
  int max_qkv_dim_ = 0;
  int max_n_ff_ = 0;

  cudaStream_t compute_stream_ = nullptr;
  cudaStream_t dma_stream_ = nullptr;
  cudaEvent_t ev_embd_copied_ = nullptr;
  bool embd_pin_pending_ = false;
  cudaEvent_t ev_dma_ready_[2] = {nullptr, nullptr};
  cudaEvent_t ev_dma_consumed_[2] = {nullptr, nullptr};
  bool dma_pp_in_use_[2] = {false, false};
  cudaEvent_t ev_pf_cpu_ready_[2] = {nullptr, nullptr};
  cudaEvent_t ev_pf_cpu_consumed_[2] = {nullptr, nullptr};
  bool pf_cpu_pp_in_use_[2] = {false, false};
  std::string dev_pci_bus_id_;

  float* d_output_norm_ = nullptr;
  float* d_output_norm_bias_ = nullptr;
  DevFitq1Mat head_;
  std::vector<Fitq1LayerRuntime> layers_;

  uint8_t* d_dma_pingpong_[2] = {nullptr, nullptr};
  uint8_t* d_pf_cpu_pingpong_[2] = {nullptr, nullptr};
  uint8_t* h_pf_cpu_stage_[2] = {nullptr, nullptr};
  size_t h_pf_stage_alloc_bytes_ = 0;
  bool h_pf_stage_registered_[2] = {false, false};
  bool h_pf_stage_cuda_host_[2] = {false, false};

  // GPU activation scratch
  float* d_x_ = nullptr;
  float* d_x_norm_ = nullptr;
  float* d_q_ = nullptr;
  float* d_attn_out_ = nullptr;
  float* d_k_raw_ = nullptr;
  float* d_v_raw_ = nullptr;
  float* d_attn_gate_ = nullptr;
  float* d_qkv_tmp_ = nullptr;
  float* d_proj_tmp_ = nullptr;
  float* d_gate_buf_ = nullptr;
  float* d_up_buf_ = nullptr;
  float* d_ffn_accum_ = nullptr;

  int8_t* d_act_i8_ = nullptr;
  float* d_act_scale_ = nullptr;
  int32_t* d_act_sum_ = nullptr;
  float* d_act_wsum_ = nullptr;
  int8_t* d_ffn_in_i8_ = nullptr;
  float* d_ffn_in_scale_ = nullptr;
  int32_t* d_ffn_in_sum_ = nullptr;
  float* d_ffn_in_wsum_ = nullptr;
  float* d_rot_f32_tmp_ = nullptr;
  float* d_ffn_in_rot_f32_ = nullptr;
  bool fitq1_a16_ = false;

  float* d_logits_ = nullptr;
  int32_t* d_argmax_ = nullptr;
  float* d_lm_max_val_ = nullptr;
  float* d_lm_blk_val_ = nullptr;
  int32_t* d_lm_blk_idx_ = nullptr;
  float* d_argmax_pval_ = nullptr;
  int32_t* d_argmax_pidx_ = nullptr;
  float* d_top20_s1_val_ = nullptr;
  int32_t* d_top20_s1_idx_ = nullptr;
  float* d_top20_val_ = nullptr;
  int32_t* d_top20_idx_ = nullptr;
  float* h_top20_val_pin_ = nullptr;
  int32_t* h_top20_idx_pin_ = nullptr;
  int32_t* h_argmax_pin_ = nullptr;
  kern::gpu::GpuSpecSamplerState gpu_sampler_{};
  bool last_logits_scaled_ = false;

  Fitq1KvCommitDesc* d_kv_commit_descs_ = nullptr;
  int32_t* d_positions_ = nullptr;
  int32_t* d_vision_block_id_ = nullptr;
  std::vector<int32_t> h_vision_block_id_;
  int32_t* d_slots_swa_ = nullptr;
  int32_t* d_slots_glob_ = nullptr;
  uint32_t* d_tree_mask_ = nullptr;
  kern::gpu::BatchSeqDesc* d_batch_seqs_swa_ = nullptr;
  kern::gpu::BatchSeqDesc* d_batch_seqs_glob_ = nullptr;
  int32_t* d_tok_seq_id_ = nullptr;
  int32_t* d_batch_commit_src_swa_ = nullptr;
  int32_t* d_batch_commit_dst_swa_ = nullptr;
  int32_t* d_batch_commit_src_glob_ = nullptr;
  int32_t* d_batch_commit_dst_glob_ = nullptr;
  int32_t* d_gather_rows_ = nullptr;
  kern::gpu::BatchSeqDesc* h_batch_seqs_swa_pin_ = nullptr;
  kern::gpu::BatchSeqDesc* h_batch_seqs_glob_pin_ = nullptr;
  int32_t* h_tok_seq_id_pin_ = nullptr;
  int32_t* h_batch_commit_src_swa_pin_ = nullptr;
  int32_t* h_batch_commit_dst_swa_pin_ = nullptr;
  int32_t* h_batch_commit_src_glob_pin_ = nullptr;
  int32_t* h_batch_commit_dst_glob_pin_ = nullptr;
  int32_t* h_gather_rows_pin_ = nullptr;
  Fitq1StepMeta* d_step_meta_ = nullptr;
  int32_t* h_positions_pin_ = nullptr;
  int h_positions_pin_cap_ = 0;
  int32_t* h_slots_swa_pin_ = nullptr;
  int32_t* h_slots_glob_pin_ = nullptr;
  uint32_t* h_tree_mask_pin_ = nullptr;
  Fitq1StepMeta* h_step_meta_pin_ = nullptr;
  bool cuda_graph_disabled_ = false;
  std::vector<Fitq1GraphEntry> cuda_graphs_;

  float* h_embd_stage_pin_ = nullptr;
  int h_embd_stage_cap_ = 0;
  std::vector<float> h_embd_dyn_;

  // Zero-copy mapped host buffers for CPU AVX2 spin-doorbell
  int8_t* h_cpu_i8_pin_ = nullptr;
  int8_t* d_cpu_i8_mapped_ = nullptr;
  float* h_cpu_scale_pin_ = nullptr;
  float* d_cpu_scale_mapped_ = nullptr;
  int32_t* h_cpu_sum_pin_ = nullptr;
  int32_t* d_cpu_sum_mapped_ = nullptr;
  float* h_cpu_wsum_pin_ = nullptr;
  float* d_cpu_wsum_mapped_ = nullptr;
  float* h_y_cpu_pin_ = nullptr;
  float* d_y_cpu_mapped_ = nullptr;
  uint32_t* h_x_ready_flag_ = nullptr;
  uint32_t* d_x_ready_flag_ = nullptr;
  uint32_t x_ready_tag_ = 0;

  int last_tree_m_ = 0;
  std::vector<int32_t> last_slots_swa_;
  std::vector<int32_t> last_slots_glob_;

  std::vector<int32_t> tap_layer_ids_;
  uint16_t* d_tap_bf16_ = nullptr;
  size_t d_tap_alloc_bytes_ = 0;
  PrefillTapCallback on_prefill_tap_chunk_;
  SlotPrefillTapCallback on_slot_prefill_tap_chunk_;
  int prefill_tap_min_pos_ = 0;
  std::vector<int> prefill_tap_min_pos_per_slot_;

  int slot_prefill_tap_min_pos(int slot_id) const noexcept {
    if (slot_id >= 0 && static_cast<size_t>(slot_id) < prefill_tap_min_pos_per_slot_.size()) {
      return prefill_tap_min_pos_per_slot_[static_cast<size_t>(slot_id)];
    }
    return prefill_tap_min_pos_;
  }

  std::unique_ptr<vx::dense_fitq1_cpu::Fitq1DenseFfnCpuPool> cpu_pool_;
  std::unique_ptr<vx::dense_fitq2_cpu::Fitq2DenseFfnCpuPool> cpu_pool_v2_;

  bool pf_prof_enabled_ = false;
  bool dec_prof_enabled_ = false;
  int pf_prof_printed_ = 0;
  cudaEvent_t pf_ev0_ = nullptr;
  cudaEvent_t pf_ev1_ = nullptr;
};

}  // namespace

std::unique_ptr<EngineBackend> make_fitq1_engine_backend(const fitq::Fitq1DenseWeights& weights,
                                                         const plan::SplitPlan& split_plan,
                                                         const EngineConfig& cfg,
                                                         StageSlice stage) {
  return std::make_unique<Fitq1EngineBackend>(weights, split_plan, cfg, stage);
}

}  // namespace axd::engine
