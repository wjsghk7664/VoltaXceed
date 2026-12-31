// Native 2-GPU Tensor Parallelism (`TP=2`) FITQ 1.0 (`.fitq`) Engine Backend for AmpereXceed-Dense (`sm_80` / `sm_86`).
//
// Features:
//   - Sticky-device `DualRankExecutor` (~100 ns atomic spin-wakeup + lockstep host barrier).
//   - Block-Scaled Coalesced 128-bit `LL128-F16` (and exact `LL128-F32`) Direct-Push P2P & Mapped Host-Ring
//     AllReduce + AllGather: 4x less PCIe traffic & 64x fewer polling threads than LL8-FP32, 0 FP16 overflow,
//     100% bit-symmetric Rank 0 == Rank 1 activations, 100% Multi-GPU CUDA-Graph capturable!
//   - Automatic `o_proj` sharding:
//       * Row-Parallel column-sharded `Wo` + 1 AllReduce(`n_embd`) when `wo.rot_in <= q_local` (Gemma 4 / Llama / Qwen).
//       * Row-Sharded `Wo` + AllGather(`q_local`) + bit-exact `R_4096` + AllGather(`n_embd/2`) when `wo.rot_in > q_local`
//         (Muse-Glimmer-1.5-30B `wo.rot_in=4096 > q_local=2048` -> 20% less wire bytes than AR & bit-exact A8!).
//   - Rotation-aligned FFN sharding (`19968 = 10240 + 9728` for `ffn_rot_align=512` on Muse-Glimmer) + fused `GateUp`.
//   - KV-head sharding (`n_head_kv/2` per GPU when even -> 2x KV cache capacity!) with Contiguous & Paged Radix KV
//     across `FP16`, `INT8`, and `FP4-KV`.
//   - Vocab-sharded LM head (`V/2` per GPU) with zero-`d_logits` fused greedy IMMA/dp4a argmax AND exact distributed
//     online-LSE `T > 0` SpecInfer residual sampling (`~200 B` overhead, zero full-vocab gather!).
//   - Dual-rank BF16 DFlash target taps + optional full Rank-0 LM head view for zero-copy TP=1 DFlash-2 sharing.
#include "engine/engine_backend.h"
#include "engine/tp2_executor.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include "core/error.h"
#include "fitq/fitq_dense_model.h"
#include "gpu/device_ctx.cuh"
#include "kern/gpu_dense_ops.cuh"
#include "kern/gpu_fitq1.cuh"
#include "kern/gpu_fitq2.cuh"
#include "kern/gpu_tp2_collective.cuh"
#include "multi/peer_link_policy.h"
#include "platform/platform.h"
#include "probe/probe.h"

namespace axd::engine {

namespace {

#define AXD_TP2_CK(call)                                                                         \
  do {                                                                                           \
    cudaError_t err__ = (call);                                                                  \
    if (err__ != cudaSuccess) {                                                                  \
      vx::fail("TP2 CUDA error at {}:{}: {} ({})", __FILE__, __LINE__, cudaGetErrorString(err__),\
               static_cast<int>(err__));                                                         \
    }                                                                                            \
  } while (0)

void* tp2_alloc_padded(size_t nbytes) {
  if (nbytes == 0) return nullptr;
  void* p = nullptr;
  AXD_TP2_CK(cudaMalloc(&p, nbytes + 64));
  AXD_TP2_CK(cudaMemset(static_cast<uint8_t*>(p) + nbytes, 0, 64));
  return p;
}

template <typename T>
T* tp2_upload_array(const T* src, size_t count) {
  if (!src || count == 0) return nullptr;
  T* d = static_cast<T*>(tp2_alloc_padded(count * sizeof(T)));
  AXD_TP2_CK(cudaMemcpy(d, src, count * sizeof(T), cudaMemcpyHostToDevice));
  return d;
}

float* tp2_upload_f32_slice(const std::vector<float>& v, int off, int len) {
  if (v.empty() || len <= 0) return nullptr;
  if (off < 0 || off + len > static_cast<int>(v.size())) {
    vx::fail("tp2_upload_f32_slice: [{}, {}) out of size {}", off, off + len, v.size());
  }
  return tp2_upload_array(v.data() + off, static_cast<size_t>(len));
}

inline void tp2_spin_wait_event(cudaEvent_t ev) {
  for (int spin = 0; spin < 500000; ++spin) {
    const cudaError_t st = cudaEventQuery(ev);
    if (st == cudaSuccess) return;
    if (st != cudaErrorNotReady) AXD_TP2_CK(st);
#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
  }
  AXD_TP2_CK(cudaEventSynchronize(ev));
}

struct Tp2StepMeta {
  int32_t prefix_len = 0;
};

struct Tp2GraphKey {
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
  uint64_t long_rope_mask = 0;
  uint64_t splits_hash = 0;

  bool operator==(const Tp2GraphKey& o) const = default;
};

struct Tp2GraphEntry {
  Tp2GraphKey key{};
  int seen = 0;
  cudaGraphExec_t exec[2] = {nullptr, nullptr};
};

struct Tp2KvCommitDesc {
  void* d_k = nullptr;
  void* d_v = nullptr;
  __half* d_ks = nullptr;
  __half* d_vs = nullptr;
  int kv_dim = 0;
  int n_head_kv = 0;
  int swa_ring_cap = 0;
  int is_sliding = 0;
};

struct Tp2TreeCommitPlan32 {
  int32_t src_swa[kMaxSpecWindow];
  int32_t src_glob[kMaxSpecWindow];
  int seq_base = 0;
};

template <int KV_FMT>
static __global__ void __launch_bounds__(256) k_tp2_commit_kv_all_layers(
    const Tp2KvCommitDesc* __restrict__ layers,
    Tp2TreeCommitPlan32 plan,
    int K) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int l = static_cast<int>(blockIdx.y);
  const Tp2KvCommitDesc d = layers[l];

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
static __global__ void __launch_bounds__(256) k_tp2_commit_kv_batch_all_layers(
    const Tp2KvCommitDesc* __restrict__ layers,
    const int32_t* __restrict__ src_swa,
    const int32_t* __restrict__ dst_swa,
    int n_swa,
    const int32_t* __restrict__ src_glob,
    const int32_t* __restrict__ dst_glob,
    int n_glob) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int l = static_cast<int>(blockIdx.y);
  const Tp2KvCommitDesc d = layers[l];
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
      const int s = srcs[i], t = dsts[i];
      if (s == t) continue;
      if (idx < kv_bytes) {
        kc[static_cast<size_t>(t) * kv_bytes + idx] = kc[static_cast<size_t>(s) * kv_bytes + idx];
        if (vc != kc) vc[static_cast<size_t>(t) * kv_bytes + idx] = vc[static_cast<size_t>(s) * kv_bytes + idx];
      }
      if (idx < kv_groups) {
        d.d_ks[static_cast<size_t>(t) * kv_groups + idx] = d.d_ks[static_cast<size_t>(s) * kv_groups + idx];
        if (d.d_vs != d.d_ks) d.d_vs[static_cast<size_t>(t) * kv_groups + idx] = d.d_vs[static_cast<size_t>(s) * kv_groups + idx];
      }
    }
  } else if constexpr (KV_FMT == 1) {
    int8_t* kc = static_cast<int8_t*>(d.d_k);
    int8_t* vc = static_cast<int8_t*>(d.d_v);
    for (int i = 0; i < n_ops; ++i) {
      const int s = srcs[i], t = dsts[i];
      if (s == t) continue;
      if (idx < d.kv_dim) {
        kc[static_cast<size_t>(t) * d.kv_dim + idx] = kc[static_cast<size_t>(s) * d.kv_dim + idx];
        if (vc != kc) vc[static_cast<size_t>(t) * d.kv_dim + idx] = vc[static_cast<size_t>(s) * d.kv_dim + idx];
      }
      if (idx < d.n_head_kv) {
        d.d_ks[static_cast<size_t>(t) * d.n_head_kv + idx] = d.d_ks[static_cast<size_t>(s) * d.n_head_kv + idx];
        if (d.d_vs != d.d_ks) d.d_vs[static_cast<size_t>(t) * d.n_head_kv + idx] = d.d_vs[static_cast<size_t>(s) * d.n_head_kv + idx];
      }
    }
  } else {
    __half* kc = static_cast<__half*>(d.d_k);
    __half* vc = static_cast<__half*>(d.d_v);
    for (int i = 0; i < n_ops; ++i) {
      const int s = srcs[i], t = dsts[i];
      if (s == t) continue;
      if (idx < d.kv_dim) {
        kc[static_cast<size_t>(t) * d.kv_dim + idx] = kc[static_cast<size_t>(s) * d.kv_dim + idx];
        if (vc != kc) vc[static_cast<size_t>(t) * d.kv_dim + idx] = vc[static_cast<size_t>(s) * d.kv_dim + idx];
      }
    }
  }
}

static __global__ void __launch_bounds__(256) k_tp2_pack_layer_tap_bf16(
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

static __global__ void __launch_bounds__(256) k_tp2_gather_rows_f32(
    const float* __restrict__ src, const int32_t* __restrict__ row_idx,
    int count, int H, float* __restrict__ dst) {
  const int total = count * H;
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < total) {
    const int r = idx / H;
    const int c = idx - r * H;
    dst[idx] = src[static_cast<size_t>(row_idx[r]) * H + c];
  }
}

static __global__ void __launch_bounds__(256, 4) k_tp2_exact_linear(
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
    if (dtype_code == 0) {
      const __half* wh = reinterpret_cast<const __half*>(w_raw) + static_cast<size_t>(row) * K;
      for (int k = lane; k < K; k += 32) acc = __fmaf_rn(__half2float(wh[k]), xm[k], acc);
    } else if (dtype_code == 1) {
      const uint16_t* wb = reinterpret_cast<const uint16_t*>(w_raw) + static_cast<size_t>(row) * K;
      for (int k = lane; k < K; k += 32) {
        acc = __fmaf_rn(__uint_as_float(static_cast<uint32_t>(wb[k]) << 16), xm[k], acc);
      }
    } else {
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

static __global__ void __launch_bounds__(64) k_tp2_gather_argmax_val_and_offset(
    const float* __restrict__ logits, int v_local, int v0,
    float mult, float softcap, int rows,
    int32_t* __restrict__ argmax_io, float* __restrict__ max_val_out) {
  const int m = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
  if (m >= rows) return;
  const int32_t li = argmax_io[m];
  float v = (li >= 0 && li < v_local) ? logits[static_cast<size_t>(m) * v_local + li] : -1e38f;
  if (mult != 1.0f) v *= mult;
  if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
  max_val_out[m] = v;
  argmax_io[m] = v0 + li;
}

static __global__ void __launch_bounds__(64) k_tp2_add_v0_argmax(
    int32_t* __restrict__ argmax_io, int v0, int rows) {
  const int m = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
  if (m < rows) argmax_io[m] += v0;
}

struct DevTp2Mat {
  bool valid = false;
  bool is_fitq2 = false;
  bool is_plain8 = false;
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
  bool owns_data = true;
  bool owns_sign_in = false;
};

void free_dev_tp2_mat(DevTp2Mat& d) {
  if (d.owns_data) {
    if (d.d_streams) (void)cudaFree(d.d_streams);
    if (d.d_u8) (void)cudaFree(d.d_u8);
    if (d.d_exact_data) (void)cudaFree(d.d_exact_data);
    if (d.d_s_row) (void)cudaFree(d.d_s_row);
    if (d.d_s_row_f32) (void)cudaFree(d.d_s_row_f32);
    if (d.d_out_signs) (void)cudaFree(d.d_out_signs);
  }
  if (d.owns_sign_in && d.d_sign_in) (void)cudaFree(d.d_sign_in);
  d = DevTp2Mat{};
}

DevTp2Mat upload_fitq1_row_slice(const fitq::Fitq1MatrixView& mv, int r0, int nrows_slice,
                                 uint32_t* shared_sign_in = nullptr) {
  DevTp2Mat d;
  if (!mv.valid() || nrows_slice <= 0) return d;
  if (r0 < 0 || r0 + nrows_slice > mv.nrows) {
    vx::fail("upload_fitq1_row_slice: [{}, {}) out of nrows={}", r0, r0 + nrows_slice, mv.nrows);
  }
  d.valid = true;
  d.is_fitq2 = mv.is_fitq2;
  d.is_plain8 = mv.is_plain8();
  d.is_exact = mv.is_exact();
  d.exact_dtype = mv.exact_dtype;
  d.code = mv.code;
  d.nrows = nrows_slice;
  d.ncols = mv.ncols;
  d.rot_in = mv.rot_in;
  d.rot_out = mv.rot_out;
  d.a8_block_size = mv.a8_block_size;
  d.unit = mv.unit;
  d.c256 = mv.c256;

  if (d.is_exact) {
    const size_t eb = vx::fitq::exact_dtype_bytes(mv.exact_dtype);
    const size_t row_b = static_cast<size_t>(mv.ncols) * eb;
    d.d_exact_data = tp2_upload_array(mv.exact_data + static_cast<size_t>(r0) * row_b,
                                      static_cast<size_t>(nrows_slice) * row_b);
    return d;
  }

  if (d.is_plain8) {
    const size_t bytes = static_cast<size_t>(nrows_slice) * static_cast<size_t>(mv.ncols);
    d.d_u8 = tp2_upload_array(mv.u8 + static_cast<size_t>(r0) * static_cast<size_t>(mv.ncols), bytes);
    if (d.is_fitq2) {
      d.d_s_row_f32 = tp2_upload_array(mv.eff_s_row_f32() + r0, static_cast<size_t>(nrows_slice));
    } else {
      d.d_s_row = tp2_upload_array(mv.s_row + r0, static_cast<size_t>(nrows_slice));
    }
    if (mv.eff_out_signs() && mv.rot_out > 1) {
      if ((r0 % 32) != 0) vx::fail("upload_fitq1_row_slice(plain8): r0={} not 32-aligned", r0);
      d.d_out_signs = tp2_upload_array(mv.eff_out_signs() + (r0 / 32),
                                       static_cast<size_t>((nrows_slice + 31) / 32));
    }
  } else {
    const size_t st_bytes = fitq::packed_row_slice_streams_bytes(mv, nrows_slice);
    std::vector<uint32_t> h_st(st_bytes / sizeof(uint32_t));
    std::vector<uint32_t> h_os;
    const bool has_os = (mv.rot_out > 1 && mv.eff_out_signs() != nullptr);
    if (has_os) h_os.resize(static_cast<size_t>((nrows_slice + 31) / 32));
    if (d.is_fitq2) {
      std::vector<float> h_sr_f32(static_cast<size_t>(nrows_slice));
      fitq::copy_packed_row_slice(mv, r0, nrows_slice, h_st.data(), nullptr,
                                  has_os ? h_os.data() : nullptr, h_sr_f32.data());
      d.d_s_row_f32 = tp2_upload_array(h_sr_f32.data(), h_sr_f32.size());
    } else {
      std::vector<uint16_t> h_sr(static_cast<size_t>(nrows_slice));
      fitq::copy_packed_row_slice(mv, r0, nrows_slice, h_st.data(), h_sr.data(),
                                  has_os ? h_os.data() : nullptr);
      d.d_s_row = tp2_upload_array(h_sr.data(), h_sr.size());
    }
    d.d_streams = tp2_upload_array(h_st.data(), h_st.size());
    if (has_os) d.d_out_signs = tp2_upload_array(h_os.data(), h_os.size());
  }

  if (mv.sign_in && mv.rot_in > 1) {
    if (shared_sign_in) {
      d.d_sign_in = shared_sign_in;
      d.owns_sign_in = false;
    } else {
      d.d_sign_in = tp2_upload_array(mv.sign_in, static_cast<size_t>((mv.ncols + 31) / 32));
      d.owns_sign_in = true;
    }
  }
  return d;
}

DevTp2Mat upload_fitq1_col_slice(const fitq::Fitq1MatrixView& mv, int c0, int ncols_slice) {
  DevTp2Mat d;
  if (!mv.valid() || ncols_slice <= 0) return d;
  if (c0 < 0 || c0 + ncols_slice > mv.ncols) {
    vx::fail("upload_fitq1_col_slice: [{}, {}) out of ncols={}", c0, c0 + ncols_slice, mv.ncols);
  }
  d.valid = true;
  d.is_fitq2 = mv.is_fitq2;
  d.is_plain8 = mv.is_plain8();
  d.is_exact = mv.is_exact();
  d.exact_dtype = mv.exact_dtype;
  d.code = mv.code;
  d.nrows = mv.nrows;
  d.ncols = ncols_slice;
  d.rot_in = mv.rot_in;
  d.rot_out = mv.rot_out;
  d.a8_block_size = mv.a8_block_size;
  d.unit = mv.unit;
  d.c256 = mv.c256;

  if (d.is_exact) {
    const size_t eb = vx::fitq::exact_dtype_bytes(mv.exact_dtype);
    const size_t src_rb = static_cast<size_t>(mv.ncols) * eb;
    const size_t dst_rb = static_cast<size_t>(ncols_slice) * eb;
    std::vector<uint8_t> h_ex(static_cast<size_t>(mv.nrows) * dst_rb);
    for (int r = 0; r < mv.nrows; ++r) {
      std::memcpy(h_ex.data() + static_cast<size_t>(r) * dst_rb,
                  mv.exact_data + static_cast<size_t>(r) * src_rb + static_cast<size_t>(c0) * eb,
                  dst_rb);
    }
    d.d_exact_data = tp2_upload_array(h_ex.data(), h_ex.size());
    return d;
  }

  if (d.is_plain8) {
    std::vector<uint8_t> h_u8(static_cast<size_t>(mv.nrows) * static_cast<size_t>(ncols_slice));
    for (int r = 0; r < mv.nrows; ++r) {
      std::memcpy(h_u8.data() + static_cast<size_t>(r) * static_cast<size_t>(ncols_slice),
                  mv.u8 + static_cast<size_t>(r) * static_cast<size_t>(mv.ncols) + c0,
                  static_cast<size_t>(ncols_slice));
    }
    d.d_u8 = tp2_upload_array(h_u8.data(), h_u8.size());
    if (d.is_fitq2) {
      d.d_s_row_f32 = tp2_upload_array(mv.eff_s_row_f32(), static_cast<size_t>(mv.nrows));
    } else {
      d.d_s_row = tp2_upload_array(mv.s_row, static_cast<size_t>(mv.nrows));
    }
    if (mv.eff_out_signs() && mv.rot_out > 1) {
      d.d_out_signs = tp2_upload_array(mv.eff_out_signs(), static_cast<size_t>((mv.nrows + 31) / 32));
    }
    if (mv.sign_in && mv.rot_in > 1) {
      if ((c0 % 32) != 0) vx::fail("upload_fitq1_col_slice(plain8): c0={} not 32-aligned", c0);
      d.d_sign_in = tp2_upload_array(mv.sign_in + (c0 / 32), static_cast<size_t>((ncols_slice + 31) / 32));
      d.owns_sign_in = true;
    }
    return d;
  }

  const size_t st_bytes = fitq::packed_col_slice_streams_bytes(mv, ncols_slice);
  std::vector<uint32_t> h_st(st_bytes / sizeof(uint32_t));
  std::vector<uint32_t> h_si;
  const bool has_si = (mv.rot_in > 1 && mv.sign_in != nullptr);
  if (has_si) h_si.resize(static_cast<size_t>((ncols_slice + 31) / 32));
  fitq::copy_packed_col_slice(mv, c0, ncols_slice, h_st.data(), has_si ? h_si.data() : nullptr);
  d.d_streams = tp2_upload_array(h_st.data(), h_st.size());
  if (d.is_fitq2) {
    d.d_s_row_f32 = tp2_upload_array(mv.eff_s_row_f32(), static_cast<size_t>(mv.nrows));
  } else {
    d.d_s_row = tp2_upload_array(mv.s_row, static_cast<size_t>(mv.nrows));
  }
  if (mv.eff_out_signs() && mv.rot_out > 1) {
    d.d_out_signs = tp2_upload_array(mv.eff_out_signs(), static_cast<size_t>((mv.nrows + 31) / 32));
  }
  if (has_si) {
    d.d_sign_in = tp2_upload_array(h_si.data(), h_si.size());
    d.owns_sign_in = true;
  }
  return d;
}

struct PackedSliceSpec {
  const fitq::Fitq1MatrixView* mv = nullptr;
  int r0 = 0;
  int nrows = 0;
  uint8_t kind = 0;  // 0=Q, 1=K, 2=V, 3=Gate
};

DevTp2Mat upload_fused_packed_slices(std::span<const PackedSliceSpec> segs, uint32_t* shared_sign_in) {
  DevTp2Mat d;
  if (segs.empty()) return d;
  const auto& m0 = *segs[0].mv;
  const bool has_os = (m0.rot_out > 1 && m0.eff_out_signs() != nullptr);
  int total_rows = 0;
  size_t total_st_words = 0;
  size_t total_os_words = 0;
  for (const auto& sg : segs) {
    total_rows += sg.nrows;
    total_st_words += fitq::packed_row_slice_streams_bytes(*sg.mv, sg.nrows) / sizeof(uint32_t);
    if (has_os) total_os_words += static_cast<size_t>(sg.nrows / 32);
  }
  std::vector<uint32_t> h_st(total_st_words);
  std::vector<uint32_t> h_os(total_os_words);
  if (m0.is_fitq2) {
    std::vector<float> h_sr_f32(static_cast<size_t>(total_rows));
    const int K_tiles = m0.ncols >> 4;
    const int W = m0.tile_words;
    const int total_nt = total_rows >> 4;
    for (int kt = 0; kt < K_tiles; ++kt) {
      int nt_off = 0;
      for (const auto& sg : segs) {
        const int src_nt_full = sg.mv->nrows >> 4;
        const int rt0 = sg.r0 >> 4;
        const int seg_nt = sg.nrows >> 4;
        const uint32_t* src = sg.mv->eff_streams() + (static_cast<size_t>(kt) * src_nt_full + rt0) * W;
        uint32_t* dst = h_st.data() + (static_cast<size_t>(kt) * total_nt + nt_off) * W;
        std::memcpy(dst, src, static_cast<size_t>(seg_nt) * W * sizeof(uint32_t));
        nt_off += seg_nt;
      }
    }
    size_t sr_off = 0, os_off = 0;
    for (const auto& sg : segs) {
      std::memcpy(h_sr_f32.data() + sr_off, sg.mv->eff_s_row_f32() + sg.r0,
                  static_cast<size_t>(sg.nrows) * sizeof(float));
      sr_off += static_cast<size_t>(sg.nrows);
      if (has_os) {
        const size_t nos = static_cast<size_t>(sg.nrows / 32);
        std::memcpy(h_os.data() + os_off, sg.mv->eff_out_signs() + (sg.r0 / 32), nos * sizeof(uint32_t));
        os_off += nos;
      }
    }
    d.d_s_row_f32 = tp2_upload_array(h_sr_f32.data(), h_sr_f32.size());
  } else {
    std::vector<uint16_t> h_sr(static_cast<size_t>(total_rows));
    size_t st_off = 0, sr_off = 0, os_off = 0;
    for (const auto& sg : segs) {
      const size_t nw = fitq::packed_row_slice_streams_bytes(*sg.mv, sg.nrows) / sizeof(uint32_t);
      fitq::copy_packed_row_slice(*sg.mv, sg.r0, sg.nrows,
                                  h_st.data() + st_off,
                                  h_sr.data() + sr_off,
                                  has_os ? (h_os.data() + os_off) : nullptr);
      st_off += nw;
      sr_off += static_cast<size_t>(sg.nrows);
      if (has_os) os_off += static_cast<size_t>(sg.nrows / 32);
    }
    d.d_s_row = tp2_upload_array(h_sr.data(), h_sr.size());
  }
  d.valid = true;
  d.is_fitq2 = m0.is_fitq2;
  d.code = m0.code;
  d.nrows = total_rows;
  d.ncols = m0.ncols;
  d.rot_in = m0.rot_in;
  d.rot_out = m0.rot_out;
  d.a8_block_size = m0.a8_block_size;
  d.unit = m0.unit;
  d.c256 = m0.c256;
  d.d_streams = tp2_upload_array(h_st.data(), h_st.size());
  if (has_os) d.d_out_signs = tp2_upload_array(h_os.data(), h_os.size());
  if (m0.sign_in && m0.rot_in > 1) {
    if (shared_sign_in) {
      d.d_sign_in = shared_sign_in;
      d.owns_sign_in = false;
    } else {
      d.d_sign_in = tp2_upload_array(m0.sign_in, static_cast<size_t>((m0.ncols + 31) / 32));
      d.owns_sign_in = true;
    }
  }
  return d;
}

struct Tp2LayerShardMeta {
  int n_head_local = 0;
  int n_head_kv_local = 0;
  int q_local = 0;
  int kv_local = 0;
  bool kv_sharded = false;
  bool wo_row_sharded = false;  // true for Muse-Glimmer `wo.rot_in=4096 > q_local=2048` when VRAM tight
  bool wo_replicated = false;   // true when full Wo replicated on both ranks -> cuts 156 -> 104 collectives/step!
  int wo_out_half = 0;          // n_embd / 2 when `wo_row_sharded == true`
  int ffn_r0[2] = {0, 0};
  int ffn_n[2] = {0, 0};
};

bool compute_fitq1_tp2_layer_shards(const fitq::Fitq1DenseWeights& fw,
                                    std::vector<Tp2LayerShardMeta>& out_shards,
                                    std::string* why_not = nullptr) {
  const auto& spec = fw.spec;
  out_shards.clear();
  out_shards.resize(static_cast<size_t>(spec.n_layer));
  if (spec.n_layer <= 0 || spec.n_embd <= 0 || (spec.n_embd % 2) != 0) {
    if (why_not) *why_not = "n_embd must be even";
    return false;
  }
  for (int l = 0; l < spec.n_layer; ++l) {
    const auto& ls = spec.layers[static_cast<size_t>(l)];
    const auto& lw = fw.layers[static_cast<size_t>(l)];
    auto& sm = out_shards[static_cast<size_t>(l)];
    if (ls.n_head < 2 || (ls.n_head % 2) != 0) {
      if (why_not) *why_not = "layer n_head not even";
      return false;
    }
    sm.n_head_local = ls.n_head / 2;
    sm.q_local = sm.n_head_local * ls.head_dim;

    auto row_slice_ok = [](const fitq::Fitq1MatrixView& m, int off, int len) -> bool {
      if (!m.valid()) return true;
      if (m.is_exact()) return true;
      if (m.is_plain8()) return (m.rot_out <= 1) || ((off % m.rot_out) == 0 && (len % m.rot_out) == 0 && (off % 32) == 0);
      return ((off % 16) == 0) && ((len % 16) == 0) &&
             (m.rot_out <= 1 || ((off % m.rot_out) == 0 && (len % m.rot_out) == 0 && (off % 32) == 0));
    };
    auto col_slice_ok = [](const fitq::Fitq1MatrixView& m, int off, int len) -> bool {
      if (!m.valid()) return true;
      if (m.is_exact()) return true;
      if (m.is_plain8()) return (m.rot_in <= 1) || ((off % m.rot_in) == 0 && (len % m.rot_in) == 0 && (off % 32) == 0);
      return ((off % 16) == 0) && ((len % 16) == 0) &&
             (m.rot_in <= 1 || ((off % m.rot_in) == 0 && (len % m.rot_in) == 0 && (off % 32) == 0));
    };

    if (lw.wqkv.valid()) {
      // Fused QKV: check Q slice and KV slices inside wqkv
      if (!row_slice_ok(lw.wqkv, sm.q_local, sm.q_local)) {
        if (why_not) *why_not = "wqkv Q slice misaligned";
        return false;
      }
    } else {
      if (!row_slice_ok(lw.wq, sm.q_local, sm.q_local)) {
        if (why_not) *why_not = "wq slice misaligned";
        return false;
      }
      if (lw.wgate.valid() && !row_slice_ok(lw.wgate, sm.q_local, sm.q_local)) {
        if (why_not) *why_not = "wgate slice misaligned";
        return false;
      }
    }

    const int kv_half = (ls.n_head_kv >= 2 && (ls.n_head_kv % 2) == 0) ? ((ls.n_head_kv / 2) * ls.head_dim) : 0;
    bool kv_ok = (kv_half > 0);
    if (kv_ok) {
      if (lw.wqkv.valid()) {
        kv_ok = row_slice_ok(lw.wqkv, ls.q_dim(), kv_half) &&
                row_slice_ok(lw.wqkv, ls.q_dim() + kv_half, kv_half) &&
                row_slice_ok(lw.wqkv, ls.q_dim() + ls.kv_dim(), kv_half) &&
                row_slice_ok(lw.wqkv, ls.q_dim() + ls.kv_dim() + kv_half, kv_half);
      } else {
        kv_ok = row_slice_ok(lw.wk, kv_half, kv_half) &&
                (!lw.wv.valid() || row_slice_ok(lw.wv, kv_half, kv_half));
      }
    }
    if (!kv_ok && ls.n_head_kv > 1) {
      if (why_not) *why_not = "n_head_kv > 1 cannot be evenly sharded across TP=2 ranks";
      return false;
    }
    sm.kv_sharded = kv_ok;
    sm.n_head_kv_local = kv_ok ? (ls.n_head_kv / 2) : ls.n_head_kv;
    sm.kv_local = sm.n_head_kv_local * ls.head_dim;

    // Decide o_proj sharding: Row-Parallel (col-sharded Wo) vs Row-Sharded Wo (Muse-Glimmer `rot_in=4096`).
    if (col_slice_ok(lw.wo, sm.q_local, sm.q_local)) {
      sm.wo_row_sharded = false;
      sm.wo_out_half = 0;
    } else {
      const int half_d = spec.n_embd / 2;
      if ((sm.q_local % 8) != 0 || (half_d % 8) != 0 || !row_slice_ok(lw.wo, half_d, half_d)) {
        if (why_not) *why_not = "wo neither col-shardable nor row-shardable";
        return false;
      }
      sm.wo_row_sharded = true;
      sm.wo_out_half = half_d;
    }

    // FFN split aligned to `ffn_rot_align` (and 128 when packed & divisible).
    int ffn_align = std::max(16, lw.ffn_rot_align);
    if (lw.ffn_up.is_packed() && (ls.n_ff % std::lcm(128, ffn_align)) == 0) {
      ffn_align = std::lcm(128, ffn_align);
    }
    if ((ls.n_ff % ffn_align) != 0) {
      if (why_not) *why_not = "n_ff not divisible by ffn_rot_align";
      return false;
    }
    const int units = ls.n_ff / ffn_align;
    if (units < 2) {
      if (why_not) *why_not = "n_ff has fewer than 2 rotation-aligned units";
      return false;
    }
    const int u0 = (units + 1) / 2;
    const int u1 = units - u0;
    sm.ffn_r0[0] = 0;
    sm.ffn_n[0] = u0 * ffn_align;
    sm.ffn_r0[1] = sm.ffn_n[0];
    sm.ffn_n[1] = u1 * ffn_align;
    if (!row_slice_ok(lw.ffn_up, sm.ffn_r0[1], sm.ffn_n[1]) ||
        (lw.ffn_gate.valid() && !row_slice_ok(lw.ffn_gate, sm.ffn_r0[1], sm.ffn_n[1])) ||
        !col_slice_ok(lw.ffn_down, sm.ffn_r0[1], sm.ffn_n[1])) {
      if (why_not) *why_not = "ffn slice misaligned";
      return false;
    }
  }
  return true;
}

struct Tp2LayerRuntime {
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
  float* d_bo = nullptr;          // [wo_out_half] if wo_row_sharded, else [n_embd] on Rank 0 only!
  float* d_b_ffn_gate = nullptr;  // [ffn_n]
  float* d_b_ffn_up = nullptr;    // [ffn_n]
  float* d_b_ffn_down = nullptr;  // [n_embd] on Rank 0 only!

  float* d_rope_inv_freq_short = nullptr;
  float* d_rope_inv_freq_long = nullptr;
  float rope_mscale_short = 1.0f;
  float rope_mscale_long = 1.0f;

  // Sharded Attention Weights
  uint32_t* d_sign_in_qkv = nullptr;
  bool qkvg_share_rot = false;
  DevTp2Mat wq, wk, wv, wqkvg, wgate, wo;
  int qkvg_nseg = 0;
  int qkvg_end_row[4] = {0, 0, 0, 0};
  int qkvg_ldy[4] = {0, 0, 0, 0};
  uint8_t qkvg_seg_kind[4] = {0, 0, 0, 0};

  const DevTp2Mat* shared_attn_in_mat(bool k_eq_v, bool has_attn_gate) const {
    if (wqkvg.valid) return &wqkvg;
    if (wq.valid && qkvg_share_rot && !wq.is_exact &&
        (!wk.valid || !wk.is_exact) &&
        (k_eq_v || !wv.valid || !wv.is_exact) &&
        (!has_attn_gate || !wgate.valid || !wgate.is_exact)) {
      return &wq;
    }
    return nullptr;
  }

  // Sharded KV Cache (1/2 size when kv_sharded == true!)
  int swa_ring_cap = 0;
  int kv_cap_tokens = 0;
  void* d_k_cache = nullptr;
  void* d_v_cache = nullptr;
  __half* d_k_scale = nullptr;
  __half* d_v_scale = nullptr;

  // Sharded FFN Weights (fused `[gate_shard; up_shard]` when packed-compatible + col-sharded `down_shard`)
  int n_ff_local = 0;
  bool gu_fused_ok = false;
  bool gu_share_rot = false;
  uint32_t* d_ffn_gate_sign_in = nullptr;
  uint32_t* d_ffn_up_sign_in = nullptr;
  int ffn_gate_rot_in = 1;
  int ffn_up_rot_in = 1;
  DevTp2Mat ffn_gu_fused;
  DevTp2Mat ffn_gate;
  DevTp2Mat ffn_up;
  DevTp2Mat ffn_down;
};

struct Tp2RankState {
  int rank = 0;
  int dev = 0;
  int v0 = 0;
  int v_local = 0;

  cudaStream_t compute_stream = nullptr;
  cudaStream_t comm_rx_stream = nullptr;
  cudaEvent_t ev_embd_copied = nullptr;
  bool embd_pin_pending = false;
  cudaEvent_t ev_comm_fork = nullptr;
  cudaEvent_t ev_comm_join = nullptr;

  // Collective state (Bounded-CTA P2P inbox + 4-slot P2P DMA / Host-DMA + device epoch + timeout flag)
  uint8_t* d_p2p_inbox = nullptr;
  uint8_t* d_p2p_rx[kern::tp2::kLl128RingSlots] = {};
  kern::tp2::Ll128Flag* d_p2p_flags = nullptr;
  uint32_t* d_epoch = nullptr;
  uint32_t* d_timeout_flag = nullptr;
  uint32_t* h_timeout_pin = nullptr;
  uint8_t* d_dma_tx = nullptr;
  uint8_t* d_dma_rx = nullptr;

  // Weights
  float* d_output_norm = nullptr;
  float* d_output_norm_bias = nullptr;
  DevTp2Mat head_full;   // Only allocated on Rank 0 when `keep_full_head_on_rank0_ == true`
  DevTp2Mat head_shard;  // `[v0 .. v0 + v_local)` (borrows `head_full` pointers on Rank 0 when full head kept!)
  std::vector<Tp2LayerRuntime> layers;
  Tp2KvCommitDesc* d_kv_commit_descs = nullptr;

  // Paged KV device block tables
  int32_t* d_block_tables_glob = nullptr;
  int32_t* d_block_tables_swa = nullptr;
  int32_t* h_bt_glob_pin = nullptr;
  int32_t* h_bt_swa_pin = nullptr;

  // FP4-KV staging
  __half* d_kv_f16_k_tmp = nullptr;
  __half* d_kv_f16_v_tmp = nullptr;
  int32_t* d_seq_linear_slots = nullptr;

  // Activations & Scratch
  float* d_x = nullptr;
  float* d_x_norm = nullptr;
  float* d_q = nullptr;
  float* d_k_raw = nullptr;
  float* d_v_raw = nullptr;
  float* d_attn_gate = nullptr;
  float* d_attn_out = nullptr;   // [max_batch, max_q_local]
  float* d_attn_full = nullptr;  // [max_batch, max_q_full] (used for row-sharded Wo AllGather!)
  float* d_wo_local = nullptr;   // [max_batch, max(n_embd/2, n_embd)]
  float* d_proj_tmp = nullptr;   // [max_batch, n_embd]
  float* d_gate_buf = nullptr;   // [max_batch, max_n_ff_local]
  float* d_up_buf = nullptr;     // [max_batch, max_n_ff_local]
  float* d_ffn_partial = nullptr;  // [max_batch, n_embd]
  float* d_ffn_accum = nullptr;    // [max_batch, n_embd]
  float* d_embd_pool = nullptr;

  int8_t* d_act_i8 = nullptr;
  float* d_act_scale = nullptr;
  int32_t* d_act_sum = nullptr;
  float* d_act_wsum = nullptr;
  float* d_rot_f32_tmp = nullptr;
  int8_t* d_ffn_in_i8 = nullptr;
  float* d_ffn_in_scale = nullptr;
  int32_t* d_ffn_in_sum = nullptr;
  float* d_ffn_in_wsum = nullptr;
  float* d_ffn_in_rot_f32 = nullptr;

  // Logits & LM Head argmax/sampler scratch (sharded `v_local`!)
  float* d_logits = nullptr;
  int32_t* d_argmax = nullptr;
  float* d_lm_max_val = nullptr;
  float* d_lm_blk_val = nullptr;
  int32_t* d_lm_blk_idx = nullptr;
  float* d_argmax_pval = nullptr;
  int32_t* d_argmax_pidx = nullptr;
  float* d_top20_s1_val = nullptr;
  int32_t* d_top20_s1_idx = nullptr;
  float* d_top20_val = nullptr;
  int32_t* d_top20_idx = nullptr;
  kern::gpu::GpuSpecSamplerState gpu_sampler{};

  // Step metadata (GPU + pinned host)
  int32_t* d_positions = nullptr;
  int32_t* d_slots_swa = nullptr;
  int32_t* d_slots_glob = nullptr;
  uint32_t* d_tree_mask = nullptr;
  int32_t* d_vision_block_id = nullptr;
  std::vector<int32_t> h_vision_block_id;
  Tp2StepMeta* d_step_meta = nullptr;
  Tp2StepMeta* h_step_meta_pin = nullptr;
  int32_t* h_positions_pin = nullptr;
  int32_t* h_slots_swa_pin = nullptr;
  int32_t* h_slots_glob_pin = nullptr;
  uint32_t* h_tree_mask_pin = nullptr;
  int h_meta_pin_cap = 0;

  // Batch metadata
  kern::gpu::BatchSeqDesc* d_batch_seqs_swa = nullptr;
  kern::gpu::BatchSeqDesc* d_batch_seqs_glob = nullptr;
  kern::gpu::BatchSeqDesc* h_batch_seqs_swa_pin = nullptr;
  kern::gpu::BatchSeqDesc* h_batch_seqs_glob_pin = nullptr;
  int32_t* d_tok_seq_id = nullptr;
  int32_t* h_tok_seq_id_pin = nullptr;
  int32_t* d_gather_rows = nullptr;
  int32_t* h_gather_rows_pin = nullptr;
  int32_t* d_commit_src_swa = nullptr;
  int32_t* d_commit_dst_swa = nullptr;
  int32_t* d_commit_src_glob = nullptr;
  int32_t* d_commit_dst_glob = nullptr;
  int32_t* h_commit_src_swa_pin = nullptr;
  int32_t* h_commit_dst_swa_pin = nullptr;
  int32_t* h_commit_src_glob_pin = nullptr;
  int32_t* h_commit_dst_glob_pin = nullptr;

  // Pinned host argmax / maxval / top20 / embed staging
  int32_t* h_argmax_pin = nullptr;
  float* h_lm_max_val_pin = nullptr;
  float* h_top20_val_pin = nullptr;
  int32_t* h_top20_idx_pin = nullptr;

  // DFlash taps (BF16)
  uint16_t* d_tap_bf16 = nullptr;
  size_t d_tap_alloc_bytes = 0;

  // Profiling events
  cudaEvent_t prof_ev0 = nullptr;
  cudaEvent_t prof_ev1 = nullptr;
};

struct Tp2BatchRunArgs {
  int n_seqs = 0;
  int max_seq_toks = 0;
  int max_prefix_len = 0;
  int bt_stride = 0;
};

struct Tp2LastBatchRec {
  int slot_id = 0;
  int tok_offset = 0;
  int tok_count = 0;
  std::vector<int32_t> slots_swa;
  std::vector<int32_t> slots_glob;
};

class Fitq1Tp2Backend final : public EngineBackend {
 public:
  Fitq1Tp2Backend(const fitq::Fitq1DenseWeights& fw,
                  const plan::SplitPlan& sp,
                  const EngineConfig& c)
      : spec_(fw.spec),
        plan_(sp),
        cfg_(c),
        is_fitq2_(fw.is_fitq2),
        a8_block_size_(fw.a8_block_size),
        fitq_file_(fw.file),
        fitq2_file_(fw.file_v2),
        embed_rec_(fw.embed_rec),
        embed_rec_v2_(fw.embed_rec_v2) {
    if (cfg_.devices.size() != 2) {
      vx::fail("Fitq1Tp2Backend: requires exactly 2 devices (got {})", cfg_.devices.size());
    }
    if (cfg_.engram_adapter != nullptr) {
      vx::fail("Fitq1Tp2Backend: --engram-adapter (.vxeg) is currently supported on GGUF models only");
    }
    try {
      init(fw);
    } catch (...) {
      cleanup();
      throw;
    }
  }

  ~Fitq1Tp2Backend() override { cleanup(); }

  void reset_kv() override {
    for (int s = 0; s < max_slots_; ++s) reset_slot_kv(s);
    seq_len_ = 0;
    max_seq_since_reset_ = 0;
  }

  void truncate_kv(int new_seq_len) override { truncate_slot_kv(0, new_seq_len); }
  bool can_reuse_kv_prefix(int prefix_len) const override { return can_reuse_slot_kv_prefix(0, prefix_len); }
  int seq_len() const override { return seq_len_; }
  int max_slots() const override { return max_slots_; }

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
    }
  }

  void truncate_slot_kv(int slot_id, int new_seq_len) override {
    validate_slot(slot_id);
    const int cur = slot_seq_len_[static_cast<size_t>(slot_id)];
    const int clamped = std::clamp(new_seq_len, 0, cur);
    slot_seq_len_[static_cast<size_t>(slot_id)] = clamped;
    if (clamped == 0) slot_max_seq_[static_cast<size_t>(slot_id)] = 0;
    if (use_paged_kv_) {
      paged_glob_.truncate_slot(slot_id, clamped);
      if (has_swa_layers_) paged_swa_.truncate_slot(slot_id, clamped);
      upload_slot_block_table_both(slot_id);
    }
    if (slot_id == 0) {
      seq_len_ = clamped;
      if (clamped == 0) max_seq_since_reset_ = 0;
    }
  }

  bool can_reuse_slot_kv_prefix(int slot_id, int prefix_len) const override {
    validate_slot(slot_id);
    if (use_paged_kv_) return false;
    const int sl = slot_seq_len_[static_cast<size_t>(slot_id)];
    const int msl = slot_max_seq_[static_cast<size_t>(slot_id)];
    if (prefix_len <= 0 || prefix_len > sl || prefix_len >= cfg_.max_context) return false;
    for (int l = 0; l < spec_.n_layer; ++l) {
      const auto& ls = spec_.layers[static_cast<size_t>(l)];
      if (!ls.is_sliding) continue;
      const int swa_cap = ranks_[0].layers[static_cast<size_t>(l)].swa_ring_cap;
      const int overwritten_end = std::max(0, msl - swa_cap);
      const int oldest_needed = std::max(0, prefix_len - ls.sliding_window + 1);
      if (overwritten_end > oldest_needed) return false;
    }
    return true;
  }

  int slot_seq_len(int slot_id) const override {
    validate_slot(slot_id);
    return slot_seq_len_[static_cast<size_t>(slot_id)];
  }
  int max_logit_rows() const override { return logit_row_cap_; }
  int max_eval_batch_tokens() const override { return std::min(kMaxBatchTokens, max_batch_); }
  int device() const override { return ranks_[0].dev; }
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
  const model::DenseModelSpec& spec() const override { return spec_; }
  const plan::SplitPlan& split_plan() const override { return plan_; }
  const EngineStats& stats() const override { return stats_; }
  int max_batch_tokens() const override { return max_batch_; }
  bool supports_batched_prefill() const override { return true; }

  int tp_world() const override { return 2; }
  int tp_device(int rank) const override { return ranks_[rank & 1].dev; }
  bool tp_p2p_active() const override { return use_p2p_; }
  std::string tp_link_label() const override { return link_label_; }
  DualRankExecutor* tp2_executor() const override { return exec_.get(); }
  const uint16_t* tap_buffer_bf16() const override { return ranks_[0].d_tap_bf16; }
  const uint16_t* tap_buffer_bf16_rank(int rank) const override { return ranks_[rank & 1].d_tap_bf16; }
  int tap_concat_dim() const override { return static_cast<int>(tap_layer_ids_.size()) * spec_.n_embd; }
  bool supports_dflash() const override {
    return ranks_[0].head_full.valid && ranks_[0].head_full.nrows == spec_.n_vocab;
  }

  SharedHeadView shared_output_head() const override {
    const DevTp2Mat& h = keep_full_head_on_rank0_ ? ranks_[0].head_full : ranks_[0].head_shard;
    return make_head_view(h);
  }

  SharedHeadView shared_output_head_rank(int rank) const override {
    const auto& rs = ranks_[rank & 1];
    const DevTp2Mat& h = rs.head_full.valid ? rs.head_full : rs.head_shard;
    return make_head_view(h);
  }

  SharedHeadView shared_output_head_shard(int rank, int* out_v0 = nullptr) const override {
    const auto& rs = ranks_[rank & 1];
    if (out_v0) *out_v0 = rs.v0;
    return make_head_view(rs.head_shard);
  }

  void dequant_token_embedding(int32_t token_id, float* out_f32, float scale) const override {
    if (token_id < 0 || token_id >= spec_.n_vocab) {
      vx::fail("Fitq1Tp2Backend::dequant_token_embedding: token_id {} out of [0, {})", token_id, spec_.n_vocab);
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

  int prepare_slot_prefix(int slot_id, std::span<const int32_t> prompt_tokens, bool allow_prefix_share) override {
    validate_slot(slot_id);
    if (!use_paged_kv_) {
      reset_slot_kv(slot_id);
      return 0;
    }
    int shared_g = 0;
    if (!paged_glob_.prepare_slot_for_prompt(slot_id, prompt_tokens, shared_g, allow_prefix_share)) {
      vx::fail("Fitq1Tp2Backend::prepare_slot_prefix: paged global KV pool exhausted for slot {}", slot_id);
    }
    int shared = shared_g;
    if (has_swa_layers_) {
      int shared_s = 0;
      if (!paged_swa_.prepare_slot_for_prompt(
              slot_id, prompt_tokens, shared_s, allow_prefix_share && (shared_g > 0),
              shared_g, uniform_swa_win_)) {
        paged_glob_.release_slot(slot_id);
        vx::fail("Fitq1Tp2Backend::prepare_slot_prefix: paged SWA KV pool exhausted for slot {}", slot_id);
      }
      if (shared_s < shared_g) {
        if (!paged_glob_.prepare_slot_for_prompt(
                slot_id, prompt_tokens, shared_g, shared_s > 0, shared_s)) {
          paged_swa_.release_slot(slot_id);
          vx::fail("Fitq1Tp2Backend::prepare_slot_prefix: paged global KV pool exhausted for slot {}", slot_id);
        }
        if (shared_g != shared_s) {
          if (!paged_glob_.prepare_slot_for_prompt(slot_id, prompt_tokens, shared_g, false) ||
              !paged_swa_.prepare_slot_for_prompt(slot_id, prompt_tokens, shared_s, false)) {
            paged_glob_.release_slot(slot_id);
            paged_swa_.release_slot(slot_id);
            vx::fail("Fitq1Tp2Backend::prepare_slot_prefix: paged KV pool exhausted on fallback for slot {}", slot_id);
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
    upload_slot_block_table_both(slot_id);
    return shared;
  }

  void commit_slot_prefix_tokens(int slot_id, std::span<const int32_t> tokens, bool cacheable) override {
    validate_slot(slot_id);
    if (!use_paged_kv_) return;
    paged_glob_.commit_tokens(slot_id, tokens, cacheable);
    if (has_swa_layers_) paged_swa_.commit_tokens(slot_id, tokens, cacheable);
  }

  void release_slot_kv(int slot_id) override { reset_slot_kv(slot_id); }
  void prefetch_layer0_dma() override {}

  void configure_target_taps(std::span<const int32_t> layer_ids,
                             PrefillTapCallback on_prefill_chunk,
                             int min_prefill_tap_pos = 0) override {
    const bool same = (layer_ids.size() == tap_layer_ids_.size()) &&
                      std::equal(layer_ids.begin(), layer_ids.end(), tap_layer_ids_.begin());
    on_prefill_tap_chunk_ = std::move(on_prefill_chunk);
    on_slot_prefill_tap_chunk_ = nullptr;
    prefill_tap_min_pos_ = std::max(0, min_prefill_tap_pos);
    prefill_tap_min_pos_per_slot_.assign(static_cast<size_t>(max_slots_), prefill_tap_min_pos_);
    if (same && (layer_ids.empty() || ranks_[0].d_tap_bf16 != nullptr)) return;
    invalidate_cuda_graphs();
    tap_layer_ids_.assign(layer_ids.begin(), layer_ids.end());
    if (tap_layer_ids_.empty()) return;
    for (int32_t lid : tap_layer_ids_) {
      if (lid < 0 || lid >= spec_.n_layer) {
        vx::fail("Fitq1Tp2Backend::configure_target_taps: layer_id {} out of [0, {})", lid, spec_.n_layer);
      }
    }
    const size_t need = static_cast<size_t>(max_batch_) * tap_layer_ids_.size() *
                        static_cast<size_t>(spec_.n_embd) * sizeof(uint16_t);
    exec_->run_both([&](int r) {
      auto& rs = ranks_[r];
      if (need > rs.d_tap_alloc_bytes) {
        if (rs.d_tap_bf16) AXD_TP2_CK(cudaFree(rs.d_tap_bf16));
        rs.d_tap_bf16 = nullptr;
        AXD_TP2_CK(cudaMalloc(&rs.d_tap_bf16, need));
        rs.d_tap_alloc_bytes = need;
      }
    });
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

  void extract_embedding(std::span<const int32_t> tokens,
                         float* out_embd,
                         bool mean_pool,
                         bool l2_normalize) override {
    if (tokens.empty() || !out_embd) vx::fail("Fitq1Tp2Backend::extract_embedding: invalid args");
    if (static_cast<int>(tokens.size()) > cfg_.max_context) {
      vx::fail("Fitq1Tp2Backend::extract_embedding: tokens {} > max_context {}", tokens.size(), cfg_.max_context);
    }
    reset_slot_kv(0);
    if (use_paged_kv_) (void)prepare_slot_prefix(0, tokens, false);
    AXD_TP2_CK(cudaSetDevice(ranks_[0].dev));
    AXD_TP2_CK(cudaMemsetAsync(ranks_[0].d_embd_pool, 0, static_cast<size_t>(spec_.n_embd) * sizeof(float),
                               ranks_[0].compute_stream));
    const size_t total = tokens.size();
    const size_t pf_cap = static_cast<size_t>(max_batch_);
    int cur_seq = 0;
    for (size_t off = 0; off < total; off += pf_cap) {
      const int chunk = static_cast<int>(std::min<size_t>(pf_cap, total - off));
      const bool is_last = (off + static_cast<size_t>(chunk) == total);
      std::vector<int32_t> pos(static_cast<size_t>(chunk));
      std::vector<int32_t> sl_swa, sl_glob;
      if (use_paged_kv_) {
        if (!paged_glob_.ensure_capacity(0, cur_seq + chunk)) vx::fail("extract_embedding: paged pool exhausted");
        if (has_swa_layers_ && !paged_swa_.ensure_capacity(0, cur_seq + chunk)) vx::fail("extract_embedding: paged SWA exhausted");
        upload_slot_block_table_both(0);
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
      forward_tp2(tokens.data() + off, chunk, cur_seq, pos.data(),
                  sl_swa.empty() ? nullptr : sl_swa.data(),
                  sl_glob.empty() ? nullptr : sl_glob.data(),
                  nullptr, /*is_prefill_chunk=*/(chunk > 16),
                  /*last_token_logits_only=*/true, /*need_host_logits=*/false,
                  /*want_top20=*/false, /*skip_lm_head=*/true, {}, false, nullptr,
                  use_paged_kv_ ? 0 : -1);
      if (mean_pool || is_last) {
        AXD_TP2_CK(cudaSetDevice(ranks_[0].dev));
        apply_norm(ranks_[0], ranks_[0].d_x, ranks_[0].d_output_norm, ranks_[0].d_output_norm_bias,
                   chunk, ranks_[0].d_x_norm);
        kern::gpu::k_pool_embedding_rows<<<(spec_.n_embd + 255) / 256, 256, 0, ranks_[0].compute_stream>>>(
            ranks_[0].d_x_norm, chunk, spec_.n_embd, mean_pool, ranks_[0].d_embd_pool);
      }
      if (!is_last) sync_both_streams("extract_embedding");
      cur_seq += chunk;
    }
    sync_both_streams("extract_embedding");
    AXD_TP2_CK(cudaSetDevice(ranks_[0].dev));
    AXD_TP2_CK(cudaMemcpy(out_embd, ranks_[0].d_embd_pool, static_cast<size_t>(spec_.n_embd) * sizeof(float),
                          cudaMemcpyDeviceToHost));
    reset_slot_kv(0);
    if (mean_pool) {
      const float inv = 1.0f / static_cast<float>(total);
      for (int i = 0; i < spec_.n_embd; ++i) out_embd[i] *= inv;
    }
    if (l2_normalize) {
      double sq = 0.0;
      for (int i = 0; i < spec_.n_embd; ++i) sq += static_cast<double>(out_embd[i]) * out_embd[i];
      if (sq > 1e-24) {
        const float inv = static_cast<float>(1.0 / std::sqrt(sq));
        for (int i = 0; i < spec_.n_embd; ++i) out_embd[i] *= inv;
      }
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
    if (prompt_tokens.empty()) vx::fail("Fitq1Tp2Backend::prefill_slot: empty prompt");
    int& cur_seq = slot_seq_len_[static_cast<size_t>(slot_id)];
    int& cur_max_seq = slot_max_seq_[static_cast<size_t>(slot_id)];
    if (static_cast<int64_t>(cur_seq) + static_cast<int64_t>(prompt_tokens.size()) >
        static_cast<int64_t>(cfg_.max_context)) {
      vx::fail("Fitq1Tp2Backend::prefill_slot: prompt {} + seq_len {} > max_context {}",
               prompt_tokens.size(), cur_seq, cfg_.max_context);
    }
    const size_t pf_cap = static_cast<size_t>(max_batch_);
    validate_prefill_mm_spans(spec_.family, spec_.n_embd, prompt_tokens.size(), pf_cap, mm_spans);
    struct ActiveSlotGuard { int& t; int prev; ~ActiveSlotGuard() { t = prev; } } sg{active_prefill_slot_, active_prefill_slot_};
    active_prefill_slot_ = slot_id;

    const auto t0 = std::chrono::steady_clock::now();
    int32_t next_tok = 0;
    const size_t total = prompt_tokens.size();
    std::vector<MultimodalEmbedSpan> chunk_spans;
    for (size_t off = 0; off < total; ) {
      const size_t chunk_sz = plan_prefill_chunk_size(
          spec_.family, off, total, cur_seq, pf_cap, false, mm_spans);
      const int chunk = static_cast<int>(chunk_sz);
      const bool is_last = (off + chunk_sz == total);
      std::vector<int32_t> pos(static_cast<size_t>(chunk));
      std::vector<int32_t> sl_swa, sl_glob;
      if (use_paged_kv_) {
        std::vector<std::pair<int32_t, int32_t>> cow_glob, cow_swa;
        if (!paged_glob_.prepare_write_range(slot_id, cur_seq, chunk, cow_glob)) {
          vx::fail("Fitq1Tp2Backend::prefill_slot: paged global KV pool exhausted");
        }
        if (has_swa_layers_ && !paged_swa_.prepare_write_range(slot_id, cur_seq, chunk, cow_swa)) {
          vx::fail("Fitq1Tp2Backend::prefill_slot: paged SWA KV pool exhausted");
        }
        exec_paged_cow_copies_both(cow_swa, cow_glob);
        upload_slot_block_table_both(slot_id);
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
      forward_tp2(prompt_tokens.data() + off, chunk, cur_seq,
                  pos.data(),
                  sl_swa.empty() ? nullptr : sl_swa.data(),
                  sl_glob.empty() ? nullptr : sl_glob.data(),
                  nullptr,
                  /*is_prefill_chunk=*/(chunk > 16),
                  /*last_token_logits_only=*/true,
                  /*need_host_logits=*/(is_last && last_logits_out != nullptr),
                  /*want_top20=*/false,
                  /*skip_lm_head=*/(!is_last),
                  chunk_spans,
                  /*keep_device_logits=*/(is_last && keep_device_logits),
                  nullptr,
                  use_paged_kv_ ? slot_id : -1);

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
      if ((on_slot_prefill_tap_chunk_ || on_prefill_tap_chunk_) && ranks_[0].d_tap_bf16 != nullptr &&
          (min_tap_pos <= 0 || (chunk_start_pos + chunk > min_tap_pos))) {
        sync_both_streams();
        const size_t tap_row_elems = tap_layer_ids_.size() * static_cast<size_t>(spec_.n_embd);
        const int start_sub = (min_tap_pos > chunk_start_pos) ? (min_tap_pos - chunk_start_pos) : 0;
        for (int sub = start_sub; sub < chunk; sub += kPrefillChunkSize) {
          const int n_sub = std::min(kPrefillChunkSize, chunk - sub);
          const uint16_t* tap_ptr = ranks_[0].d_tap_bf16 + static_cast<size_t>(sub) * tap_row_elems;
          if (on_slot_prefill_tap_chunk_) {
            on_slot_prefill_tap_chunk_(slot_id, tap_ptr, chunk_start_pos + sub, n_sub);
          } else {
            on_prefill_tap_chunk_(tap_ptr, chunk_start_pos + sub, n_sub);
          }
        }
      }
      if (is_last) {
        collect_merged_argmax(1, &next_tok);
        if (last_logits_out) copy_logit_row(0, last_logits_out);
      } else {
        sync_both_streams();
      }
      off += chunk_sz;
    }
    sync_both_streams();
    const auto t1 = std::chrono::steady_clock::now();
    stats_.prefill_tokens += total;
    stats_.prefill_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return next_tok;
  }

  int prefill_batch(std::span<const BatchPrefillSlice> slices,
                    int32_t* argmax_out,
                    bool keep_device_logits) override {
    if (slices.empty()) return 0;
    if (slices.size() == 1 || max_slots_ <= 1) {
      int n_fin = 0;
      for (size_t i = 0; i < slices.size(); ++i) {
        const auto& sl = slices[i];
        const int32_t tok = prefill_slot(sl.slot_id, sl.tokens, nullptr, {},
                                         keep_device_logits && sl.compute_logits);
        if (argmax_out) argmax_out[i] = sl.compute_logits ? tok : 0;
        if (sl.compute_logits) ++n_fin;
      }
      return n_fin;
    }

    const int n_seqs = static_cast<int>(slices.size());
    if (n_seqs > max_slots_) vx::fail("Fitq1Tp2Backend::prefill_batch: n_seqs={} > max_slots={}", n_seqs, max_slots_);

    int total_m = 0, max_seq_toks = 0, max_prefix_len = 0, n_finished = 0;
    uint8_t used_slots[kMaxBatchSlots] = {};
    for (int s = 0; s < n_seqs; ++s) {
      const auto& sl = slices[static_cast<size_t>(s)];
      validate_slot(sl.slot_id);
      if (used_slots[static_cast<size_t>(sl.slot_id)] != 0u) vx::fail("prefill_batch: duplicate slot_id {}", sl.slot_id);
      used_slots[static_cast<size_t>(sl.slot_id)] = 1u;
      const int mc = static_cast<int>(sl.tokens.size());
      if (mc <= 0) vx::fail("prefill_batch: empty slice for slot {}", sl.slot_id);
      const int cur_seq = slot_seq_len_[static_cast<size_t>(sl.slot_id)];
      if (static_cast<int64_t>(cur_seq) + mc > static_cast<int64_t>(cfg_.max_context)) {
        vx::fail("prefill_batch: slot {} seq_len {} + chunk {} > max_context {}", sl.slot_id, cur_seq, mc, cfg_.max_context);
      }
      total_m += mc;
      max_seq_toks = std::max(max_seq_toks, mc);
      max_prefix_len = std::max(max_prefix_len, cur_seq);
      if (sl.compute_logits) ++n_finished;
    }
    if (total_m > max_batch_) vx::fail("prefill_batch: total tokens {} > max_batch {}", total_m, max_batch_);
    if (keep_device_logits && n_finished > logit_row_cap_) {
      vx::fail("prefill_batch: n_finished {} > logit_row_cap {}", n_finished, logit_row_cap_);
    }

    const auto t0 = std::chrono::steady_clock::now();
    wait_embd_pins();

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
        if (!paged_glob_.prepare_write_range(sid, cur_seq, mc, cow_glob)) vx::fail("prefill_batch: paged global KV exhausted");
        if (has_swa_layers_ && !paged_swa_.prepare_write_range(sid, cur_seq, mc, cow_swa)) vx::fail("prefill_batch: paged SWA KV exhausted");
        exec_paged_cow_copies_both(cow_swa, cow_glob);
        upload_slot_block_table_both(sid);
      }
      const int base_swa = use_paged_kv_ ? sid : (sid * swa_stride);
      const int base_glob = use_paged_kv_ ? sid : (sid * glob_stride);
      for (int r = 0; r < 2; ++r) {
        ranks_[r].h_batch_seqs_swa_pin[s] = kern::gpu::BatchSeqDesc{cur_off, mc, base_swa, cur_seq};
        ranks_[r].h_batch_seqs_glob_pin[s] = kern::gpu::BatchSeqDesc{cur_off, mc, base_glob, cur_seq};
      }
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
        ranks_[0].h_tok_seq_id_pin[gi] = s;
        ranks_[1].h_tok_seq_id_pin[gi] = s;
      }
      if (sl.compute_logits) {
        const int g_row = cur_off + mc - 1;
        ranks_[0].h_gather_rows_pin[static_cast<int>(finished_slice_idx.size())] = g_row;
        ranks_[1].h_gather_rows_pin[static_cast<int>(finished_slice_idx.size())] = g_row;
        finished_slice_idx.push_back(s);
      }
      cur_off += mc;
    }

    exec_->run_both([&](int r) {
      auto& rs = ranks_[r];
      AXD_TP2_CK(cudaMemcpyAsync(rs.d_batch_seqs_swa, rs.h_batch_seqs_swa_pin,
                                 static_cast<size_t>(n_seqs) * sizeof(kern::gpu::BatchSeqDesc),
                                 cudaMemcpyHostToDevice, rs.compute_stream));
      AXD_TP2_CK(cudaMemcpyAsync(rs.d_batch_seqs_glob, rs.h_batch_seqs_glob_pin,
                                 static_cast<size_t>(n_seqs) * sizeof(kern::gpu::BatchSeqDesc),
                                 cudaMemcpyHostToDevice, rs.compute_stream));
      AXD_TP2_CK(cudaMemcpyAsync(rs.d_tok_seq_id, rs.h_tok_seq_id_pin,
                                 static_cast<size_t>(total_m) * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, rs.compute_stream));
    });

    Tp2BatchRunArgs bargs{};
    bargs.n_seqs = n_seqs;
    bargs.max_seq_toks = max_seq_toks;
    bargs.max_prefix_len = max_prefix_len;
    bargs.bt_stride = use_paged_kv_ ? bt_stride_ : 0;

    forward_tp2(flat_tokens.data(), total_m, max_prefix_len,
                flat_pos.data(), flat_slots_swa.data(), flat_slots_glob.data(),
                nullptr, /*is_prefill_chunk=*/(total_m > 16), /*last_token_logits_only=*/false,
                /*need_host_logits=*/false, /*want_top20=*/false, /*skip_lm_head=*/true,
                {}, false, &bargs, -1);

    if (n_finished > 0) {
      last_logits_scaled_ = false;
      exec_->run_both([&](int r) {
        auto& rs = ranks_[r];
        AXD_TP2_CK(cudaMemcpyAsync(rs.d_gather_rows, rs.h_gather_rows_pin,
                                   static_cast<size_t>(n_finished) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, rs.compute_stream));
        const int g_elems = n_finished * spec_.n_embd;
        k_tp2_gather_rows_f32<<<(g_elems + 255) / 256, 256, 0, rs.compute_stream>>>(
            rs.d_x, rs.d_gather_rows, n_finished, spec_.n_embd, rs.d_proj_tmp);
        run_lm_head_rank(rs, rs.d_proj_tmp, n_finished, false, false, keep_device_logits);
      });
      std::vector<int32_t> merged(static_cast<size_t>(n_finished), 0);
      collect_merged_argmax(n_finished, merged.data());
      if (argmax_out) {
        for (int s = 0; s < n_seqs; ++s) argmax_out[s] = 0;
        for (int k = 0; k < n_finished; ++k) argmax_out[finished_slice_idx[static_cast<size_t>(k)]] = merged[static_cast<size_t>(k)];
      }
    } else {
      sync_both_streams();
      if (argmax_out) {
        for (int s = 0; s < n_seqs; ++s) argmax_out[s] = 0;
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
    if (seq_len_ >= cfg_.max_context) {
      vx::fail("Fitq1Tp2Backend::decode_one: seq_len {} reached max_context {}", seq_len_, cfg_.max_context);
    }
    if (use_paged_kv_) {
      BatchSeqWindow w;
      w.slot_id = 0;
      w.tokens = {token_id};
      int32_t next_tok = 0;
      evaluate_batch_impl(std::span<const BatchSeqWindow>(&w, 1), &next_tok,
                          keep_device_logits || (logits_out != nullptr), nullptr);
      if (logits_out) copy_logit_row(0, logits_out);
      BatchSlotCommit c{0, {0}};
      commit_batch_paths(std::span<const BatchSlotCommit>(&c, 1));
      return next_tok;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const int32_t pos = seq_len_;
    forward_tp2(&token_id, 1, seq_len_, &pos, nullptr, nullptr, nullptr,
                /*is_prefill_chunk=*/false, /*last_token_logits_only=*/false,
                /*need_host_logits=*/(logits_out != nullptr),
                /*want_top20=*/false, /*skip_lm_head=*/false, {}, keep_device_logits, nullptr, -1);
    int32_t next_tok = 0;
    collect_merged_argmax(1, &next_tok);
    if (logits_out) copy_logit_row(0, logits_out);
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
    const int M = static_cast<int>(tree.tokens.size());
    if (M <= 0 || M > kMaxSpecWindow) vx::fail("Fitq1Tp2Backend::evaluate_tree: M={} invalid", M);
    if (static_cast<int>(tree.parent.size()) != M) vx::fail("evaluate_tree: parent.size() != tokens.size()");
    if (seq_len_ >= cfg_.max_context) vx::fail("evaluate_tree: seq_len reached max_context");
    if (static_cast<int64_t>(seq_len_) + M > static_cast<int64_t>(cfg_.max_context) + kMaxSpecWindow) {
      vx::fail("evaluate_tree: seq_len + M exceeds KV buffer");
    }
    if (use_paged_kv_) {
      BatchSeqWindow w;
      w.slot_id = 0;
      w.tokens = tree.tokens;
      w.parent = tree.parent;
      evaluate_batch_impl(std::span<const BatchSeqWindow>(&w, 1), argmax_per_node,
                          keep_device_logits || (logits_out != nullptr), top20_out);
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
      if (spec_.layers[static_cast<size_t>(l)].is_sliding && ranks_[0].layers[static_cast<size_t>(l)].swa_ring_cap > 0) {
        swa_ring = ranks_[0].layers[static_cast<size_t>(l)].swa_ring_cap;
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
    forward_tp2(tree.tokens.data(), M, seq_len_, pos.data(),
                last_slots_swa_.data(), last_slots_glob_.data(), mask.data(),
                /*is_prefill_chunk=*/false, /*last_token_logits_only=*/false,
                /*need_host_logits=*/(logits_out != nullptr), want_top20,
                /*skip_lm_head=*/false, {}, keep_device_logits, nullptr, -1);

    if (want_top20) {
      collect_merged_top20(M, top20_out, argmax_per_node);
    } else {
      collect_merged_argmax(M, argmax_per_node);
    }
    if (logits_out) {
      for (int m = 0; m < M; ++m) {
        copy_logit_row(m, logits_out + static_cast<size_t>(m) * spec_.n_vocab);
      }
    }
    const auto t1 = std::chrono::steady_clock::now();
    stats_.decode_steps += 1;
    stats_.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
  }

  void evaluate_batch(std::span<const BatchSeqWindow> windows,
                      int32_t* argmax_out,
                      bool keep_device_logits) override {
    evaluate_batch_impl(windows, argmax_out, keep_device_logits, nullptr);
  }

  void evaluate_batch_impl(std::span<const BatchSeqWindow> windows,
                           int32_t* argmax_out,
                           bool keep_device_logits,
                           Top20Row* top20_out) {
    const int n_seqs = static_cast<int>(windows.size());
    if (n_seqs <= 0 || n_seqs > max_slots_) {
      vx::fail("Fitq1Tp2Backend::evaluate_batch: n_seqs={} out of [1, {}]", n_seqs, max_slots_);
    }
    const int max_total_m = std::min(kMaxBatchTokens, max_batch_);
    int total_m = 0, max_seq_toks = 0, max_prefix_len = 0;
    uint8_t used_slots[kMaxBatchSlots] = {};
    for (int s = 0; s < n_seqs; ++s) {
      const auto& w = windows[static_cast<size_t>(s)];
      validate_slot(w.slot_id);
      if (used_slots[static_cast<size_t>(w.slot_id)] != 0u) vx::fail("evaluate_batch: duplicate slot_id {}", w.slot_id);
      used_slots[static_cast<size_t>(w.slot_id)] = 1u;
      const int mc = static_cast<int>(w.tokens.size());
      if (mc <= 0 || mc > kMaxSpecWindow) vx::fail("evaluate_batch: tokens.size()={} out of range", mc);
      if (!w.parent.empty() && static_cast<int>(w.parent.size()) != mc) vx::fail("evaluate_batch: parent mismatch");
      const int sl = slot_seq_len_[static_cast<size_t>(w.slot_id)];
      if (sl >= cfg_.max_context) vx::fail("evaluate_batch: slot {} reached max_context", w.slot_id);
      if (static_cast<int64_t>(sl) + mc > static_cast<int64_t>(cfg_.max_context) + kMaxSpecWindow) {
        vx::fail("evaluate_batch: slot {} exceeds KV capacity", w.slot_id);
      }
      total_m += mc;
      max_seq_toks = std::max(max_seq_toks, mc);
      max_prefix_len = std::max(max_prefix_len, sl);
    }
    if (total_m > max_total_m) vx::fail("evaluate_batch: total_m {} > max_batch_tokens {}", total_m, max_total_m);
    if (keep_device_logits && total_m > logit_row_cap_) {
      vx::fail("evaluate_batch: keep_device_logits M={} > logit_row_cap {}", total_m, logit_row_cap_);
    }

    if (max_slots_ == 1 && n_seqs == 1 && windows[0].slot_id == 0) {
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
      Tp2LastBatchRec rec;
      rec.slot_id = 0;
      rec.tok_offset = 0;
      rec.tok_count = static_cast<int>(tw.tokens.size());
      rec.slots_swa = last_slots_swa_;
      rec.slots_glob = last_slots_glob_;
      last_batch_recs_.push_back(std::move(rec));
      return;
    }

    const auto t0 = std::chrono::steady_clock::now();
    wait_embd_pins();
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
          if (!paged_glob_.prepare_write_range(sid, sl, 1, cow_glob)) vx::fail("evaluate_batch: paged global KV exhausted");
          if (has_swa_layers_ && !paged_swa_.prepare_write_range(sid, sl, 1, cow_swa)) vx::fail("evaluate_batch: paged SWA KV exhausted");
          exec_paged_cow_copies_both(cow_swa, cow_glob);
        }
        upload_slot_block_table_both(sid);
      }
      const int base_swa = use_paged_kv_ ? sid : (sid * swa_stride);
      const int base_glob = use_paged_kv_ ? sid : (sid * glob_stride);
      for (int r = 0; r < 2; ++r) {
        ranks_[r].h_batch_seqs_swa_pin[s] = kern::gpu::BatchSeqDesc{cur_off, mc, base_swa, sl};
        ranks_[r].h_batch_seqs_glob_pin[s] = kern::gpu::BatchSeqDesc{cur_off, mc, base_glob, sl};
      }

      Tp2LastBatchRec rec;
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
        int dst_swa = 0, dst_glob = 0;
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
        ranks_[0].h_tok_seq_id_pin[gi] = s;
        ranks_[1].h_tok_seq_id_pin[gi] = s;
        rec.slots_swa[static_cast<size_t>(j)] = dst_swa;
        rec.slots_glob[static_cast<size_t>(j)] = dst_glob;
      }
      last_batch_recs_.push_back(std::move(rec));
      cur_off += mc;
    }

    exec_->run_both([&](int r) {
      auto& rs = ranks_[r];
      AXD_TP2_CK(cudaMemcpyAsync(rs.d_batch_seqs_swa, rs.h_batch_seqs_swa_pin,
                                 static_cast<size_t>(n_seqs) * sizeof(kern::gpu::BatchSeqDesc),
                                 cudaMemcpyHostToDevice, rs.compute_stream));
      AXD_TP2_CK(cudaMemcpyAsync(rs.d_batch_seqs_glob, rs.h_batch_seqs_glob_pin,
                                 static_cast<size_t>(n_seqs) * sizeof(kern::gpu::BatchSeqDesc),
                                 cudaMemcpyHostToDevice, rs.compute_stream));
      AXD_TP2_CK(cudaMemcpyAsync(rs.d_tok_seq_id, rs.h_tok_seq_id_pin,
                                 static_cast<size_t>(total_m) * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, rs.compute_stream));
    });

    Tp2BatchRunArgs bargs{};
    bargs.n_seqs = n_seqs;
    bargs.max_seq_toks = max_seq_toks;
    bargs.max_prefix_len = max_prefix_len;
    bargs.bt_stride = use_paged_kv_ ? bt_stride_ : 0;

    const bool want_top20 = (top20_out != nullptr);
    forward_tp2(flat_tokens.data(), total_m, max_prefix_len,
                flat_pos.data(), flat_slots_swa.data(), flat_slots_glob.data(),
                flat_mask.data(), /*is_prefill_chunk=*/false, /*last_token_logits_only=*/false,
                /*need_host_logits=*/false, want_top20, /*skip_lm_head=*/false,
                {}, keep_device_logits, &bargs, -1);

    if (want_top20) {
      collect_merged_top20(total_m, top20_out, argmax_out);
    } else {
      collect_merged_argmax(total_m, argmax_out);
    }
    const auto t1 = std::chrono::steady_clock::now();
    stats_.decode_steps += 1;
    stats_.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
  }

  void commit_tree_path(std::span<const int32_t> accepted_nodes) override {
    if (accepted_nodes.empty()) return;
    if (use_paged_kv_) {
      BatchSlotCommit c{0, std::vector<int32_t>(accepted_nodes.begin(), accepted_nodes.end())};
      commit_batch_paths(std::span<const BatchSlotCommit>(&c, 1));
      return;
    }
    const int K = static_cast<int>(accepted_nodes.size());
    if (K > kMaxSpecWindow) vx::fail("commit_tree_path: K {} > {}", K, kMaxSpecWindow);
    if (seq_len_ + K > cfg_.max_context) vx::fail("commit_tree_path: seq_len + K exceeds max_context");
    Tp2TreeCommitPlan32 cplan{};
    cplan.seq_base = seq_len_;
    for (int step = 0; step < K; ++step) {
      const int node = accepted_nodes[static_cast<size_t>(step)];
      if (node < 0 || node >= last_tree_m_) vx::fail("commit_tree_path: node {} out of range", node);
      cplan.src_swa[step] = last_slots_swa_[static_cast<size_t>(node)];
      cplan.src_glob[step] = last_slots_glob_[static_cast<size_t>(node)];
    }
    const int max_kv_blocks = (max_kv_local_ + 255) / 256;
    const dim3 grid(static_cast<unsigned>(std::max(1, max_kv_blocks)), static_cast<unsigned>(spec_.n_layer));
    exec_->run_both([&](int r) {
      auto& rs = ranks_[r];
      if (kv_fp4_) {
        k_tp2_commit_kv_all_layers<2><<<grid, 256, 0, rs.compute_stream>>>(rs.d_kv_commit_descs, cplan, K);
      } else if (kv_int8_) {
        k_tp2_commit_kv_all_layers<1><<<grid, 256, 0, rs.compute_stream>>>(rs.d_kv_commit_descs, cplan, K);
      } else {
        k_tp2_commit_kv_all_layers<0><<<grid, 256, 0, rs.compute_stream>>>(rs.d_kv_commit_descs, cplan, K);
      }
    });
    seq_len_ += K;
    max_seq_since_reset_ = std::max(max_seq_since_reset_, seq_len_);
    slot_seq_len_[0] = seq_len_;
    slot_max_seq_[0] = max_seq_since_reset_;
    stats_.decode_tokens += accepted_nodes.size();
  }

  void commit_batch_paths(std::span<const BatchSlotCommit> commits) override {
    if (commits.empty()) return;
    if (max_slots_ == 1 && commits.size() == 1 && commits[0].slot_id == 0) {
      commit_tree_path(commits[0].accepted_nodes);
      return;
    }
    const int swa_ring = (uniform_swa_ring_cap_ > 0) ? uniform_swa_ring_cap_ : std::max(1024, kPrefillChunkSize);
    const int swa_stride = uniform_swa_slot_stride_;
    const int glob_stride = uniform_glob_slot_stride_;

    std::vector<int32_t> src_swa, dst_swa, src_glob, dst_glob;
    size_t total_accepted = 0;
    for (const auto& c : commits) {
      if (c.accepted_nodes.empty()) continue;
      validate_slot(c.slot_id);
      const Tp2LastBatchRec* rec = nullptr;
      for (const auto& r : last_batch_recs_) {
        if (r.slot_id == c.slot_id) { rec = &r; break; }
      }
      if (!rec) vx::fail("commit_batch_paths: slot {} not in last evaluate_batch()", c.slot_id);
      const int K = static_cast<int>(c.accepted_nodes.size());
      int& sl = slot_seq_len_[static_cast<size_t>(c.slot_id)];
      if (sl + K > cfg_.max_context) vx::fail("commit_batch_paths: slot {} exceeds max_context", c.slot_id);
      const int base_swa = c.slot_id * swa_stride;
      const int base_glob = c.slot_id * glob_stride;
      if (use_paged_kv_) {
        std::vector<std::pair<int32_t, int32_t>> cow_glob, cow_swa;
        if (!paged_glob_.prepare_write_range(c.slot_id, sl, K, cow_glob)) vx::fail("commit_batch_paths: paged global KV exhausted");
        if (has_swa_layers_ && !paged_swa_.prepare_write_range(c.slot_id, sl, K, cow_swa)) vx::fail("commit_batch_paths: paged SWA KV exhausted");
        exec_paged_cow_copies_both(cow_swa, cow_glob);
      }
      for (int step = 0; step < K; ++step) {
        const int node = c.accepted_nodes[static_cast<size_t>(step)];
        if (node < 0 || node >= rec->tok_count) vx::fail("commit_batch_paths: invalid node {}", node);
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
        upload_slot_block_table_both(c.slot_id);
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
      wait_embd_pins();
      const int max_kv_blocks = (max_kv_local_ + 255) / 256;
      const dim3 grid(static_cast<unsigned>(std::max(1, max_kv_blocks)), static_cast<unsigned>(spec_.n_layer));
      exec_->run_both([&](int r) {
        auto& rs = ranks_[r];
        if (n_swa > 0) {
          std::memcpy(rs.h_commit_src_swa_pin, src_swa.data(), static_cast<size_t>(n_swa) * sizeof(int32_t));
          std::memcpy(rs.h_commit_dst_swa_pin, dst_swa.data(), static_cast<size_t>(n_swa) * sizeof(int32_t));
          AXD_TP2_CK(cudaMemcpyAsync(rs.d_commit_src_swa, rs.h_commit_src_swa_pin,
                                     static_cast<size_t>(n_swa) * sizeof(int32_t), cudaMemcpyHostToDevice, rs.compute_stream));
          AXD_TP2_CK(cudaMemcpyAsync(rs.d_commit_dst_swa, rs.h_commit_dst_swa_pin,
                                     static_cast<size_t>(n_swa) * sizeof(int32_t), cudaMemcpyHostToDevice, rs.compute_stream));
        }
        if (n_glob > 0) {
          std::memcpy(rs.h_commit_src_glob_pin, src_glob.data(), static_cast<size_t>(n_glob) * sizeof(int32_t));
          std::memcpy(rs.h_commit_dst_glob_pin, dst_glob.data(), static_cast<size_t>(n_glob) * sizeof(int32_t));
          AXD_TP2_CK(cudaMemcpyAsync(rs.d_commit_src_glob, rs.h_commit_src_glob_pin,
                                     static_cast<size_t>(n_glob) * sizeof(int32_t), cudaMemcpyHostToDevice, rs.compute_stream));
          AXD_TP2_CK(cudaMemcpyAsync(rs.d_commit_dst_glob, rs.h_commit_dst_glob_pin,
                                     static_cast<size_t>(n_glob) * sizeof(int32_t), cudaMemcpyHostToDevice, rs.compute_stream));
        }
        if (rs.ev_embd_copied) {
          AXD_TP2_CK(cudaEventRecord(rs.ev_embd_copied, rs.compute_stream));
          rs.embd_pin_pending = true;
        }
        if (kv_fp4_) {
          k_tp2_commit_kv_batch_all_layers<2><<<grid, 256, 0, rs.compute_stream>>>(
              rs.d_kv_commit_descs, rs.d_commit_src_swa, rs.d_commit_dst_swa, n_swa,
              rs.d_commit_src_glob, rs.d_commit_dst_glob, n_glob);
        } else if (kv_int8_) {
          k_tp2_commit_kv_batch_all_layers<1><<<grid, 256, 0, rs.compute_stream>>>(
              rs.d_kv_commit_descs, rs.d_commit_src_swa, rs.d_commit_dst_swa, n_swa,
              rs.d_commit_src_glob, rs.d_commit_dst_glob, n_glob);
        } else {
          k_tp2_commit_kv_batch_all_layers<0><<<grid, 256, 0, rs.compute_stream>>>(
              rs.d_kv_commit_descs, rs.d_commit_src_swa, rs.d_commit_dst_swa, n_swa,
              rs.d_commit_src_glob, rs.d_commit_dst_glob, n_glob);
        }
      });
    }
    stats_.decode_tokens += total_accepted;
  }

  // ---- Vocab-Sharded Exact GPU Sampling & Logit Accessors ----
  void copy_logit_row(int row, float* dst_host) override {
    if (row < 0 || row >= logit_row_cap_ || !dst_host) {
      vx::fail("Fitq1Tp2Backend::copy_logit_row: invalid row {} (cap={})", row, logit_row_cap_);
    }
    const float eff_mult = last_logits_scaled_ ? 1.0f : spec_.output_multiplier;
    const float eff_cap = last_logits_scaled_ ? 0.0f : spec_.final_logit_softcap;
    exec_->run_both([&](int r) {
      auto& rs = ranks_[r];
      AXD_TP2_CK(kern::gpu::gpu_copy_logit_row(
          rs.compute_stream, rs.gpu_sampler, rs.d_logits, row, rs.v_local,
          eff_mult, eff_cap, dst_host + rs.v0));
    });
  }

  RowLogprobsResult query_gpu_row_top_logprobs(int row, int32_t chosen_tok, int top_k) override {
    if (row < 0 || row >= logit_row_cap_) {
      vx::fail("Fitq1Tp2Backend::query_gpu_row_top_logprobs: invalid row {}", row);
    }
    const float eff_mult = last_logits_scaled_ ? 1.0f : spec_.output_multiplier;
    const float eff_cap = last_logits_scaled_ ? 0.0f : spec_.final_logit_softcap;
    const int k_req = std::clamp(top_k, 0, kern::gpu::kTopK20);

    float sh_max[2] = {-1e38f, -1e38f};
    double sh_Z[2] = {0.0, 0.0};
    float sh_chosen_lp[2] = {-100.0f, -100.0f};
    int32_t sh_ids[2][kern::gpu::kTopK20] = {};
    float sh_lps[2][kern::gpu::kTopK20] = {};
    int sh_cnt[2] = {0, 0};

    exec_->run_both([&](int r) {
      auto& rs = ranks_[r];
      kern::gpu::DevEdgeQuery64 empty_q{};
      float dummy_e[1] = {};
      AXD_TP2_CK(kern::gpu::gpu_query_tree_probs(
          rs.compute_stream, rs.gpu_sampler,
          rs.d_logits + static_cast<size_t>(row) * rs.v_local, 1, rs.v_local,
          eff_mult, eff_cap, 1.0f, 0.0f, empty_q,
          &sh_max[r], &sh_Z[r], dummy_e, nullptr, 0));
      const int32_t local_chosen = (chosen_tok >= rs.v0 && chosen_tok < rs.v0 + rs.v_local)
                                       ? (chosen_tok - rs.v0)
                                       : 0;
      AXD_TP2_CK(kern::gpu::gpu_query_row_top_logprobs(
          rs.compute_stream, rs.gpu_sampler, rs.d_logits, row, rs.v_local,
          eff_mult, eff_cap, local_chosen, k_req,
          sh_chosen_lp[r], sh_ids[r], sh_lps[r], sh_cnt[r]));
    });

    const double lse0 = (sh_Z[0] > 0.0) ? (static_cast<double>(sh_max[0]) + std::log(sh_Z[0])) : -1e30;
    const double lse1 = (sh_Z[1] > 0.0) ? (static_cast<double>(sh_max[1]) + std::log(sh_Z[1])) : -1e30;
    const double lse_hi = std::max(lse0, lse1);
    const double lse_glob = lse_hi + std::log(std::exp(lse0 - lse_hi) + std::exp(lse1 - lse_hi));
    const double adj[2] = {lse0 - lse_glob, lse1 - lse_glob};

    RowLogprobsResult res;
    if (chosen_tok >= 0 && chosen_tok < spec_.n_vocab) {
      const int owner = (chosen_tok < v_split_) ? 0 : 1;
      res.chosen_logprob = static_cast<float>(static_cast<double>(sh_chosen_lp[owner]) + adj[owner]);
    } else {
      res.chosen_logprob = -100.0f;
    }

    std::vector<TopLogprobItem> merged;
    merged.reserve(static_cast<size_t>(sh_cnt[0] + sh_cnt[1]));
    for (int r = 0; r < 2; ++r) {
      for (int i = 0; i < sh_cnt[r]; ++i) {
        merged.push_back(TopLogprobItem{
            ranks_[r].v0 + sh_ids[r][i],
            static_cast<float>(static_cast<double>(sh_lps[r][i]) + adj[r])});
      }
    }
    std::sort(merged.begin(), merged.end(), [](const TopLogprobItem& a, const TopLogprobItem& b) {
      if (a.logprob != b.logprob) return a.logprob > b.logprob;
      return a.id < b.id;
    });
    if (static_cast<int>(merged.size()) > k_req) merged.resize(static_cast<size_t>(k_req));
    res.top = std::move(merged);
    return res;
  }

  void query_gpu_tree_probs(int M, float temperature, float min_p,
                            const GpuLogitQuery& q, GpuRowProbStats& out,
                            const uint64_t* const* row_masks, int mask_words) override {
    query_gpu_tree_probs_offset(0, M, temperature, min_p, q, out, row_masks, mask_words);
  }

  void query_gpu_tree_probs_offset(int row_offset, int M, float temperature, float min_p,
                                   const GpuLogitQuery& q, GpuRowProbStats& out,
                                   const uint64_t* const* row_masks, int mask_words) override {
    if (row_offset < 0 || M <= 0 || M > kMaxSpecWindow || row_offset + M > logit_row_cap_ ||
        q.count < 0 || q.count > GpuLogitQuery::kMaxEdges) {
      vx::fail("Fitq1Tp2Backend::query_gpu_tree_probs_offset: invalid off={} M={} cap={}", row_offset, M, logit_row_cap_);
    }
    const float eff_mult = last_logits_scaled_ ? 1.0f : spec_.output_multiplier;
    const float eff_cap = last_logits_scaled_ ? 0.0f : spec_.final_logit_softcap;

    // Partition edge queries and grammar bitmasks by shard `[0..v_split_)` vs `[v_split_..n_vocab)`.
    // Note: `v_split_` is a multiple of 128 (so also a multiple of 64 bits -> exact uint64_t word boundary!).
    const int words_r0 = v_split_ / 64;
    const int words_r1 = (ranks_[1].v_local + 63) / 64;
    std::array<const uint64_t*, kMaxSpecWindow> masks_r0{};
    std::array<const uint64_t*, kMaxSpecWindow> masks_r1{};
    const bool has_masks = (row_masks != nullptr && mask_words > 0);
    if (has_masks) {
      for (int m = 0; m < M; ++m) {
        const uint64_t* mp = row_masks[m];
        masks_r0[static_cast<size_t>(m)] = mp;
        masks_r1[static_cast<size_t>(m)] = (mp && mask_words > words_r0) ? (mp + words_r0) : nullptr;
      }
    }

    kern::gpu::DevEdgeQuery64 dq[2] = {};
    int edge_owner[GpuLogitQuery::kMaxEdges] = {};
    int edge_slot[GpuLogitQuery::kMaxEdges] = {};
    for (int i = 0; i < q.count; ++i) {
      const int tk = q.tok[i];
      if (tk >= 0 && tk < v_split_) {
        edge_owner[i] = 0;
        edge_slot[i] = dq[0].count;
        dq[0].row[dq[0].count] = q.row[i];
        dq[0].tok[dq[0].count] = tk;
        dq[0].count++;
      } else if (tk >= v_split_ && tk < spec_.n_vocab) {
        edge_owner[i] = 1;
        edge_slot[i] = dq[1].count;
        dq[1].row[dq[1].count] = q.row[i];
        dq[1].tok[dq[1].count] = tk - v_split_;
        dq[1].count++;
      } else {
        edge_owner[i] = -1;
        edge_slot[i] = -1;
      }
    }

    float sh_max[2][kMaxSpecWindow] = {};
    double sh_Z[2][kMaxSpecWindow] = {};
    float sh_edge[2][GpuLogitQuery::kMaxEdges] = {};

    const bool use_min_p = (min_p > 0.0f && min_p < 1.0f);
    exec_->run_both([&](int r) {
      auto& rs = ranks_[r];
      const uint64_t* const* mp = has_masks ? ((r == 0) ? masks_r0.data() : masks_r1.data()) : nullptr;
      const int mw = has_masks ? ((r == 0) ? std::min(mask_words, words_r0) : std::max(0, std::min(mask_words - words_r0, words_r1))) : 0;
      AXD_TP2_CK(kern::gpu::gpu_query_tree_probs(
          rs.compute_stream, rs.gpu_sampler,
          rs.d_logits + static_cast<size_t>(row_offset) * rs.v_local, M, rs.v_local,
          eff_mult, eff_cap, temperature, use_min_p ? min_p : 0.0f, dq[r],
          sh_max[r], sh_Z[r], sh_edge[r], mp, mw));
    });

    // If `min_p > 0`, any shard whose local max `sh_max[r][m] < global_max[m]` needs its threshold raised to
    // `min_p * exp(global_max - sh_max[r][m])` so `exp(s - global_max) >= min_p` is 100% exact across shards!
    if (use_min_p) {
      for (int m = 0; m < M; ++m) {
        const float gm = (sh_Z[0][m] > 0.0 && sh_Z[1][m] > 0.0)
                             ? std::max(sh_max[0][m], sh_max[1][m])
                             : ((sh_Z[0][m] > 0.0) ? sh_max[0][m] : sh_max[1][m]);
        for (int r = 0; r < 2; ++r) {
          if (sh_Z[r][m] <= 0.0 || sh_max[r][m] >= gm - 1e-7f) continue;
          const double adj_mp = static_cast<double>(min_p) * std::exp(static_cast<double>(gm - sh_max[r][m]));
          if (adj_mp >= 1.0) {
            sh_Z[r][m] = 0.0;
            for (int i = 0; i < dq[r].count; ++i) {
              if (dq[r].row[i] == m) sh_edge[r][i] = 0.0f;
            }
          } else {
            auto& rs = ranks_[r];
            AXD_TP2_CK(cudaSetDevice(rs.dev));
            kern::gpu::DevEdgeQuery64 rq{};
            int back_map[GpuLogitQuery::kMaxEdges] = {};
            for (int i = 0; i < dq[r].count; ++i) {
              if (dq[r].row[i] == m) {
                back_map[rq.count] = i;
                rq.row[rq.count] = 0;
                rq.tok[rq.count] = dq[r].tok[i];
                rq.count++;
              }
            }
            const uint64_t* m1 = has_masks ? ((r == 0) ? masks_r0[static_cast<size_t>(m)] : masks_r1[static_cast<size_t>(m)]) : nullptr;
            const int mw = has_masks ? ((r == 0) ? std::min(mask_words, words_r0) : std::max(0, std::min(mask_words - words_r0, words_r1))) : 0;
            float rm_tmp = 0.0f;
            double rz_tmp = 0.0;
            float re_tmp[GpuLogitQuery::kMaxEdges] = {};
            AXD_TP2_CK(kern::gpu::gpu_query_tree_probs(
                rs.compute_stream, rs.gpu_sampler,
                rs.d_logits + static_cast<size_t>(row_offset + m) * rs.v_local, 1, rs.v_local,
                eff_mult, eff_cap, temperature, static_cast<float>(adj_mp), rq,
                &rm_tmp, &rz_tmp, re_tmp, m1 ? &m1 : nullptr, mw));
            sh_max[r][m] = rm_tmp;
            sh_Z[r][m] = rz_tmp;
            for (int k = 0; k < rq.count; ++k) sh_edge[r][back_map[k]] = re_tmp[k];
          }
        }
      }
    }

    // Merge exact global `(row_max, row_Z)` and rescale shard edge probabilities!
    for (int m = 0; m < M; ++m) {
      const bool ok0 = (sh_Z[0][m] > 0.0);
      const bool ok1 = (sh_Z[1][m] > 0.0);
      float gm = 0.0f;
      double gz = 0.0;
      double z0_scaled = 0.0, z1_scaled = 0.0;
      if (ok0 && ok1) {
        gm = std::max(sh_max[0][m], sh_max[1][m]);
        z0_scaled = sh_Z[0][m] * std::exp(static_cast<double>(sh_max[0][m] - gm));
        z1_scaled = sh_Z[1][m] * std::exp(static_cast<double>(sh_max[1][m] - gm));
        gz = z0_scaled + z1_scaled;
      } else if (ok0) {
        gm = sh_max[0][m];
        z0_scaled = sh_Z[0][m];
        gz = z0_scaled;
      } else if (ok1) {
        gm = sh_max[1][m];
        z1_scaled = sh_Z[1][m];
        gz = z1_scaled;
      }
      out.row_max[m] = gm;
      out.row_Z[m] = gz;
      const int g_row = row_offset + m;
      if (g_row >= 0 && g_row < static_cast<int>(last_shard_mass0_.size())) {
        last_shard_mass0_[static_cast<size_t>(g_row)] = (gz > 1e-30) ? (z0_scaled / gz) : 0.0;
        last_shard_mass1_[static_cast<size_t>(g_row)] = (gz > 1e-30) ? (z1_scaled / gz) : 0.0;
      }
    }

    for (int i = 0; i < q.count; ++i) {
      const int r = edge_owner[i];
      if (r < 0) {
        out.edge_prob[i] = 0.0f;
        continue;
      }
      const int m = q.row[i];
      const double gz = out.row_Z[m];
      if (gz <= 1e-30 || sh_Z[r][m] <= 1e-30) {
        out.edge_prob[i] = 0.0f;
      } else {
        const double z_r_scaled = sh_Z[r][m] * std::exp(static_cast<double>(sh_max[r][m] - out.row_max[m]));
        out.edge_prob[i] = static_cast<float>(static_cast<double>(sh_edge[r][edge_slot[i]]) * (z_r_scaled / gz));
      }
    }
  }

  void query_gpu_row_tok_probs(int row, float temperature, float min_p,
                               float row_max, double row_Z,
                               const int32_t* tok_ids, int n_toks, float* probs_out,
                               const uint64_t* row_mask, int mask_words) override {
    if (row < 0 || row >= logit_row_cap_ || n_toks < 0 || n_toks > GpuLogitQuery::kMaxEdges) {
      vx::fail("Fitq1Tp2Backend::query_gpu_row_tok_probs: invalid args");
    }
    if (n_toks == 0) return;
    const float eff_mult = last_logits_scaled_ ? 1.0f : spec_.output_multiplier;
    const float eff_cap = last_logits_scaled_ ? 0.0f : spec_.final_logit_softcap;

    kern::gpu::DevTokList64 dl[2] = {};
    int owner[GpuLogitQuery::kMaxEdges] = {};
    int slot[GpuLogitQuery::kMaxEdges] = {};
    for (int i = 0; i < n_toks; ++i) {
      const int32_t tk = tok_ids[i];
      if (tk >= 0 && tk < v_split_) {
        owner[i] = 0;
        slot[i] = dl[0].count;
        dl[0].ids[dl[0].count++] = tk;
      } else if (tk >= v_split_ && tk < spec_.n_vocab) {
        owner[i] = 1;
        slot[i] = dl[1].count;
        dl[1].ids[dl[1].count++] = tk - v_split_;
      } else {
        owner[i] = -1;
        slot[i] = -1;
      }
    }
    const int words_r0 = v_split_ / 64;
    const int words_r1 = (ranks_[1].v_local + 63) / 64;
    float p_sh[2][GpuLogitQuery::kMaxEdges] = {};
    exec_->run_both([&](int r) {
      if (dl[r].count == 0) return;
      auto& rs = ranks_[r];
      const uint64_t* mp = (row_mask && mask_words > 0)
                               ? ((r == 0) ? row_mask : ((mask_words > words_r0) ? (row_mask + words_r0) : nullptr))
                               : nullptr;
      const int mw = (row_mask && mask_words > 0)
                         ? ((r == 0) ? std::min(mask_words, words_r0) : std::max(0, std::min(mask_words - words_r0, words_r1)))
                         : 0;
      AXD_TP2_CK(kern::gpu::gpu_query_row_tok_probs(
          rs.compute_stream, rs.gpu_sampler, rs.d_logits, row, rs.v_local,
          eff_mult, eff_cap, temperature, min_p, row_max, row_Z, dl[r], p_sh[r], mp, mw));
    });
    for (int i = 0; i < n_toks; ++i) {
      probs_out[i] = (owner[i] >= 0) ? p_sh[owner[i]][slot[i]] : 0.0f;
    }
  }

  int32_t sample_gpu_residual_row(int row, float temperature, float min_p,
                                  float row_max, double row_Z,
                                  const GpuSparseSub& sub, double u_rand,
                                  const uint64_t* row_mask, int mask_words) override {
    if (row < 0 || row >= logit_row_cap_ || sub.count < 0 || sub.count > GpuSparseSub::kMaxEntries) {
      vx::fail("Fitq1Tp2Backend::sample_gpu_residual_row: invalid args");
    }
    const float eff_mult = last_logits_scaled_ ? 1.0f : spec_.output_multiplier;
    const float eff_cap = last_logits_scaled_ ? 0.0f : spec_.final_logit_softcap;

    // Exact algebraic residual mass partition across Shard 0 and Shard 1:
    //   sum_{v in shard r} max(0, p(v) - sub(v)) = mass_r - sum_{id in sub_r} min(p(id), sub(id)).
    double orig_m[2] = {
        last_shard_mass0_[static_cast<size_t>(row)],
        last_shard_mass1_[static_cast<size_t>(row)]};
    if (orig_m[0] + orig_m[1] <= 1e-12) {
      // Fallback if caller didn't call `query_gpu_tree_probs_offset` for `row`: query both shard masses now!
      GpuLogitQuery eq{};
      GpuRowProbStats st{};
      const uint64_t* rm_arr[1] = {row_mask};
      query_gpu_tree_probs_offset(row, 1, temperature, min_p, eq, st, row_mask ? rm_arr : nullptr, mask_words);
      orig_m[0] = last_shard_mass0_[static_cast<size_t>(row)];
      orig_m[1] = last_shard_mass1_[static_cast<size_t>(row)];
    }

    kern::gpu::DevSparseSub64 dsub[2] = {};
    double sub_removed[2] = {0.0, 0.0};
    if (sub.count > 0) {
      float p_sub[GpuSparseSub::kMaxEntries] = {};
      query_gpu_row_tok_probs(row, temperature, min_p, row_max, row_Z,
                              sub.ids, sub.count, p_sub, row_mask, mask_words);
      for (int i = 0; i < sub.count; ++i) {
        const int32_t id = sub.ids[i];
        const float sp = sub.probs[i];
        if (id >= 0 && id < v_split_) {
          dsub[0].ids[dsub[0].count] = id;
          dsub[0].probs[dsub[0].count] = sp;
          dsub[0].count++;
          sub_removed[0] += static_cast<double>(std::min(p_sub[i], sp));
        } else if (id >= v_split_ && id < spec_.n_vocab) {
          dsub[1].ids[dsub[1].count] = id - v_split_;
          dsub[1].probs[dsub[1].count] = sp;
          dsub[1].count++;
          sub_removed[1] += static_cast<double>(std::min(p_sub[i], sp));
        }
      }
    }

    const double rem_m0 = std::max(0.0, orig_m[0] - sub_removed[0]);
    const double rem_m1 = std::max(0.0, orig_m[1] - sub_removed[1]);
    const double rem_tot = rem_m0 + rem_m1;
    const bool use_rem = (rem_tot > 1e-12);
    const double w0 = use_rem ? rem_m0 : orig_m[0];
    const double w1 = use_rem ? rem_m1 : orig_m[1];
    const double wtot = w0 + w1;
    const double target = std::clamp(u_rand, 0.0, 1.0) * wtot;

    int chosen_r = 0;
    double local_u = 0.0;
    if (w0 > 0.0 && (target < w0 || w1 <= 0.0)) {
      chosen_r = 0;
      local_u = std::clamp(target / w0, 0.0, 1.0);
    } else {
      chosen_r = 1;
      local_u = (w1 > 0.0) ? std::clamp((target - w0) / w1, 0.0, 1.0) : 0.0;
    }

    const int words_r0 = v_split_ / 64;
    const int words_r1 = (ranks_[1].v_local + 63) / 64;
    auto& rs = ranks_[chosen_r];
    AXD_TP2_CK(cudaSetDevice(rs.dev));
    const uint64_t* mp = (row_mask && mask_words > 0)
                             ? ((chosen_r == 0) ? row_mask : ((mask_words > words_r0) ? (row_mask + words_r0) : nullptr))
                             : nullptr;
    const int mw = (row_mask && mask_words > 0)
                       ? ((chosen_r == 0) ? std::min(mask_words, words_r0) : std::max(0, std::min(mask_words - words_r0, words_r1)))
                       : 0;
    kern::gpu::DevSparseSub64 empty_sub{};
    int32_t local_tok = 0;
    AXD_TP2_CK(kern::gpu::gpu_sample_residual_row(
        rs.compute_stream, rs.gpu_sampler, rs.d_logits, row, rs.v_local,
        eff_mult, eff_cap, temperature, min_p, row_max, row_Z,
        use_rem ? dsub[chosen_r] : empty_sub, local_u, local_tok, mp, mw));
    return rs.v0 + local_tok;
  }

 private:
  void validate_slot(int slot_id) const {
    if (slot_id < 0 || slot_id >= max_slots_) {
      vx::fail("Fitq1Tp2Backend: slot_id {} out of [0, {})", slot_id, max_slots_);
    }
  }

  SharedHeadView make_head_view(const DevTp2Mat& h) const {
    SharedHeadView v;
    v.d_weight = h.is_plain8 ? h.d_u8 : reinterpret_cast<const uint8_t*>(h.d_streams);
    v.n_vocab = h.nrows;
    v.n_embd = h.ncols;
    v.is_fitq1 = !h.is_fitq2;
    v.is_fitq2 = h.is_fitq2;
    v.fitq1_is_plain8 = h.is_plain8;
    v.fitq1_force_a16 = cfg_.exact_fp32_fitq || spec_.fitq1_force_a16;
    v.fitq1_code = h.code;
    v.d_fitq1_s_row = h.d_s_row;
    v.d_fitq2_s_row = h.d_s_row_f32;
    v.d_fitq1_sign_in = h.d_sign_in;
    v.d_fitq1_out_signs = h.d_out_signs;
    v.fitq1_unit = h.unit;
    v.fitq1_c256 = h.c256;
    v.fitq1_rot_in = h.rot_in;
    v.fitq1_rot_out = h.rot_out;
    v.fitq2_a8_block_size = h.a8_block_size;
    return v;
  }

  [[noreturn]] void handle_collective_timeout(const char* where, uint32_t to0, uint32_t to1) {
    // 1. Drain all streams on both ranks, clear sticky timeout flags, and re-synchronize `d_epoch`
    //    so neither stale ring flags nor mismatched epochs can affect subsequent recovery calls.
    uint32_t eps[2] = {1u, 1u};
    try {
      exec_->run_both([&](int r) {
        auto& rs = ranks_[r];
        if (rs.comm_rx_stream) (void)cudaStreamSynchronize(rs.comm_rx_stream);
        if (rs.compute_stream) (void)cudaStreamSynchronize(rs.compute_stream);
        if (rs.d_epoch) {
          (void)cudaMemcpy(&eps[r], rs.d_epoch, sizeof(uint32_t), cudaMemcpyDeviceToHost);
        }
        if (rs.d_timeout_flag) (void)cudaMemset(rs.d_timeout_flag, 0, sizeof(uint32_t));
        if (rs.h_timeout_pin) *rs.h_timeout_pin = 0u;
        rs.embd_pin_pending = false;
      });
      uint32_t next_ep = (std::max(eps[0], eps[1]) + 1u) & 0x003FFFFFu;
      if (next_ep == 0u) next_ep = 1u;
      exec_->run_both([&](int r) {
        if (ranks_[r].d_epoch) {
          (void)cudaMemcpy(ranks_[r].d_epoch, &next_ep, sizeof(uint32_t), cudaMemcpyHostToDevice);
        }
      });
    } catch (...) {
    }
    // 2. Discard ALL potentially polluted KV state (contiguous slots, paged pool + radix cache,
    //    and pending speculative tree/batch commit records) before failing the inference step.
    reset_kv();
    if (use_paged_kv_) {
      paged_glob_.init(paged_glob_blocks_, max_slots_);
      if (has_swa_layers_) paged_swa_.init(paged_swa_blocks_, max_slots_);
    }
    last_tree_m_ = 0;
    last_slots_swa_.clear();
    last_slots_glob_.clear();
    last_batch_recs_.clear();
    vx::fail_kv_invalidated("Fitq1Tp2Backend::{}: TP=2 collective watchdog timeout (rank0={}, rank1={}); KV state discarded",
                            where, to0, to1);
  }

  void sync_both_streams(const char* where = "sync_both_streams") {
    exec_->run_both([&](int r) {
      auto& rs = ranks_[r];
      if (rs.d_timeout_flag && rs.h_timeout_pin) {
        AXD_TP2_CK(cudaMemcpyAsync(rs.h_timeout_pin, rs.d_timeout_flag, sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, rs.compute_stream));
      }
      AXD_TP2_CK(cudaStreamSynchronize(rs.compute_stream));
      rs.embd_pin_pending = false;
    });
    const uint32_t to0 = ranks_[0].h_timeout_pin ? *ranks_[0].h_timeout_pin : 0u;
    const uint32_t to1 = ranks_[1].h_timeout_pin ? *ranks_[1].h_timeout_pin : 0u;
    if (to0 != 0u || to1 != 0u) {
      handle_collective_timeout(where, to0, to1);
    }
  }

  void wait_embd_pins() {
    exec_->run_both([&](int r) {
      auto& rs = ranks_[r];
      if (rs.embd_pin_pending && rs.ev_embd_copied) {
        tp2_spin_wait_event(rs.ev_embd_copied);
        rs.embd_pin_pending = false;
      }
    });
  }

  void upload_slot_block_table_both(int slot_id) {
    if (!use_paged_kv_) return;
    wait_embd_pins();
    const auto& bt_g = paged_glob_.slot_block_table(slot_id);
    const auto& bt_s = has_swa_layers_ ? paged_swa_.slot_block_table(slot_id) : bt_g;
    exec_->run_both([&](int r) {
      auto& rs = ranks_[r];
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
        if (n > 0) std::memcpy(h_dst, bt.data(), n * sizeof(int32_t));
        if (n < static_cast<size_t>(bt_stride_)) {
          std::memset(h_dst + n, 0xFF, (static_cast<size_t>(bt_stride_) - n) * sizeof(int32_t));
        }
        AXD_TP2_CK(cudaMemcpyAsync(d_base + static_cast<size_t>(slot_id) * bt_stride_,
                                   h_dst, static_cast<size_t>(bt_stride_) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, rs.compute_stream));
      };
      sync_bt(bt_g, rs.h_bt_glob_pin, rs.d_block_tables_glob);
      if (has_swa_layers_) sync_bt(bt_s, rs.h_bt_swa_pin, rs.d_block_tables_swa);
    });
    paged_glob_.clear_dirty_slot(slot_id);
    if (has_swa_layers_) paged_swa_.clear_dirty_slot(slot_id);
  }

  void exec_paged_cow_copies_both(const std::vector<std::pair<int32_t, int32_t>>& swa_copies,
                                  const std::vector<std::pair<int32_t, int32_t>>& glob_copies) {
    if (swa_copies.empty() && glob_copies.empty()) return;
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
    const int max_kv_blocks = (max_kv_local_ + 255) / 256;
    const dim3 grid(static_cast<unsigned>(std::max(1, max_kv_blocks)), static_cast<unsigned>(spec_.n_layer));
    for (size_t off = 0; off < max_rows; off += static_cast<size_t>(kMaxBatchTokens)) {
      const int n_swa = (off < src_swa.size())
                            ? static_cast<int>(std::min<size_t>(kMaxBatchTokens, src_swa.size() - off))
                            : 0;
      const int n_glob = (off < src_glob.size())
                             ? static_cast<int>(std::min<size_t>(kMaxBatchTokens, src_glob.size() - off))
                             : 0;
      if (n_swa == 0 && n_glob == 0) break;
      wait_embd_pins();
      exec_->run_both([&](int r) {
        auto& rs = ranks_[r];
        if (n_swa > 0) {
          std::memcpy(rs.h_commit_src_swa_pin, src_swa.data() + off, static_cast<size_t>(n_swa) * sizeof(int32_t));
          std::memcpy(rs.h_commit_dst_swa_pin, dst_swa.data() + off, static_cast<size_t>(n_swa) * sizeof(int32_t));
          AXD_TP2_CK(cudaMemcpyAsync(rs.d_commit_src_swa, rs.h_commit_src_swa_pin,
                                     static_cast<size_t>(n_swa) * sizeof(int32_t), cudaMemcpyHostToDevice, rs.compute_stream));
          AXD_TP2_CK(cudaMemcpyAsync(rs.d_commit_dst_swa, rs.h_commit_dst_swa_pin,
                                     static_cast<size_t>(n_swa) * sizeof(int32_t), cudaMemcpyHostToDevice, rs.compute_stream));
        }
        if (n_glob > 0) {
          std::memcpy(rs.h_commit_src_glob_pin, src_glob.data() + off, static_cast<size_t>(n_glob) * sizeof(int32_t));
          std::memcpy(rs.h_commit_dst_glob_pin, dst_glob.data() + off, static_cast<size_t>(n_glob) * sizeof(int32_t));
          AXD_TP2_CK(cudaMemcpyAsync(rs.d_commit_src_glob, rs.h_commit_src_glob_pin,
                                     static_cast<size_t>(n_glob) * sizeof(int32_t), cudaMemcpyHostToDevice, rs.compute_stream));
          AXD_TP2_CK(cudaMemcpyAsync(rs.d_commit_dst_glob, rs.h_commit_dst_glob_pin,
                                     static_cast<size_t>(n_glob) * sizeof(int32_t), cudaMemcpyHostToDevice, rs.compute_stream));
        }
        if (rs.ev_embd_copied) {
          AXD_TP2_CK(cudaEventRecord(rs.ev_embd_copied, rs.compute_stream));
          rs.embd_pin_pending = true;
        }
        if (kv_fp4_) {
          k_tp2_commit_kv_batch_all_layers<2><<<grid, 256, 0, rs.compute_stream>>>(
              rs.d_kv_commit_descs, rs.d_commit_src_swa, rs.d_commit_dst_swa, n_swa,
              rs.d_commit_src_glob, rs.d_commit_dst_glob, n_glob);
        } else if (kv_int8_) {
          k_tp2_commit_kv_batch_all_layers<1><<<grid, 256, 0, rs.compute_stream>>>(
              rs.d_kv_commit_descs, rs.d_commit_src_swa, rs.d_commit_dst_swa, n_swa,
              rs.d_commit_src_glob, rs.d_commit_dst_glob, n_glob);
        } else {
          k_tp2_commit_kv_batch_all_layers<0><<<grid, 256, 0, rs.compute_stream>>>(
              rs.d_kv_commit_descs, rs.d_commit_src_swa, rs.d_commit_dst_swa, n_swa,
              rs.d_commit_src_glob, rs.d_commit_dst_glob, n_glob);
        }
      });
    }
  }

  void invalidate_cuda_graphs() noexcept {
    for (auto& g : cuda_graphs_) {
      for (int r = 0; r < 2; ++r) {
        if (g.exec[r]) {
          (void)cudaSetDevice(ranks_[r].dev);
          (void)cudaGraphExecDestroy(g.exec[r]);
          g.exec[r] = nullptr;
        }
      }
    }
    cuda_graphs_.clear();
  }

  // ---- Init & Live P2P Handshake Probe ----
  void init(const fitq::Fitq1DenseWeights& fw) {
    if (!cfg_.lora_adapters.empty()) {
      vx::fail("Fitq1Tp2Backend: runtime LoRA adapters are not yet supported in TP=2 mode (use --parallel pp)");
    }
    std::string why;
    if (!compute_fitq1_tp2_layer_shards(fw, shard_meta_, &why)) {
      vx::fail("Fitq1Tp2Backend: model not eligible for FITQ 1.0 TP=2 ({})", why);
    }

    ranks_[0].rank = 0;
    ranks_[0].dev = cfg_.devices[0];
    ranks_[1].rank = 1;
    ranks_[1].dev = cfg_.devices[1];
    exec_ = std::make_unique<DualRankExecutor>(ranks_[0].dev, ranks_[1].dev);

    if (const char* e = std::getenv("AXD_PROFILE_DECODE"); e && e[0] == '1') dec_prof_enabled_ = true;
    if (const char* e = std::getenv("AXD_PROFILE_PREFILL"); e && e[0] == '1') pf_prof_enabled_ = true;
    if (const char* e = std::getenv("AXD_DISABLE_CUDA_GRAPH"); e && e[0] == '1') cuda_graph_disabled_ = true;
    if (const char* e = std::getenv("AXD_TP_FP32"); e && e[0] == '1') tp_exact_wire_f32_ = true;
    if (cfg_.exact_fp32_fitq) tp_exact_wire_f32_ = true;
    if (const char* e = std::getenv("AXD_TP2_WIRE_I8"); e && e[0] == '1' && !tp_exact_wire_f32_) tp_wire_i8_ = true;

    if (cfg_.kv_xq_bits != 0) {
      vx::fail("Fitq1Tp2Backend: --kv-mode xq{} is currently supported on GGUF single-GPU / PP models only", cfg_.kv_xq_bits);
    }
    if (cfg_.kv_fp4) {
      for (int l = 0; l < spec_.n_layer; ++l) {
        if ((spec_.layers[static_cast<size_t>(l)].head_dim % 32) != 0) {
          vx::fail("Fitq1Tp2Backend: --kv-mode fp4 requires head_dim % 32 == 0");
        }
      }
      kv_fp4_ = true;
      kv_int8_ = false;
    } else if (cfg_.kv_int8_override >= 0) {
      kv_int8_ = (cfg_.kv_int8_override != 0);
    } else {
      kv_int8_ = (!cfg_.exact_fp32_fitq) && plan_.opts.kv_fp8_or_q8;
    }

    // Vocab split aligned to lcm(128, head.rot_out) (guaranteed multiple of 64 for grammar bitmask word alignment!).
    const int head_align = std::lcm(128, std::max(1, fw.head.rot_out));
    v_split_ = ((spec_.n_vocab / 2) + head_align - 1) / head_align * head_align;
    if (v_split_ <= 0 || v_split_ >= spec_.n_vocab) {
      vx::fail("Fitq1Tp2Backend: cannot shard n_vocab={} with align {}", spec_.n_vocab, head_align);
    }
    ranks_[0].v0 = 0;
    ranks_[0].v_local = v_split_;
    ranks_[1].v0 = v_split_;
    ranks_[1].v_local = spec_.n_vocab - v_split_;
    keep_full_head_on_rank0_ = cfg_.tp_keep_full_head_on_rank0;

    ll128_lo_ = kern::tp2::Ll128RingLayout::make(tp_exact_wire_f32_);

    // Create streams, events, and query SM co-residency caps on BOTH GPUs.
    int sm_cnt[2] = {16, 16};
    exec_->run_both([&](int r) {
      auto& rs = ranks_[r];
      int sm = 0;
      if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, rs.dev) == cudaSuccess && sm > 0) {
        sm_cnt[r] = sm;
      } else {
        (void)cudaGetLastError();
      }
      AXD_TP2_CK(cudaStreamCreateWithFlags(&rs.compute_stream, cudaStreamNonBlocking));
      AXD_TP2_CK(cudaStreamCreateWithFlags(&rs.comm_rx_stream, cudaStreamNonBlocking));
      AXD_TP2_CK(cudaEventCreateWithFlags(&rs.ev_embd_copied, cudaEventDisableTiming));
      AXD_TP2_CK(cudaEventCreateWithFlags(&rs.ev_comm_fork, cudaEventDisableTiming));
      AXD_TP2_CK(cudaEventCreateWithFlags(&rs.ev_comm_join, cudaEventDisableTiming));
      AXD_TP2_CK(cudaEventCreate(&rs.prof_ev0));
      AXD_TP2_CK(cudaEventCreate(&rs.prof_ev1));
      AXD_TP2_CK(cudaMalloc(&rs.d_epoch, sizeof(uint32_t)));
      AXD_TP2_CK(cudaMemset(rs.d_epoch, 0, sizeof(uint32_t)));
      AXD_TP2_CK(cudaMalloc(&rs.d_timeout_flag, sizeof(uint32_t)));
      AXD_TP2_CK(cudaMemset(rs.d_timeout_flag, 0, sizeof(uint32_t)));
      AXD_TP2_CK(cudaMallocHost(&rs.h_timeout_pin, sizeof(uint32_t)));
      *rs.h_timeout_pin = 0u;
    });
    min_sm_count_ = std::max(1, std::min(sm_cnt[0], sm_cnt[1]));

    // Probe P2P link FIRST (with full rollback on failure!), then allocate ONLY the buffers for the active link!
    probe_and_configure_link();
    if (!use_p2p_) {
      // Compact Tier-1 Host-Ring (`<= 32K` elems -> ~1 MiB pinned!) + 2 KiB mapped DMA sync flags.
      ll128_lo_ = kern::tp2::Ll128RingLayout::make_sized(32768, tp_exact_wire_f32_);
      AXD_TP2_CK(cudaSetDevice(ranks_[0].dev));
      AXD_TP2_CK(cudaHostAlloc(&h_ll128_ring_, ll128_lo_.host_ring_bytes(),
                               cudaHostAllocMapped | cudaHostAllocPortable));
      std::memset(h_ll128_ring_, 0, ll128_lo_.host_ring_bytes());
      const size_t flag_bytes =
          static_cast<size_t>(kern::tp2::kLl128RingSlots) * 2ULL *
          static_cast<size_t>(kern::tp2::kHostDmaPipeChunks) * sizeof(kern::tp2::Ll128Flag);
      AXD_TP2_CK(cudaHostAlloc(&h_dma_flags_, flag_bytes, cudaHostAllocMapped | cudaHostAllocPortable));
      std::memset(h_dma_flags_, 0, flag_bytes);
      exec_->run_both([&](int r) {
        AXD_TP2_CK(cudaHostGetDevicePointer(&d_host_ring_ptr_[r], h_ll128_ring_, 0));
        AXD_TP2_CK(cudaHostGetDevicePointer(&d_dma_flags_ptr_[r], h_dma_flags_, 0));
      });
    }

    // Optional Full-Wo Replication for `wo.rot_in > q_local` models (e.g. Muse-Glimmer `wo.rot_in=4096`):
    // - On Non-P2P Host-DMA & PCIe P2P (`!p2p_is_nvlink_`): eliminates 52 slow PCIe `AllGather(n_embd/2)`
    //   collectives (156 -> 104/step, -53% attn_comm, +6.6%..+9.4% 4K-32K prefill) for ~0.44 GiB/GPU.
    // - On NVLink-P2P (`p2p_is_nvlink_`): `row-sharded+AG2` saves 50% Wo weight reads (+2.2% M=1 AR,
    //   faster C=1..32 serving, saves ~0.51 GiB/GPU) while NVLink AG(6656) costs only ~0.6 ms.
    const bool no_repl_wo_env = (std::getenv("AXD_TP2_NO_REPL_WO") != nullptr &&
                                 std::getenv("AXD_TP2_NO_REPL_WO")[0] == '1');
    const bool force_repl_wo_env = (std::getenv("AXD_TP2_FORCE_REPL_WO") != nullptr &&
                                    std::getenv("AXD_TP2_FORCE_REPL_WO")[0] == '1');
    size_t pre_free[2] = {0, 0};
    exec_->run_both([&](int r) {
      size_t fb = 0, tb = 0;
      if (cudaMemGetInfo(&fb, &tb) == cudaSuccess) pre_free[r] = fb;
      else (void)cudaGetLastError();
    });
    const uint64_t min_free_pre = std::min(pre_free[0], pre_free[1]);
    uint64_t actual_extra_wo_bytes = 0;
    if (!no_repl_wo_env && (!p2p_is_nvlink_ || force_repl_wo_env)) {
      uint64_t extra_wo_bytes = 0;
      for (int l = 0; l < spec_.n_layer; ++l) {
        if (shard_meta_[static_cast<size_t>(l)].wo_row_sharded) {
          extra_wo_bytes += (fw.layers[static_cast<size_t>(l)].wo.total_bytes + 1ull) / 2ull;
        }
      }
      if (extra_wo_bytes > 0) {
        const uint64_t need_with_repl = plan_.total_vram_used_bytes + extra_wo_bytes + (512ull << 20);
        if (plan_.usable_vram_budget >= need_with_repl && min_free_pre >= need_with_repl) {
          for (int l = 0; l < spec_.n_layer; ++l) {
            auto& sm = shard_meta_[static_cast<size_t>(l)];
            if (sm.wo_row_sharded) {
              sm.wo_replicated = true;
              sm.wo_row_sharded = false;
              any_wo_replicated_ = true;
            }
          }
          actual_extra_wo_bytes = extra_wo_bytes;
        }
      }
    }

    // KV & Batch Sizing
    max_slots_ = std::clamp(cfg_.max_slots, 1, kMaxBatchSlots);
    slot_seq_len_.assign(static_cast<size_t>(max_slots_), 0);
    slot_max_seq_.assign(static_cast<size_t>(max_slots_), 0);
    prefill_tap_min_pos_per_slot_.assign(static_cast<size_t>(max_slots_), 0);
    uniform_swa_win_ = 0;
    uint64_t swa_kv_row_bytes_per_rank = 0;
    for (int l = 0; l < spec_.n_layer; ++l) {
      const auto& ls = spec_.layers[static_cast<size_t>(l)];
      const auto& sm = shard_meta_[static_cast<size_t>(l)];
      if (ls.is_sliding) {
        uniform_swa_win_ = std::max(uniform_swa_win_, ls.sliding_window);
        uint64_t kv_row = 0;
        if (kv_fp4_) {
          kv_row = 2ull * (static_cast<uint64_t>(sm.kv_local >> 1) +
                           static_cast<uint64_t>(sm.kv_local >> 5) * sizeof(__half));
        } else if (kv_int8_) {
          kv_row = 2ull * (static_cast<uint64_t>(sm.kv_local) +
                           static_cast<uint64_t>(sm.n_head_kv_local) * sizeof(__half));
        } else {
          kv_row = 2ull * static_cast<uint64_t>(sm.kv_local) * sizeof(__half);
        }
        swa_kv_row_bytes_per_rank += kv_row;
      }
      max_q_local_ = std::max(max_q_local_, sm.q_local);
      max_q_full_ = std::max(max_q_full_, ls.q_dim());
      max_kv_local_ = std::max(max_kv_local_, sm.kv_local);
      max_n_ff_local_ = std::max({max_n_ff_local_, sm.ffn_n[0], sm.ffn_n[1]});
    }
    has_swa_layers_ = (uniform_swa_win_ > 0);
    use_paged_kv_ = (max_slots_ > 1) && (cfg_.paged_kv_pool_tokens > 0 || plan_.paged_kv_global_blocks > 0);
    if (use_paged_kv_) {
      const int pool_toks = (cfg_.paged_kv_pool_tokens > 0)
                                ? std::max(cfg_.max_context, cfg_.paged_kv_pool_tokens)
                                : std::max(cfg_.max_context, plan_.paged_kv_global_blocks * kKvBlockSize);
      paged_glob_blocks_ = (pool_toks + kKvBlockSize - 1) / kKvBlockSize;
      paged_swa_blocks_ = has_swa_layers_ ? paged_glob_blocks_ : 0;
      paged_glob_.init(paged_glob_blocks_, max_slots_);
      if (has_swa_layers_) paged_swa_.init(paged_swa_blocks_, max_slots_);
      bt_stride_ = (cfg_.max_context + kMaxSpecWindow + kKvBlockSize - 1) / kKvBlockSize;
    }

    int env_max_batch = 0;
    {
      const char* e = std::getenv("AXD_MAX_BATCH");
      if (!e || !*e) e = std::getenv("BXD_MAX_BATCH");
      if (!e || !*e) e = std::getenv("VXD_MAX_BATCH");
      if (e && *e) {
        char* endp = nullptr;
        const long parsed = std::strtol(e, &endp, 10);
        if (endp != e && parsed > 0) {
          const int clamped = static_cast<int>(std::clamp<long>(parsed, 64l, 4096l));
          env_max_batch = std::max(64, (clamped / 64) * 64);
        }
      }
    }
    const size_t per_tok_bytes =
        static_cast<size_t>(spec_.n_embd) * 7 * sizeof(float) +
        static_cast<size_t>(max_q_full_) * 3 * sizeof(float) +
        static_cast<size_t>(max_n_ff_local_) * 2 * sizeof(float) +
        static_cast<size_t>(std::max({spec_.n_embd, max_q_full_, max_n_ff_local_})) * 2 * sizeof(int8_t) +
        static_cast<size_t>(spec_.n_embd) * 4 * sizeof(float);  // bulk comm headroom

    int swa_slack = kPrefillChunkSize;
    if (has_swa_layers_ && !use_paged_kv_) {
      // Honor explicit `AXD_MAX_BATCH` upper bound (e.g. `AXD_MAX_BATCH=512` stays at 512!) AND
      // verify both GPUs have spare VRAM for extra SWA rows + activation workspace BEFORE allocating KV!
      int want_slack = (env_max_batch > 0)
                           ? std::max(kPrefillChunkSize, env_max_batch)
                           : (max_slots_ > 1 ? 1024 : 4096);
      if (want_slack > kPrefillChunkSize) {
        const uint64_t plan_reserved = plan_.drafter_vram_bytes + plan_.opts.vision_vram_bytes;
        const uint64_t extra_reserved = (cfg_.reserved_vram_after_engine > plan_reserved)
                                            ? (cfg_.reserved_vram_after_engine - plan_reserved)
                                            : 0ull;
        const uint64_t base_budget = std::min<uint64_t>(plan_.usable_vram_budget, min_free_pre);
        const uint64_t base_used = plan_.total_vram_used_bytes + actual_extra_wo_bytes + extra_reserved;
        const uint64_t spare_vram = (base_budget > base_used) ? (base_budget - base_used) : 0ull;
        while (want_slack > kPrefillChunkSize) {
          const uint64_t extra_swa_bytes = static_cast<uint64_t>(want_slack - kPrefillChunkSize) *
                                           swa_kv_row_bytes_per_rank *
                                           static_cast<uint64_t>(max_slots_);
          const uint64_t act_guard = static_cast<uint64_t>(want_slack) * per_tok_bytes + (512ull << 20);
          if (spare_vram >= extra_swa_bytes + act_guard) break;
          want_slack = std::max(kPrefillChunkSize, (want_slack / 2) & ~63);
        }
        swa_slack = want_slack;
      }
      uniform_swa_ring_cap_ = std::min(cfg_.max_context, uniform_swa_win_ + swa_slack);
      uniform_swa_slot_stride_ = uniform_swa_ring_cap_ + kMaxSpecWindow + 8;
    }
    uniform_glob_slot_stride_ = cfg_.max_context + kMaxSpecWindow + 8;

    // Upload sharded model weights & allocate KV caches IN PARALLEL on BOTH GPUs!
    exec_->run_both([&](int r) {
      init_rank_weights_and_kv(r, fw);
    });

    // Dynamically size `max_batch_` from minimum free VRAM across BOTH GPUs (reserving post-engine DFlash/Vision)!
    size_t min_free = SIZE_MAX;
    exec_->run_both([&](int r) {
      size_t fb = 0, tb = 0;
      AXD_TP2_CK(cudaMemGetInfo(&fb, &tb));
      rank_free_after_weights_[r] = fb;
    });
    min_free = std::min(rank_free_after_weights_[0], rank_free_after_weights_[1]);
    const size_t reserve_b = static_cast<size_t>(cfg_.reserved_vram_after_engine) + (512ull << 20);
    const size_t avail_ws = (min_free > reserve_b) ? (min_free - reserve_b) : (128ull << 20);
    const int desired_mb = (env_max_batch > 0) ? env_max_batch : (max_slots_ > 1 ? 1024 : 4096);
    int chosen_mb = kPrefillChunkSize;
    for (int cand : {4096, 2048, 1024, 512, 256}) {
      if (cand <= desired_mb && static_cast<size_t>(cand) * per_tok_bytes <= avail_ws) {
        chosen_mb = cand;
        break;
      }
    }
    if (env_max_batch > 0) chosen_mb = std::min(chosen_mb, env_max_batch);
    if (has_swa_layers_ && !use_paged_kv_) {
      chosen_mb = std::min(chosen_mb, std::max(kPrefillChunkSize, swa_slack));
    }
    max_batch_ = (env_max_batch > 0 && env_max_batch < kPrefillChunkSize)
                     ? std::max(64, chosen_mb)
                     : std::max(kPrefillChunkSize, chosen_mb);
    stats_.max_batch = max_batch_;

    // Reserve full `kMaxBatchTokens` (256) logit rows when free VRAM allows (`~100 MiB/GPU`),
    // so `T > 0` Batched DFlash at `C = 16 (M = 256)` runs cleanly without hitting `logit_row_cap_`!
    const size_t full_logits_b = static_cast<size_t>(kMaxBatchTokens) *
                                 static_cast<size_t>(std::max(ranks_[0].v_local, ranks_[1].v_local)) * sizeof(float);
    if (max_slots_ > 1) {
      logit_row_cap_ = (avail_ws > full_logits_b * 3u) ? kMaxBatchTokens : std::min(kMaxBatchTokens, 64);
    } else {
      logit_row_cap_ = kMaxSpecWindow;
    }
    last_shard_mass0_.assign(static_cast<size_t>(logit_row_cap_), 0.0);
    last_shard_mass1_.assign(static_cast<size_t>(logit_row_cap_), 0.0);

    // Tier-3 Collective DMA staging sizing (Graph-Capturable 4-slot P2P DMA OR 4-slot Host-DMA!)
    bulk_max_cols_ = std::max({spec_.n_embd, max_q_local_, spec_.n_embd / 2});

    // Allocate shared pinned host embedding staging buffer
    h_embd_stage_cap_ = max_batch_;
    AXD_TP2_CK(cudaSetDevice(ranks_[0].dev));
    AXD_TP2_CK(cudaHostAlloc(&h_embd_stage_pin_,
                             static_cast<size_t>(h_embd_stage_cap_) * spec_.n_embd * sizeof(float),
                             cudaHostAllocPortable));
    const size_t dma_elem_b = tp_exact_wire_f32_ ? sizeof(float) : sizeof(__half);
    if (!use_p2p_) {
      // Rotating 4-slot Hardware DMA host buffers (`23.5/26.3 GB/s` full-duplex PCIe 4.0 x16, Graph-capturable!).
      // Try `min(max_batch_, 2048)` (1-pass M=2048 prefill, ~220 MiB pinned); gracefully halve on low-RAM hosts.
      const int min_dma_rows = std::min(256, max_batch_);
      int try_rows = std::min(max_batch_, tp_exact_wire_f32_ ? 512 : 2048);
      bool alloc_ok = false;
      while (try_rows >= min_dma_rows && !alloc_ok) {
        const size_t max_el = static_cast<size_t>(try_rows) * static_cast<size_t>(bulk_max_cols_);
        const size_t sc_cnt = std::max<size_t>(static_cast<size_t>(try_rows), (max_el + 127ULL) >> 7);
        const size_t sb = kern::tp2::tp2_align256(max_el * dma_elem_b) + kern::tp2::tp2_align256(sc_cnt * sizeof(float));
        bool ok = true;
        for (int s = 0; s < kern::tp2::kLl128RingSlots && ok; ++s) {
          for (int r = 0; r < 2 && ok; ++r) {
            if (cudaHostAlloc(&h_dma_buf_[s][r], sb, cudaHostAllocPortable) != cudaSuccess) {
              (void)cudaGetLastError();
              ok = false;
            }
          }
        }
        if (ok) {
          dma_max_rows_ = try_rows;
          dma_slot_bytes_ = sb;
          alloc_ok = true;
        } else {
          for (int s = 0; s < kern::tp2::kLl128RingSlots; ++s) {
            for (int r = 0; r < 2; ++r) {
              if (h_dma_buf_[s][r]) { (void)cudaFreeHost(h_dma_buf_[s][r]); h_dma_buf_[s][r] = nullptr; }
            }
          }
          try_rows >>= 1;
        }
      }
      if (!alloc_ok) vx::fail("Fitq1Tp2Backend: failed to allocate pinned Host-DMA ring buffers");
    } else {
      // Rotating 4-slot Direct Peer VRAM DMA buffers (`cudaMemcpyPeerAsync` + 1-thread VRAM flag, Graph-capturable!).
      const int min_dma_rows = std::min(256, max_batch_);
      int try_rows = std::min(max_batch_, tp_exact_wire_f32_ ? 512 : ((avail_ws >= (2ull << 30)) ? 2048 : 1024));
      bool alloc_ok = false;
      while (try_rows >= min_dma_rows && !alloc_ok) {
        const size_t max_el = static_cast<size_t>(try_rows) * static_cast<size_t>(bulk_max_cols_);
        const size_t sc_cnt = std::max<size_t>(static_cast<size_t>(try_rows), (max_el + 127ULL) >> 7);
        const size_t sb = kern::tp2::tp2_align256(max_el * dma_elem_b) + kern::tp2::tp2_align256(sc_cnt * sizeof(float));
        std::atomic<bool> ok{true};
        exec_->run_both([&](int r) {
          auto& rs = ranks_[r];
          if (cudaMalloc(&rs.d_dma_tx, sb) != cudaSuccess) {
            (void)cudaGetLastError();
            ok.store(false, std::memory_order_relaxed);
            return;
          }
          for (int s = 0; s < kern::tp2::kLl128RingSlots; ++s) {
            if (cudaMalloc(&rs.d_p2p_rx[s], sb) != cudaSuccess) {
              (void)cudaGetLastError();
              ok.store(false, std::memory_order_relaxed);
              return;
            }
          }
        });
        if (ok.load(std::memory_order_acquire)) {
          dma_max_rows_ = try_rows;
          dma_slot_bytes_ = sb;
          alloc_ok = true;
        } else {
          exec_->run_both([&](int r) {
            auto& rs = ranks_[r];
            if (rs.d_dma_tx) { (void)cudaFree(rs.d_dma_tx); rs.d_dma_tx = nullptr; }
            for (int s = 0; s < kern::tp2::kLl128RingSlots; ++s) {
              if (rs.d_p2p_rx[s]) { (void)cudaFree(rs.d_p2p_rx[s]); rs.d_p2p_rx[s] = nullptr; }
            }
          });
          try_rows >>= 1;
        }
      }
      if (!alloc_ok) vx::fail("Fitq1Tp2Backend: failed to allocate P2P DMA ring buffers");
    }

    // Allocate activation & sampler workspaces on BOTH GPUs
    exec_->run_both([&](int r) {
      init_rank_workspace(r);
      if (is_fitq2_) {
        vx::dense_fitq2::prealloc_fitq2_scratch(ranks_[r].compute_stream);
      } else {
        const int max_k_r = std::max({spec_.n_embd, max_q_full_, max_n_ff_local_});
        vx::dense_fitq1::prealloc_m5_fitq1_imma4_scratch(
            max_batch_, max_k_r, ranks_[r].compute_stream,
            /*alloc_imma4=*/(cfg_.allow_imma && !cfg_.exact_fp32_fitq), /*large_splitk=*/true);
      }
#if defined(CX_ARCH_PACK_HOPPER)
      vx::arch::hopper::prealloc_hopper_fa3_splitkv_scratch(ranks_[r].dev, ranks_[r].compute_stream);
#endif
    });

    const char* wo_mode_lbl = any_wo_replicated_
                                  ? "replicated+AG1"
                                  : (shard_meta_[0].wo_row_sharded ? "row-sharded+AG2" : "col-sharded+AR");
    const char* wire_lbl = tp_exact_wire_f32_
                               ? (use_p2p_ ? "3Tier-P2P-F32(exact)" : "3Tier-Host-F32(exact)")
                               : (tp_wire_i8_
                                      ? (use_p2p_ ? "3Tier-P2P-I8(blk128)" : "3Tier-Host-I8(blk128)")
                                      : (use_p2p_ ? "3Tier-P2P-F16(1CTA+Bounded+DMA)" : "3Tier-Host-F16(1CTA+DMA)"));
    std::printf("[TP2-FITQ1] Ready on GPUs (%d, %d) | Link=%s | Wire=%s | KV=%s(%s) | WoMode=%s | FFN=%d+%d | Vocab=%d+%d | max_batch=%d | free=%.2f/%.2f GiB\n",
                ranks_[0].dev, ranks_[1].dev,
                link_label_.c_str(),
                wire_lbl,
                kv_fp4_ ? "FP4" : (kv_int8_ ? "INT8" : "FP16"),
                shard_meta_[0].kv_sharded ? "sharded-2x" : "replicated",
                wo_mode_lbl,
                shard_meta_[0].ffn_n[0], shard_meta_[0].ffn_n[1],
                ranks_[0].v_local, ranks_[1].v_local,
                max_batch_,
                rank_free_after_ws_[0] / 1073741824.0,
                rank_free_after_ws_[1] / 1073741824.0);
  }

  void rollback_peer_access() noexcept {
    for (int r = 0; r < 2; ++r) {
      if (peer_lease_held_[r]) {
        axd::multi::release_peer_access(ranks_[r].dev, ranks_[1 - r].dev);
        peer_lease_held_[r] = false;
      }
    }
  }

  void probe_and_configure_link() {
    use_p2p_ = false;
    p2p_is_nvlink_ = false;
    p2p_bi_gbs_ = 0.0;
    link_label_ = tp_wire_i8_ ? "PCIe-Host-DMA-I8" : "PCIe-Host-DMA";
    if (cfg_.tp_link_mode == plan::TpLinkMode::Host) {
      return;
    }

    const bool force_p2p = (cfg_.tp_link_mode == plan::TpLinkMode::P2P ||
                            cfg_.tp_link_mode == plan::TpLinkMode::PcieP2P);
    const auto link_dec = vx::multi::probe_live_pair_link(
        ranks_[0].dev, ranks_[1].dev, /*p2p_force_on=*/force_p2p, /*p2p_force_off=*/false);
    if (!link_dec.allow_bar1_p2p) {
      if (force_p2p) {
        vx::fail("Fitq1Tp2Backend: --tp-link {} requested for GPUs ({},{}), but unsafe/unsupported ({})",
                 (cfg_.tp_link_mode == plan::TpLinkMode::PcieP2P) ? "pcie" : "p2p",
                 ranks_[0].dev, ranks_[1].dev, link_dec.reason);
      }
      std::fprintf(stderr,
                   "[TP2] GPUs (%d,%d): %s -> using %s\n",
                   ranks_[0].dev, ranks_[1].dev, link_dec.reason, link_label_.c_str());
      return;
    }

    std::atomic<bool> peer_enabled{true};
    exec_->run_both([&](int r) {
      if (axd::multi::acquire_peer_access(ranks_[r].dev, ranks_[1 - r].dev)) {
        peer_lease_held_[r] = true;
      } else {
        peer_enabled.store(false, std::memory_order_relaxed);
      }
    });
    if (!peer_enabled.load(std::memory_order_acquire)) {
      rollback_peer_access();
      if (cfg_.tp_link_mode == plan::TpLinkMode::P2P) {
        vx::fail("Fitq1Tp2Backend: --tp-link p2p requested, but cudaDeviceEnablePeerAccess failed");
      }
      return;
    }

    // Hardened 2-Stage Live P2P Verification (1.0s hardware watchdog on EVERY step, zero false positives!):
    //   Stage 1A: 1-CTA 4,096-elem BAR1 Direct-Push AllReduce (flag visibility + exact rank parity)
    //   Stage 1B: Bounded-CTA (<=16) 32,768-elem BAR1 AllReduce + AllGather (concurrent BAR1 stress!)
    //   Stage 2 : Bidirectional 8 MiB cudaMemcpyPeerAsync + 1-thread VRAM flag + bit-exact verify + >= 6 GB/s floor!
    constexpr int kProbeN1 = 4096;
    constexpr int kProbeM2 = 16;
    constexpr int kProbeD2 = 2048;
    constexpr int kProbeN2 = kProbeM2 * kProbeD2;  // 32,768 elems
    constexpr int kProbeDLoc2 = kProbeD2 / 2;      // 1,024 elems
    constexpr size_t kDmaProbeBytes = 8ULL * 1024ULL * 1024ULL;
    constexpr size_t kDmaProbeWords = kDmaProbeBytes / sizeof(uint32_t);
    constexpr unsigned long long kProbeTimeoutNs = 1000ULL * 1000ULL * 1000ULL;  // 1.0s watchdog

    const auto probe_lo = kern::tp2::Ll128RingLayout::make_sized(kProbeN2, tp_exact_wire_f32_);
    const int probe_grid = std::max(1, std::min(16, min_sm_count_));

    uint8_t* d_probe_inbox[2] = {nullptr, nullptr};
    float* d_in[2] = {nullptr, nullptr};
    float* d_out[2] = {nullptr, nullptr};
    uint32_t* d_dma_src[2] = {nullptr, nullptr};
    uint32_t* d_dma_dst[2] = {nullptr, nullptr};

    std::vector<float> h_in0(kProbeN2), h_in1(kProbeN2), h_out0(kProbeN2), h_out1(kProbeN2);
    for (int i = 0; i < kProbeN2; ++i) {
      const float mul = ((i / 2048) % 3 == 0) ? 50.0f : (((i / 2048) % 3 == 1) ? 0.01f : 1.0f);
      h_in0[static_cast<size_t>(i)] = static_cast<float>((i % 37) - 18) * 0.25f * mul;
      h_in1[static_cast<size_t>(i)] = static_cast<float>((i % 29) - 14) * 0.5f * mul;
    }
    std::vector<uint32_t> h_pat0(kDmaProbeWords), h_pat1(kDmaProbeWords), h_got0(kDmaProbeWords), h_got1(kDmaProbeWords);
    for (size_t i = 0; i < kDmaProbeWords; ++i) {
      h_pat0[i] = static_cast<uint32_t>(i * 2654435761u ^ 0xA5A51234u);
      h_pat1[i] = static_cast<uint32_t>(i * 2246822519u ^ 0x5A5A9876u);
    }

    uint32_t h_to[2] = {1u, 1u};
    bool probe_ok = true;
    double measured_bi_gbs = 0.0;
    std::string fail_reason;

    try {
      exec_->run_both([&](int r) {
        auto& rs = ranks_[r];
        AXD_TP2_CK(cudaMalloc(&d_probe_inbox[r], probe_lo.p2p_inbox_bytes()));
        AXD_TP2_CK(cudaMemset(d_probe_inbox[r], 0, probe_lo.p2p_inbox_bytes()));
        AXD_TP2_CK(cudaMalloc(&rs.d_p2p_flags, static_cast<size_t>(kern::tp2::kLl128RingSlots) * sizeof(kern::tp2::Ll128Flag)));
        AXD_TP2_CK(cudaMemset(rs.d_p2p_flags, 0, static_cast<size_t>(kern::tp2::kLl128RingSlots) * sizeof(kern::tp2::Ll128Flag)));
        AXD_TP2_CK(cudaMalloc(&d_in[r], kProbeN2 * sizeof(float)));
        AXD_TP2_CK(cudaMalloc(&d_out[r], kProbeN2 * sizeof(float)));
        AXD_TP2_CK(cudaMemcpy(d_in[r], (r == 0) ? h_in0.data() : h_in1.data(),
                              kProbeN2 * sizeof(float), cudaMemcpyHostToDevice));
        AXD_TP2_CK(cudaMalloc(&d_dma_src[r], kDmaProbeBytes));
        AXD_TP2_CK(cudaMalloc(&d_dma_dst[r], kDmaProbeBytes));
        AXD_TP2_CK(cudaMemcpy(d_dma_src[r], (r == 0) ? h_pat0.data() : h_pat1.data(),
                              kDmaProbeBytes, cudaMemcpyHostToDevice));
        AXD_TP2_CK(cudaMemset(d_dma_dst[r], 0, kDmaProbeBytes));
        kern::tp2::k_tp2_clear_timeout<<<1, 1, 0, rs.compute_stream>>>(rs.d_timeout_flag);
        kern::tp2::k_tp2_bump_epoch<<<1, 1, 0, rs.compute_stream>>>(rs.d_epoch);
        AXD_TP2_CK(cudaStreamSynchronize(rs.compute_stream));
      });

      // Stage 1A: 1-CTA 4,096-elem BAR1 Direct-Push AllReduce (sid = 0)
      exec_->run_both([&](int r) {
        auto& rs = ranks_[r];
        kern::tp2::launch_tp2_bounded_allreduce(
            /*is_host_ring=*/false, tp_exact_wire_f32_, /*add_to_dst=*/false, /*grid=*/1,
            d_probe_inbox[1 - r], d_probe_inbox[r], probe_lo, r, rs.d_epoch, 0,
            d_in[r], d_out[r], kProbeN1, rs.d_timeout_flag, rs.compute_stream, kProbeTimeoutNs);
        AXD_TP2_CK(cudaMemcpyAsync(&h_to[r], rs.d_timeout_flag, sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, rs.compute_stream));
        AXD_TP2_CK(cudaMemcpyAsync((r == 0) ? h_out0.data() : h_out1.data(), d_out[r],
                                   kProbeN1 * sizeof(float), cudaMemcpyDeviceToHost, rs.compute_stream));
        AXD_TP2_CK(cudaStreamSynchronize(rs.compute_stream));
      });
      if (h_to[0] != 0u || h_to[1] != 0u) {
        probe_ok = false;
        fail_reason = "Stage1A 1-CTA BAR1 AllReduce timed out";
      }
      for (int i = 0; probe_ok && i < kProbeN1; ++i) {
        const float exp_v = h_in0[static_cast<size_t>(i)] + h_in1[static_cast<size_t>(i)];
        const float tol = std::max(2e-2f, std::fabs(exp_v) * 5e-3f);
        if (std::fabs(h_out0[static_cast<size_t>(i)] - exp_v) > tol ||
            h_out0[static_cast<size_t>(i)] != h_out1[static_cast<size_t>(i)]) {
          probe_ok = false;
          fail_reason = "Stage1A 1-CTA BAR1 AllReduce mismatch";
        }
      }

      // Stage 1B: Multi-CTA (<=16) 32,768-elem BAR1 AllReduce (sid = 1) + AllGather (sid = 2)
      if (probe_ok) {
        exec_->run_both([&](int r) {
          auto& rs = ranks_[r];
          kern::tp2::launch_tp2_bounded_allreduce(
              /*is_host_ring=*/false, tp_exact_wire_f32_, /*add_to_dst=*/false, probe_grid,
              d_probe_inbox[1 - r], d_probe_inbox[r], probe_lo, r, rs.d_epoch, 1,
              d_in[r], d_out[r], kProbeN2, rs.d_timeout_flag, rs.compute_stream, kProbeTimeoutNs);
          AXD_TP2_CK(cudaMemcpyAsync(&h_to[r], rs.d_timeout_flag, sizeof(uint32_t),
                                     cudaMemcpyDeviceToHost, rs.compute_stream));
          AXD_TP2_CK(cudaMemcpyAsync((r == 0) ? h_out0.data() : h_out1.data(), d_out[r],
                                     kProbeN2 * sizeof(float), cudaMemcpyDeviceToHost, rs.compute_stream));
          AXD_TP2_CK(cudaStreamSynchronize(rs.compute_stream));
        });
        if (h_to[0] != 0u || h_to[1] != 0u) {
          probe_ok = false;
          fail_reason = "Stage1B multi-CTA BAR1 AllReduce timed out";
        }
        for (int i = 0; probe_ok && i < kProbeN2; ++i) {
          const float exp_v = h_in0[static_cast<size_t>(i)] + h_in1[static_cast<size_t>(i)];
          const float tol = std::max(2e-2f, std::fabs(exp_v) * 5e-3f);
          if (std::fabs(h_out0[static_cast<size_t>(i)] - exp_v) > tol ||
              h_out0[static_cast<size_t>(i)] != h_out1[static_cast<size_t>(i)]) {
            probe_ok = false;
            fail_reason = "Stage1B multi-CTA BAR1 AllReduce mismatch";
          }
        }
      }
      if (probe_ok) {
        exec_->run_both([&](int r) {
          auto& rs = ranks_[r];
          kern::tp2::launch_tp2_bounded_allgather(
              /*is_host_ring=*/false, tp_exact_wire_f32_, probe_grid,
              d_probe_inbox[1 - r], d_probe_inbox[r], probe_lo, r, rs.d_epoch, 2,
              d_in[r], d_out[r], kProbeM2, kProbeDLoc2, rs.d_timeout_flag, rs.compute_stream, kProbeTimeoutNs);
          AXD_TP2_CK(cudaMemcpyAsync(&h_to[r], rs.d_timeout_flag, sizeof(uint32_t),
                                     cudaMemcpyDeviceToHost, rs.compute_stream));
          AXD_TP2_CK(cudaMemcpyAsync((r == 0) ? h_out0.data() : h_out1.data(), d_out[r],
                                     kProbeN2 * sizeof(float), cudaMemcpyDeviceToHost, rs.compute_stream));
          AXD_TP2_CK(cudaStreamSynchronize(rs.compute_stream));
        });
        if (h_to[0] != 0u || h_to[1] != 0u) {
          probe_ok = false;
          fail_reason = "Stage1B multi-CTA BAR1 AllGather timed out";
        }
        for (int m = 0; probe_ok && m < kProbeM2; ++m) {
          for (int c = 0; probe_ok && c < kProbeDLoc2; ++c) {
            const size_t src_i = static_cast<size_t>(m * kProbeDLoc2 + c);
            const size_t dst0 = static_cast<size_t>(m * kProbeD2 + c);
            const size_t dst1 = static_cast<size_t>(m * kProbeD2 + kProbeDLoc2 + c);
            const float tol0 = std::max(2e-2f, std::fabs(h_in0[src_i]) * 5e-3f);
            const float tol1 = std::max(2e-2f, std::fabs(h_in1[src_i]) * 5e-3f);
            if (std::fabs(h_out0[dst0] - h_in0[src_i]) > tol0 ||
                std::fabs(h_out0[dst1] - h_in1[src_i]) > tol1 ||
                h_out0[dst0] != h_out1[dst0] || h_out0[dst1] != h_out1[dst1]) {
              probe_ok = false;
              fail_reason = "Stage1B multi-CTA BAR1 AllGather mismatch";
            }
          }
        }
      }

      // Stage 2: Bidirectional 8 MiB UVA P2P `cudaMemcpyAsync(D2D)` (Graph-Capturable!) + 1-thread VRAM flag + bit-exact verify + BW floor
      if (probe_ok) {
        // Warmup (sid = 0, slot = 0)
        exec_->run_both([&](int r) {
          auto& rs = ranks_[r];
          auto& peer = ranks_[1 - r];
          AXD_TP2_CK(cudaMemcpyAsync(d_dma_dst[1 - r], d_dma_src[r],
                                     kDmaProbeBytes, cudaMemcpyDeviceToDevice, rs.compute_stream));
          kern::tp2::k_tp2_p2p_dma_sig_wait<<<1, 1, 0, rs.compute_stream>>>(
              peer.d_p2p_flags + 0, rs.d_p2p_flags + 0, rs.d_epoch, 0, rs.d_timeout_flag, kProbeTimeoutNs);
          AXD_TP2_CK(cudaStreamSynchronize(rs.compute_stream));
        });
        constexpr int kBwIters = 4;
        const auto t_bw0 = std::chrono::steady_clock::now();
        exec_->run_both([&](int r) {
          auto& rs = ranks_[r];
          auto& peer = ranks_[1 - r];
          for (int it = 0; it < kBwIters; ++it) {
            const int sid = 1 + it;
            const int slot = sid & (kern::tp2::kLl128RingSlots - 1);
            AXD_TP2_CK(cudaMemcpyAsync(d_dma_dst[1 - r], d_dma_src[r],
                                       kDmaProbeBytes, cudaMemcpyDeviceToDevice, rs.compute_stream));
            kern::tp2::k_tp2_p2p_dma_sig_wait<<<1, 1, 0, rs.compute_stream>>>(
                peer.d_p2p_flags + slot, rs.d_p2p_flags + slot, rs.d_epoch, sid,
                rs.d_timeout_flag, kProbeTimeoutNs);
          }
          AXD_TP2_CK(cudaStreamSynchronize(rs.compute_stream));
        });
        const auto t_bw1 = std::chrono::steady_clock::now();
        const double bw_sec = std::chrono::duration<double>(t_bw1 - t_bw0).count();
        measured_bi_gbs = (bw_sec > 1e-6) ? ((2.0 * static_cast<double>(kDmaProbeBytes) * kBwIters) / bw_sec / 1e9) : 0.0;

        exec_->run_both([&](int r) {
          auto& rs = ranks_[r];
          AXD_TP2_CK(cudaMemcpyAsync(&h_to[r], rs.d_timeout_flag, sizeof(uint32_t),
                                     cudaMemcpyDeviceToHost, rs.compute_stream));
          AXD_TP2_CK(cudaMemcpyAsync((r == 0) ? h_got0.data() : h_got1.data(), d_dma_dst[r],
                                     kDmaProbeBytes, cudaMemcpyDeviceToHost, rs.compute_stream));
          AXD_TP2_CK(cudaStreamSynchronize(rs.compute_stream));
        });
        if (h_to[0] != 0u || h_to[1] != 0u) {
          probe_ok = false;
          fail_reason = "Stage2 bidirectional cudaMemcpyPeerAsync flag timed out";
        } else if (h_got0 != h_pat1 || h_got1 != h_pat0) {
          probe_ok = false;
          fail_reason = "Stage2 bidirectional cudaMemcpyPeerAsync payload mismatch";
        } else if (measured_bi_gbs < 6.0) {
          probe_ok = false;
          fail_reason = std::format("Stage2 bidirectional P2P BW {:.1f} GB/s < 6.0 GB/s safety floor", measured_bi_gbs);
        }
      }
    } catch (const std::exception& e) {
      probe_ok = false;
      fail_reason = e.what();
    } catch (...) {
      probe_ok = false;
      fail_reason = "unknown CUDA exception during P2P probe";
    }

    // Free all temporary probe buffers and reset epoch/timeout/flags cleanly on BOTH ranks.
    exec_->run_both([&](int r) {
      auto& rs = ranks_[r];
      if (rs.compute_stream) (void)cudaStreamSynchronize(rs.compute_stream);
      if (d_probe_inbox[r]) (void)cudaFree(d_probe_inbox[r]);
      if (d_in[r]) (void)cudaFree(d_in[r]);
      if (d_out[r]) (void)cudaFree(d_out[r]);
      if (d_dma_src[r]) (void)cudaFree(d_dma_src[r]);
      if (d_dma_dst[r]) (void)cudaFree(d_dma_dst[r]);
      (void)cudaMemset(rs.d_epoch, 0, sizeof(uint32_t));
      (void)cudaMemset(rs.d_timeout_flag, 0, sizeof(uint32_t));
      if (rs.d_p2p_flags) {
        if (probe_ok) {
          (void)cudaMemset(rs.d_p2p_flags, 0, static_cast<size_t>(kern::tp2::kLl128RingSlots) * sizeof(kern::tp2::Ll128Flag));
        } else {
          (void)cudaFree(rs.d_p2p_flags);
          rs.d_p2p_flags = nullptr;
        }
      }
      (void)cudaGetLastError();
    });

    if (!probe_ok) {
      rollback_peer_access();
      if (cfg_.tp_link_mode == plan::TpLinkMode::P2P) {
        vx::fail("Fitq1Tp2Backend: --tp-link p2p live P2P verification failed ({})", fail_reason);
      }
      std::printf("[TP2-FITQ1] Direct P2P verification failed (%s) -> safely using 3-Tier PCIe Host-DMA\n",
                  fail_reason.c_str());
      return;
    }

    // Accurate NVLink vs PCIe P2P classification (NVML direct topology OR >= 40 GB/s real bidirectional BW!)
    p2p_bi_gbs_ = measured_bi_gbs;
    p2p_is_nvlink_ = vx::probe::all_pairs_nvlink({ranks_[0].dev, ranks_[1].dev}) || (p2p_bi_gbs_ >= 40.0);
    p2p_bounded_max_elems_ = tp_exact_wire_f32_
                                 ? (p2p_is_nvlink_ ? kern::tp2::kNvLinkP2pBoundedF32MaxElems
                                                   : kern::tp2::kPcieP2pBoundedF32MaxElems)
                                 : (p2p_is_nvlink_ ? kern::tp2::kNvLinkP2pBoundedMaxElems
                                                   : kern::tp2::kPcieP2pBoundedMaxElems);
    p2p_cta_cap_ = std::max(1, std::min(min_sm_count_, p2p_is_nvlink_ ? kern::tp2::kNvLinkP2pCtaCap
                                                                      : kern::tp2::kPcieP2pCtaCap));
    if (const char* e = std::getenv("AXD_TP2_P2P_CTA_CAP"); e && *e) {
      p2p_cta_cap_ = std::clamp(std::atoi(e), 1, std::min(min_sm_count_, kern::tp2::kNvLinkP2pCtaCap));
    }
    if (const char* e = std::getenv("AXD_TP2_P2P_1CTA_MAX"); e && *e) {
      p2p_1cta_max_elems_ = std::clamp(std::atoi(e), 0, p2p_bounded_max_elems_);
    }

    // Allocate compact right-sized permanent P2P inbox (1 MiB/GPU on PCIe P2P, 4 MiB/GPU on NVLink!).
    ll128_lo_ = kern::tp2::Ll128RingLayout::make_sized(p2p_bounded_max_elems_, tp_exact_wire_f32_);
    exec_->run_both([&](int r) {
      auto& rs = ranks_[r];
      AXD_TP2_CK(cudaMalloc(&rs.d_p2p_inbox, ll128_lo_.p2p_inbox_bytes()));
      AXD_TP2_CK(cudaMemset(rs.d_p2p_inbox, 0, ll128_lo_.p2p_inbox_bytes()));
    });

    use_p2p_ = true;
    link_label_ = std::format("{}({:.1f} GB/s)", p2p_is_nvlink_ ? "NVLink-P2P" : "PCIe-P2P", p2p_bi_gbs_);
  }

  void init_rank_weights_and_kv(int r, const fitq::Fitq1DenseWeights& fw) {
    auto& rs = ranks_[r];
    rs.d_output_norm = tp2_upload_f32_slice(fw.output_norm, 0, static_cast<int>(fw.output_norm.size()));
    rs.d_output_norm_bias = tp2_upload_f32_slice(fw.output_norm_bias, 0, static_cast<int>(fw.output_norm_bias.size()));

    const bool keep_full_here = keep_full_head_on_rank0_ && (r == 0 || max_slots_ > 1);
    if (keep_full_here) {
      // Upload full contiguous LM head ONCE on this rank; alias `head_shard` directly into `head_full` when contiguous!
      // Note: FITQ 2.0 packed matrices are input_major `[K/16, V/16, W]` (not row-prefix contiguous), so slice explicitly.
      rs.head_full = upload_fitq1_row_slice(fw.head, 0, spec_.n_vocab);
      if (r == 0 && (rs.head_full.is_plain8 || rs.head_full.is_exact || !rs.head_full.is_fitq2)) {
        rs.head_shard = rs.head_full;
        rs.head_shard.nrows = rs.v_local;
        rs.head_shard.owns_data = false;
        rs.head_shard.owns_sign_in = false;
      } else if (rs.head_full.is_plain8 && rs.head_full.rot_out <= 1) {
        rs.head_shard = rs.head_full;
        rs.head_shard.nrows = rs.v_local;
        rs.head_shard.d_u8 = rs.head_full.d_u8 + static_cast<size_t>(rs.v0) * static_cast<size_t>(rs.head_full.ncols);
        if (rs.head_full.is_fitq2) {
          rs.head_shard.d_s_row_f32 = rs.head_full.d_s_row_f32 + rs.v0;
        } else {
          rs.head_shard.d_s_row = rs.head_full.d_s_row + rs.v0;
        }
        rs.head_shard.owns_data = false;
        rs.head_shard.owns_sign_in = false;
      } else {
        rs.head_shard = upload_fitq1_row_slice(fw.head, rs.v0, rs.v_local);
      }
    } else {
      rs.head_shard = upload_fitq1_row_slice(fw.head, rs.v0, rs.v_local);
    }

    rs.layers.resize(static_cast<size_t>(spec_.n_layer));
    std::vector<Tp2KvCommitDesc> h_kv_descs(static_cast<size_t>(spec_.n_layer));

    for (int l = 0; l < spec_.n_layer; ++l) {
      const auto& ls = spec_.layers[static_cast<size_t>(l)];
      const auto& lw = fw.layers[static_cast<size_t>(l)];
      const auto& sm = shard_meta_[static_cast<size_t>(l)];
      auto& rt = rs.layers[static_cast<size_t>(l)];

      rt.d_attn_norm = tp2_upload_f32_slice(lw.attn_norm, 0, static_cast<int>(lw.attn_norm.size()));
      rt.d_attn_norm_bias = tp2_upload_f32_slice(lw.attn_norm_bias, 0, static_cast<int>(lw.attn_norm_bias.size()));
      rt.d_q_norm = tp2_upload_f32_slice(lw.q_norm, 0, static_cast<int>(lw.q_norm.size()));
      rt.d_k_norm = tp2_upload_f32_slice(lw.k_norm, 0, static_cast<int>(lw.k_norm.size()));
      rt.d_post_attn_norm = tp2_upload_f32_slice(lw.post_attn_norm, 0, static_cast<int>(lw.post_attn_norm.size()));
      rt.d_ffn_norm = tp2_upload_f32_slice(lw.ffn_norm, 0, static_cast<int>(lw.ffn_norm.size()));
      rt.d_ffn_norm_bias = tp2_upload_f32_slice(lw.ffn_norm_bias, 0, static_cast<int>(lw.ffn_norm_bias.size()));
      rt.d_post_ffn_norm = tp2_upload_f32_slice(lw.post_ffn_norm, 0, static_cast<int>(lw.post_ffn_norm.size()));
      if (lw.has_layer_scalar) rt.d_layer_scalar = tp2_upload_array(&lw.layer_scalar, 1);

      const int q_off = r * sm.q_local;
      const int kv_off = sm.kv_sharded ? (r * sm.kv_local) : 0;
      if (!lw.bq.empty()) rt.d_bq = tp2_upload_f32_slice(lw.bq, q_off, sm.q_local);
      if (!lw.bk.empty()) rt.d_bk = tp2_upload_f32_slice(lw.bk, kv_off, sm.kv_local);
      if (!lw.bv.empty()) rt.d_bv = tp2_upload_f32_slice(lw.bv, kv_off, sm.kv_local);
      if (!lw.bo.empty()) {
        if (sm.wo_replicated) {
          rt.d_bo = tp2_upload_f32_slice(lw.bo, 0, spec_.n_embd);
        } else if (sm.wo_row_sharded) {
          rt.d_bo = tp2_upload_f32_slice(lw.bo, r * sm.wo_out_half, sm.wo_out_half);
        } else if (r == 0) {
          rt.d_bo = tp2_upload_f32_slice(lw.bo, 0, spec_.n_embd);
        }
      }

      // RoPE custom inv_freq tables (Linear / YaRN / LongRoPE)
      if (ls.rope_dim > 0 && ls.rope_base > 0.0f &&
          ls.rope_scaling_kind != model::RopeScalingKind::None &&
          ls.rope_scaling_kind != model::RopeScalingKind::Llama3) {
        const int half = ls.rope_dim / 2;
        std::vector<float> inv_short(static_cast<size_t>(half), 0.0f);
        auto fill_scaled = [&](const std::vector<float>& factors, float uniform_f, std::vector<float>& out_v) {
          for (int i = 0; i < half; ++i) {
            const double base_inv = std::pow(static_cast<double>(ls.rope_base), -2.0 * i / ls.rope_dim);
            const double f = (!factors.empty() && static_cast<size_t>(i) < factors.size())
                                 ? static_cast<double>(factors[static_cast<size_t>(i)])
                                 : static_cast<double>(uniform_f);
            out_v[static_cast<size_t>(i)] = static_cast<float>(base_inv / std::max(1e-6, f));
          }
        };
        if (ls.rope_scaling_kind == model::RopeScalingKind::Linear) {
          fill_scaled({}, ls.rope_llama3_factor, inv_short);
          rt.d_rope_inv_freq_short = tp2_upload_array(inv_short.data(), inv_short.size());
        } else if (ls.rope_scaling_kind == model::RopeScalingKind::YaRN) {
          const double pi2 = 6.28318530717958647692;
          const double orig = static_cast<double>(std::max(1, ls.rope_llama3_orig_ctx));
          const double factor = std::max(1.0, static_cast<double>(ls.rope_llama3_factor));
          const double lo = std::max(0.0, std::floor(ls.rope_dim * std::log(orig / (ls.rope_yarn_beta_fast * pi2)) /
                                                     (2.0 * std::log(static_cast<double>(ls.rope_base)))));
          const double hi = std::min(static_cast<double>(half - 1),
                                     std::ceil(ls.rope_dim * std::log(orig / (ls.rope_yarn_beta_slow * pi2)) /
                                               (2.0 * std::log(static_cast<double>(ls.rope_base)))));
          for (int i = 0; i < half; ++i) {
            const double fi = std::pow(static_cast<double>(ls.rope_base), -2.0 * i / ls.rope_dim);
            const double t = (hi > lo) ? std::clamp((static_cast<double>(i) - lo) / (hi - lo), 0.0, 1.0) : 0.0;
            inv_short[static_cast<size_t>(i)] = static_cast<float>(fi * ((1.0 - t) + t / factor));
          }
          rt.d_rope_inv_freq_short = tp2_upload_array(inv_short.data(), inv_short.size());
          const float attn_f = (ls.rope_attn_factor > 0.0f)
                                   ? ls.rope_attn_factor
                                   : static_cast<float>(0.1 * std::log(factor) + 1.0);
          rt.rope_mscale_short = attn_f;
        } else if (ls.rope_scaling_kind == model::RopeScalingKind::LongRoPE) {
          fill_scaled(ls.rope_short_factor, 1.0f, inv_short);
          rt.d_rope_inv_freq_short = tp2_upload_array(inv_short.data(), inv_short.size());
          if (!ls.rope_long_factor.empty()) {
            std::vector<float> inv_long(static_cast<size_t>(half), 0.0f);
            fill_scaled(ls.rope_long_factor, 1.0f, inv_long);
            rt.d_rope_inv_freq_long = tp2_upload_array(inv_long.data(), inv_long.size());
          }
          const double scale = static_cast<double>(std::max(1, cfg_.max_context)) /
                               static_cast<double>(std::max(1, ls.rope_llama3_orig_ctx));
          const float ms = (scale > 1.0)
                               ? static_cast<float>(std::sqrt(1.0 + std::log(scale) / std::log(static_cast<double>(std::max(2, ls.rope_llama3_orig_ctx)))))
                               : 1.0f;
          rt.rope_mscale_short = ms;
          rt.rope_mscale_long = ms;
        }
      }

      // Sharded Q / K / V / Gate weights (fuse packed projections sharing `(code, unit, c256, rot_in, sign_in, rot_out)`!)
      const auto& ref_attn = lw.wqkv.valid() ? lw.wqkv : lw.wq;
      if (ref_attn.sign_in && ref_attn.rot_in > 1) {
        rt.d_sign_in_qkv = tp2_upload_array(ref_attn.sign_in, static_cast<size_t>((ref_attn.ncols + 31) / 32));
      }

      std::vector<PackedSliceSpec> segs;
      if (lw.wqkv.valid()) {
        segs.push_back(PackedSliceSpec{&lw.wqkv, q_off, sm.q_local, 0});
        segs.push_back(PackedSliceSpec{&lw.wqkv, ls.q_dim() + kv_off, sm.kv_local, 1});
        segs.push_back(PackedSliceSpec{&lw.wqkv, ls.q_dim() + ls.kv_dim() + kv_off, sm.kv_local, 2});
        if (lw.wgate.valid()) segs.push_back(PackedSliceSpec{&lw.wgate, q_off, sm.q_local, 3});
      } else {
        segs.push_back(PackedSliceSpec{&lw.wq, q_off, sm.q_local, 0});
        segs.push_back(PackedSliceSpec{&lw.wk, kv_off, sm.kv_local, 1});
        if (!ls.k_eq_v && lw.wv.valid()) segs.push_back(PackedSliceSpec{&lw.wv, kv_off, sm.kv_local, 2});
        if (ls.has_attn_gate && lw.wgate.valid()) segs.push_back(PackedSliceSpec{&lw.wgate, q_off, sm.q_local, 3});
      }

      bool all_share_rot = true;
      bool can_fuse_qkvg = (segs.size() >= 2 && segs.size() <= 4 && segs[0].mv->is_packed());
      const auto& s0 = *segs[0].mv;
      const bool s0_os = (s0.rot_out > 1 && s0.eff_out_signs() != nullptr);
      for (const auto& sg : segs) {
        const auto& m = *sg.mv;
        if (m.rot_in != s0.rot_in || m.sign_in_name != s0.sign_in_name) all_share_rot = false;
        if (!m.is_packed() || m.code != s0.code || m.ncols != s0.ncols ||
            m.unit != s0.unit || m.c256 != s0.c256 ||
            m.rot_in != s0.rot_in || m.sign_in_name != s0.sign_in_name ||
            m.rot_out != s0.rot_out || ((m.rot_out > 1 && m.eff_out_signs() != nullptr) != s0_os) ||
            (sg.nrows % 16) != 0 || (s0.rot_out > 1 && (sg.nrows % s0.rot_out) != 0)) {
          can_fuse_qkvg = false;
        }
      }
      rt.qkvg_share_rot = all_share_rot;

      if (can_fuse_qkvg) {
        rt.wqkvg = upload_fused_packed_slices(segs, rt.d_sign_in_qkv);
        rt.qkvg_nseg = static_cast<int>(segs.size());
        int acc_r = 0;
        for (int i = 0; i < rt.qkvg_nseg; ++i) {
          acc_r += segs[static_cast<size_t>(i)].nrows;
          rt.qkvg_end_row[i] = acc_r;
          rt.qkvg_ldy[i] = segs[static_cast<size_t>(i)].nrows;
          rt.qkvg_seg_kind[i] = segs[static_cast<size_t>(i)].kind;
        }
      } else {
        auto* si_q = rt.d_sign_in_qkv;
        if (lw.wqkv.valid()) {
          rt.wq = upload_fitq1_row_slice(lw.wqkv, q_off, sm.q_local, si_q);
          rt.wk = upload_fitq1_row_slice(lw.wqkv, ls.q_dim() + kv_off, sm.kv_local, si_q);
          rt.wv = upload_fitq1_row_slice(lw.wqkv, ls.q_dim() + ls.kv_dim() + kv_off, sm.kv_local, si_q);
        } else {
          rt.wq = upload_fitq1_row_slice(lw.wq, q_off, sm.q_local, si_q);
          rt.wk = upload_fitq1_row_slice(lw.wk, kv_off, sm.kv_local, all_share_rot ? si_q : nullptr);
          if (!ls.k_eq_v && lw.wv.valid()) {
            rt.wv = upload_fitq1_row_slice(lw.wv, kv_off, sm.kv_local, all_share_rot ? si_q : nullptr);
          }
        }
        if (ls.has_attn_gate && lw.wgate.valid()) {
          rt.wgate = upload_fitq1_row_slice(lw.wgate, q_off, sm.q_local, all_share_rot ? si_q : nullptr);
        }
      }

      // `o_proj`: replicated full Wo (Muse-Glimmer fast path), row-sharded (VRAM-tight), or col-sharded (Gemma4/Llama/Qwen)
      if (sm.wo_replicated) {
        rt.wo = upload_fitq1_row_slice(lw.wo, 0, spec_.n_embd);
      } else if (sm.wo_row_sharded) {
        rt.wo = upload_fitq1_row_slice(lw.wo, r * sm.wo_out_half, sm.wo_out_half);
      } else {
        rt.wo = upload_fitq1_col_slice(lw.wo, q_off, sm.q_local);
      }

      // Sharded FFN: `[ffn_gate; ffn_up]` fused when compatible + col-sharded `ffn_down`
      const int fr0 = sm.ffn_r0[r];
      const int fn = sm.ffn_n[r];
      rt.n_ff_local = fn;
      if (!lw.b_ffn_gate.empty()) rt.d_b_ffn_gate = tp2_upload_f32_slice(lw.b_ffn_gate, fr0, fn);
      if (!lw.b_ffn_up.empty()) rt.d_b_ffn_up = tp2_upload_f32_slice(lw.b_ffn_up, fr0, fn);
      if (!lw.b_ffn_down.empty() && r == 0) rt.d_b_ffn_down = tp2_upload_f32_slice(lw.b_ffn_down, 0, spec_.n_embd);

      const auto& fg_ref = lw.ffn_gate.valid() ? lw.ffn_gate : lw.ffn_up;
      rt.ffn_gate_rot_in = fg_ref.rot_in;
      rt.ffn_up_rot_in = lw.ffn_up.rot_in;
      rt.gu_share_rot = (!lw.ffn_gate.valid()) ||
                        (lw.ffn_gate.rot_in == lw.ffn_up.rot_in &&
                         lw.ffn_gate.sign_in_name == lw.ffn_up.sign_in_name);
      if (fg_ref.sign_in && fg_ref.rot_in > 1) {
        rt.d_ffn_gate_sign_in = tp2_upload_array(fg_ref.sign_in, static_cast<size_t>((fg_ref.ncols + 31) / 32));
      }
      if (!rt.gu_share_rot && lw.ffn_up.sign_in && lw.ffn_up.rot_in > 1) {
        rt.d_ffn_up_sign_in = tp2_upload_array(lw.ffn_up.sign_in, static_cast<size_t>((lw.ffn_up.ncols + 31) / 32));
      } else {
        rt.d_ffn_up_sign_in = rt.d_ffn_gate_sign_in;
      }

      const bool has_g_os = (lw.ffn_gate.valid() && lw.ffn_gate.rot_out > 1 && lw.ffn_gate.eff_out_signs() != nullptr);
      const bool has_u_os = (lw.ffn_up.rot_out > 1 && lw.ffn_up.eff_out_signs() != nullptr);
      rt.gu_fused_ok = ls.has_ffn_gate && lw.ffn_gate.is_packed() && lw.ffn_up.is_packed() &&
                       rt.gu_share_rot &&
                       lw.ffn_gate.code == lw.ffn_up.code &&
                       lw.ffn_gate.ncols == lw.ffn_up.ncols &&
                       lw.ffn_gate.unit == lw.ffn_up.unit &&
                       lw.ffn_gate.c256 == lw.ffn_up.c256 &&
                       lw.ffn_gate.rot_out == lw.ffn_up.rot_out &&
                       (has_g_os == has_u_os) &&
                       ((fn % 16) == 0) &&
                       (lw.ffn_gate.rot_out <= 1 || (fn % lw.ffn_gate.rot_out) == 0);
      if (rt.gu_fused_ok) {
        const std::array<PackedSliceSpec, 2> gu_segs = {{
            PackedSliceSpec{&lw.ffn_gate, fr0, fn, 0},
            PackedSliceSpec{&lw.ffn_up, fr0, fn, 1},
        }};
        rt.ffn_gu_fused = upload_fused_packed_slices(gu_segs, rt.d_ffn_gate_sign_in);
      } else {
        if (ls.has_ffn_gate) rt.ffn_gate = upload_fitq1_row_slice(lw.ffn_gate, fr0, fn, rt.d_ffn_gate_sign_in);
        rt.ffn_up = upload_fitq1_row_slice(lw.ffn_up, fr0, fn, rt.d_ffn_up_sign_in);
      }
      rt.ffn_down = upload_fitq1_col_slice(lw.ffn_down, fr0, fn);

      // Sharded KV Cache Allocation
      size_t total_kv_rows = 0;
      if (use_paged_kv_) {
        const int pblks = ls.is_sliding ? paged_swa_blocks_ : paged_glob_blocks_;
        rt.swa_ring_cap = pblks * kKvBlockSize;
        rt.kv_cap_tokens = pblks * kKvBlockSize + max_slots_ * kMaxSpecWindow;
        total_kv_rows = static_cast<size_t>(rt.kv_cap_tokens);
      } else {
        rt.swa_ring_cap = ls.is_sliding ? uniform_swa_ring_cap_ : 0;
        rt.kv_cap_tokens = ls.is_sliding ? uniform_swa_slot_stride_ : uniform_glob_slot_stride_;
        total_kv_rows = static_cast<size_t>(rt.kv_cap_tokens) * static_cast<size_t>(max_slots_);
      }

      // Always allocate independent K and V caches/scales even when `ls.k_eq_v` is true:
      // `k_eq_v` shares only the raw linear projection; K receives learned k_norm + RoPE while V
      // receives independent RMSNorm (no RoPE), matching `Fitq1EngineBackend`.
      if (kv_fp4_) {
        const size_t kvb = total_kv_rows * static_cast<size_t>(sm.kv_local >> 1);
        const size_t sc_cnt = total_kv_rows * static_cast<size_t>(sm.kv_local >> 5);
        rt.d_k_cache = tp2_alloc_padded(kvb);
        rt.d_k_scale = static_cast<__half*>(tp2_alloc_padded(sc_cnt * sizeof(__half)));
        rt.d_v_cache = tp2_alloc_padded(kvb);
        rt.d_v_scale = static_cast<__half*>(tp2_alloc_padded(sc_cnt * sizeof(__half)));
      } else if (kv_int8_) {
        const size_t kvb = total_kv_rows * static_cast<size_t>(sm.kv_local);
        const size_t sc_cnt = total_kv_rows * static_cast<size_t>(sm.n_head_kv_local);
        rt.d_k_cache = tp2_alloc_padded(kvb);
        rt.d_k_scale = static_cast<__half*>(tp2_alloc_padded(sc_cnt * sizeof(__half)));
        rt.d_v_cache = tp2_alloc_padded(kvb);
        rt.d_v_scale = static_cast<__half*>(tp2_alloc_padded(sc_cnt * sizeof(__half)));
      } else {
        const size_t kvb = total_kv_rows * static_cast<size_t>(sm.kv_local) * sizeof(__half);
        rt.d_k_cache = tp2_alloc_padded(kvb);
        rt.d_v_cache = tp2_alloc_padded(kvb);
      }

      h_kv_descs[static_cast<size_t>(l)] = Tp2KvCommitDesc{
          rt.d_k_cache, rt.d_v_cache, rt.d_k_scale, rt.d_v_scale,
          sm.kv_local, sm.n_head_kv_local, rt.swa_ring_cap, ls.is_sliding ? 1 : 0};
    }
    rs.d_kv_commit_descs = tp2_upload_array(h_kv_descs.data(), h_kv_descs.size());
  }

  void init_rank_workspace(int r) {
    auto& rs = ranks_[r];
    const size_t mb = static_cast<size_t>(max_batch_);
    const size_t d_emb = static_cast<size_t>(spec_.n_embd);
    const size_t max_k = static_cast<size_t>(std::max({spec_.n_embd, max_q_full_, max_n_ff_local_}));

    AXD_TP2_CK(cudaMalloc(&rs.d_x, mb * d_emb * sizeof(float)));
    AXD_TP2_CK(cudaMalloc(&rs.d_x_norm, mb * d_emb * sizeof(float)));
    AXD_TP2_CK(cudaMalloc(&rs.d_q, mb * static_cast<size_t>(max_q_local_) * sizeof(float)));
    AXD_TP2_CK(cudaMalloc(&rs.d_k_raw, mb * static_cast<size_t>(max_kv_local_) * sizeof(float)));
    AXD_TP2_CK(cudaMalloc(&rs.d_v_raw, mb * static_cast<size_t>(max_kv_local_) * sizeof(float)));
    AXD_TP2_CK(cudaMalloc(&rs.d_attn_gate, mb * static_cast<size_t>(max_q_local_) * sizeof(float)));
    AXD_TP2_CK(cudaMalloc(&rs.d_attn_out, mb * static_cast<size_t>(max_q_local_) * sizeof(float)));
    AXD_TP2_CK(cudaMalloc(&rs.d_attn_full, mb * static_cast<size_t>(max_q_full_) * sizeof(float)));
    AXD_TP2_CK(cudaMalloc(&rs.d_wo_local, mb * d_emb * sizeof(float)));
    AXD_TP2_CK(cudaMalloc(&rs.d_proj_tmp, mb * d_emb * sizeof(float)));
    AXD_TP2_CK(cudaMalloc(&rs.d_gate_buf, mb * static_cast<size_t>(max_n_ff_local_) * sizeof(float)));
    AXD_TP2_CK(cudaMalloc(&rs.d_up_buf, mb * static_cast<size_t>(max_n_ff_local_) * sizeof(float)));
    AXD_TP2_CK(cudaMalloc(&rs.d_ffn_partial, mb * d_emb * sizeof(float)));
    AXD_TP2_CK(cudaMalloc(&rs.d_ffn_accum, mb * d_emb * sizeof(float)));
    AXD_TP2_CK(cudaMalloc(&rs.d_embd_pool, d_emb * sizeof(float)));

    const size_t max_a8_blk = is_fitq2_
                                  ? static_cast<size_t>(vx::dense_fitq2::count_fitq2_a8_blocks(static_cast<int>(max_k), a8_block_size_))
                                  : 1u;
    const size_t max_ffn_blk = is_fitq2_
                                   ? static_cast<size_t>(vx::dense_fitq2::count_fitq2_a8_blocks(spec_.n_embd, a8_block_size_))
                                   : 1u;
    AXD_TP2_CK(cudaMalloc(&rs.d_act_i8, mb * max_k * sizeof(int8_t)));
    AXD_TP2_CK(cudaMalloc(&rs.d_act_scale, mb * max_a8_blk * sizeof(float)));
    AXD_TP2_CK(cudaMalloc(&rs.d_act_sum, mb * max_a8_blk * sizeof(int32_t)));
    if (is_fitq2_) AXD_TP2_CK(cudaMalloc(&rs.d_act_wsum, mb * sizeof(float)));
    AXD_TP2_CK(cudaMalloc(&rs.d_rot_f32_tmp, mb * max_k * sizeof(float)));
    AXD_TP2_CK(cudaMalloc(&rs.d_ffn_in_i8, mb * d_emb * sizeof(int8_t)));
    AXD_TP2_CK(cudaMalloc(&rs.d_ffn_in_scale, mb * max_ffn_blk * sizeof(float)));
    AXD_TP2_CK(cudaMalloc(&rs.d_ffn_in_sum, mb * max_ffn_blk * sizeof(int32_t)));
    if (is_fitq2_) AXD_TP2_CK(cudaMalloc(&rs.d_ffn_in_wsum, mb * sizeof(float)));
    if (cfg_.exact_fp32_fitq || spec_.fitq1_force_a16 || is_fitq2_) {
      AXD_TP2_CK(cudaMalloc(&rs.d_ffn_in_rot_f32, mb * d_emb * sizeof(float)));
    }

    // Host-DMA device staging buffers (`use_p2p_` buffers `d_dma_tx` + `d_p2p_rx[4]` are allocated in init())
    if (!use_p2p_) {
      AXD_TP2_CK(cudaMalloc(&rs.d_dma_tx, dma_slot_bytes_));
      AXD_TP2_CK(cudaMalloc(&rs.d_dma_rx, dma_slot_bytes_));
    }

    if (kv_fp4_) {
      AXD_TP2_CK(cudaMalloc(&rs.d_kv_f16_k_tmp, mb * static_cast<size_t>(max_kv_local_) * sizeof(__half)));
      AXD_TP2_CK(cudaMalloc(&rs.d_kv_f16_v_tmp, mb * static_cast<size_t>(max_kv_local_) * sizeof(__half)));
      std::vector<int32_t> h_lin(mb);
      for (size_t i = 0; i < mb; ++i) h_lin[i] = static_cast<int32_t>(i);
      rs.d_seq_linear_slots = tp2_upload_array(h_lin.data(), h_lin.size());
    }

    // Vocab-sharded logits & argmax scratch
    const int arg_rows = std::max(kMaxBatchTokens, logit_row_cap_);
    AXD_TP2_CK(cudaMalloc(&rs.d_logits, static_cast<size_t>(logit_row_cap_) * static_cast<size_t>(rs.v_local) * sizeof(float)));
    AXD_TP2_CK(cudaMalloc(&rs.d_argmax, static_cast<size_t>(arg_rows) * sizeof(int32_t)));
    AXD_TP2_CK(cudaMalloc(&rs.d_lm_max_val, static_cast<size_t>(arg_rows) * sizeof(float)));
    const size_t lm_blks = static_cast<size_t>(std::max(1024, (rs.v_local + 127) >> 7));
    AXD_TP2_CK(cudaMalloc(&rs.d_lm_blk_val, static_cast<size_t>(arg_rows) * lm_blks * sizeof(float)));
    AXD_TP2_CK(cudaMalloc(&rs.d_lm_blk_idx, static_cast<size_t>(arg_rows) * lm_blks * sizeof(int32_t)));
    AXD_TP2_CK(cudaMalloc(&rs.d_argmax_pval, static_cast<size_t>(arg_rows) * kern::gpu::kFastArgmaxChunks * sizeof(float)));
    AXD_TP2_CK(cudaMalloc(&rs.d_argmax_pidx, static_cast<size_t>(arg_rows) * kern::gpu::kFastArgmaxChunks * sizeof(int32_t)));
    AXD_TP2_CK(cudaMalloc(&rs.d_top20_s1_val, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kFastArgmaxChunks * kern::gpu::kTopK20 * sizeof(float)));
    AXD_TP2_CK(cudaMalloc(&rs.d_top20_s1_idx, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kFastArgmaxChunks * kern::gpu::kTopK20 * sizeof(int32_t)));
    AXD_TP2_CK(cudaMalloc(&rs.d_top20_val, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20 * sizeof(float)));
    AXD_TP2_CK(cudaMalloc(&rs.d_top20_idx, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20 * sizeof(int32_t)));
    AXD_TP2_CK(rs.gpu_sampler.init());

    // Step metadata
    rs.h_meta_pin_cap = std::max({kMaxSpecWindow, kMaxBatchTokens, max_batch_});
    AXD_TP2_CK(cudaMalloc(&rs.d_positions, static_cast<size_t>(rs.h_meta_pin_cap) * sizeof(int32_t)));
    AXD_TP2_CK(cudaMalloc(&rs.d_slots_swa, static_cast<size_t>(rs.h_meta_pin_cap) * sizeof(int32_t)));
    AXD_TP2_CK(cudaMalloc(&rs.d_slots_glob, static_cast<size_t>(rs.h_meta_pin_cap) * sizeof(int32_t)));
    AXD_TP2_CK(cudaMalloc(&rs.d_tree_mask, static_cast<size_t>(rs.h_meta_pin_cap) * sizeof(uint32_t)));
    AXD_TP2_CK(cudaMalloc(&rs.d_vision_block_id, static_cast<size_t>(rs.h_meta_pin_cap) * sizeof(int32_t)));
    rs.h_vision_block_id.assign(static_cast<size_t>(rs.h_meta_pin_cap), -1);
    AXD_TP2_CK(cudaMalloc(&rs.d_step_meta, sizeof(Tp2StepMeta)));
    AXD_TP2_CK(cudaMallocHost(&rs.h_step_meta_pin, sizeof(Tp2StepMeta)));
    AXD_TP2_CK(cudaMallocHost(&rs.h_positions_pin, static_cast<size_t>(rs.h_meta_pin_cap) * sizeof(int32_t)));
    AXD_TP2_CK(cudaMallocHost(&rs.h_slots_swa_pin, static_cast<size_t>(rs.h_meta_pin_cap) * sizeof(int32_t)));
    AXD_TP2_CK(cudaMallocHost(&rs.h_slots_glob_pin, static_cast<size_t>(rs.h_meta_pin_cap) * sizeof(int32_t)));
    AXD_TP2_CK(cudaMallocHost(&rs.h_tree_mask_pin, static_cast<size_t>(rs.h_meta_pin_cap) * sizeof(uint32_t)));

    // Batch & commit metadata
    AXD_TP2_CK(cudaMalloc(&rs.d_batch_seqs_swa, static_cast<size_t>(max_slots_) * sizeof(kern::gpu::BatchSeqDesc)));
    AXD_TP2_CK(cudaMalloc(&rs.d_batch_seqs_glob, static_cast<size_t>(max_slots_) * sizeof(kern::gpu::BatchSeqDesc)));
    AXD_TP2_CK(cudaMallocHost(&rs.h_batch_seqs_swa_pin, static_cast<size_t>(max_slots_) * sizeof(kern::gpu::BatchSeqDesc)));
    AXD_TP2_CK(cudaMallocHost(&rs.h_batch_seqs_glob_pin, static_cast<size_t>(max_slots_) * sizeof(kern::gpu::BatchSeqDesc)));
    AXD_TP2_CK(cudaMalloc(&rs.d_tok_seq_id, static_cast<size_t>(rs.h_meta_pin_cap) * sizeof(int32_t)));
    AXD_TP2_CK(cudaMallocHost(&rs.h_tok_seq_id_pin, static_cast<size_t>(rs.h_meta_pin_cap) * sizeof(int32_t)));
    AXD_TP2_CK(cudaMalloc(&rs.d_gather_rows, static_cast<size_t>(max_slots_) * sizeof(int32_t)));
    AXD_TP2_CK(cudaMallocHost(&rs.h_gather_rows_pin, static_cast<size_t>(max_slots_) * sizeof(int32_t)));

    const size_t max_cm = static_cast<size_t>(kMaxBatchTokens);
    AXD_TP2_CK(cudaMalloc(&rs.d_commit_src_swa, max_cm * sizeof(int32_t)));
    AXD_TP2_CK(cudaMalloc(&rs.d_commit_dst_swa, max_cm * sizeof(int32_t)));
    AXD_TP2_CK(cudaMalloc(&rs.d_commit_src_glob, max_cm * sizeof(int32_t)));
    AXD_TP2_CK(cudaMalloc(&rs.d_commit_dst_glob, max_cm * sizeof(int32_t)));
    AXD_TP2_CK(cudaMallocHost(&rs.h_commit_src_swa_pin, max_cm * sizeof(int32_t)));
    AXD_TP2_CK(cudaMallocHost(&rs.h_commit_dst_swa_pin, max_cm * sizeof(int32_t)));
    AXD_TP2_CK(cudaMallocHost(&rs.h_commit_src_glob_pin, max_cm * sizeof(int32_t)));
    AXD_TP2_CK(cudaMallocHost(&rs.h_commit_dst_glob_pin, max_cm * sizeof(int32_t)));

    AXD_TP2_CK(cudaMallocHost(&rs.h_argmax_pin, static_cast<size_t>(arg_rows) * sizeof(int32_t)));
    AXD_TP2_CK(cudaMallocHost(&rs.h_lm_max_val_pin, static_cast<size_t>(arg_rows) * sizeof(float)));
    AXD_TP2_CK(cudaMallocHost(&rs.h_top20_val_pin, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20 * sizeof(float)));
    AXD_TP2_CK(cudaMallocHost(&rs.h_top20_idx_pin, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20 * sizeof(int32_t)));

    if (use_paged_kv_) {
      const size_t bt_tot = static_cast<size_t>(max_slots_) * static_cast<size_t>(bt_stride_);
      AXD_TP2_CK(cudaMalloc(&rs.d_block_tables_glob, bt_tot * sizeof(int32_t)));
      AXD_TP2_CK(cudaMallocHost(&rs.h_bt_glob_pin, bt_tot * sizeof(int32_t)));
      std::memset(rs.h_bt_glob_pin, 0xFF, bt_tot * sizeof(int32_t));
      AXD_TP2_CK(cudaMemset(rs.d_block_tables_glob, 0xFF, bt_tot * sizeof(int32_t)));
      if (has_swa_layers_) {
        AXD_TP2_CK(cudaMalloc(&rs.d_block_tables_swa, bt_tot * sizeof(int32_t)));
        AXD_TP2_CK(cudaMallocHost(&rs.h_bt_swa_pin, bt_tot * sizeof(int32_t)));
        std::memset(rs.h_bt_swa_pin, 0xFF, bt_tot * sizeof(int32_t));
        AXD_TP2_CK(cudaMemset(rs.d_block_tables_swa, 0xFF, bt_tot * sizeof(int32_t)));
      }
    }

    size_t fb = 0, tb = 0;
    (void)cudaMemGetInfo(&fb, &tb);
    rank_free_after_ws_[r] = fb;
  }

  // ---- Per-Rank Math & Collective Primitives ----
  bool use_a16_for_rot(int rot_in) const noexcept {
    return cfg_.exact_fp32_fitq || spec_.fitq1_force_a16 || (rot_in <= 1);
  }

  void rotate_input(Tp2RankState& rs, const float* d_in, const uint32_t* d_sign_in,
                    int R, int K, int rot_in,
                    int8_t* dst_i8, float* dst_scale, int32_t* dst_sum, float* dst_f32,
                    float* dst_wsum = nullptr) {
    if (is_fitq2_) {
      if (use_a16_for_rot(rot_in)) {
        vx::dense_fitq2::launch_fitq2_rot_f32(
            d_in, d_sign_in, R, K, rot_in, dst_f32, rs.compute_stream);
      } else {
        vx::dense_fitq2::launch_fitq2_rot_a8(
            d_in, d_sign_in, R, K, rot_in, a8_block_size_,
            dst_i8, dst_scale, dst_sum, dst_wsum ? dst_wsum : rs.d_act_wsum,
            dst_f32, rs.compute_stream);
      }
      return;
    }
    if (use_a16_for_rot(rot_in)) {
      vx::dense_fitq1::launch_m5_fitq1_rot_f32(
          d_in, d_sign_in, R, K, rot_in, false, 0.0f, dst_f32, rs.compute_stream);
    } else {
      vx::dense_fitq1::launch_m5_fitq1_rot_a8(
          d_in, d_sign_in, R, K, rot_in, false, 0.0f, dst_i8, dst_scale, dst_sum, dst_f32, rs.compute_stream);
    }
  }

  void apply_norm(Tp2RankState& rs, const float* d_in, const float* d_w, const float* d_b,
                  int M, float* d_out) {
    if (spec_.norm_kind == model::NormKind::LayerNorm) {
      kern::gpu::k_layernorm_rows<<<M, 256, 0, rs.compute_stream>>>(
          d_in, spec_.n_embd, d_w, d_b, spec_.n_embd, spec_.rms_eps, d_out, spec_.n_embd);
    } else {
      kern::gpu::k_rmsnorm_rows<<<M, 256, 0, rs.compute_stream>>>(
          d_in, spec_.n_embd, d_w, spec_.n_embd, spec_.rms_eps, spec_.norm_add_unit_offset, d_out, spec_.n_embd);
    }
  }

  void add_bias(Tp2RankState& rs, float* d_y, int ldy, const float* d_bias, int M, int cols) {
    if (!d_bias || M <= 0 || cols <= 0) return;
    const int tot = M * cols;
    kern::gpu::k_add_bias_rows<<<(tot + 255) / 256, 256, 0, rs.compute_stream>>>(d_y, ldy, d_bias, M, cols);
  }

  void linear_prerot(Tp2RankState& rs, const DevTp2Mat& w, int R,
                     const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
                     const float* x_rot_f32, float* y_out, int ld_y, bool add_to_y,
                     float* y_tmp_opt = nullptr, const float* x_raw_opt = nullptr, int ldx_raw = 0,
                     bool allow_imma4 = false,
                     const float* x_wsum = nullptr) {
    if (w.is_exact) {
      const int dt_code = (w.exact_dtype == vx::fitq::ExactDtype::F16)
                              ? 0
                              : ((w.exact_dtype == vx::fitq::ExactDtype::BF16) ? 1 : 2);
      k_tp2_exact_linear<<<(w.nrows + 7) / 8, 256, 0, rs.compute_stream>>>(
          dt_code, w.d_exact_data, w.nrows, w.ncols, x_raw_opt,
          ldx_raw > 0 ? ldx_raw : w.ncols, R, y_out, ld_y, add_to_y);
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
            y_out, y_tmp_opt, rs.compute_stream);
      } else {
        vx::dense_fitq2::launch_fitq2_packed_linear(
            w.code, w.d_streams, w.d_s_row_f32, w.d_out_signs, w.unit, w.rot_out, w.a8_block_size,
            x_i8, x_scale, x_sum, x_wsum ? x_wsum : rs.d_act_wsum, x_f32_eff,
            R, w.nrows, w.ncols, ld_y, add_to_y, use_a16, false,
            y_out, y_tmp_opt, rs.compute_stream);
      }
      return;
    }
    if (w.is_plain8) {
      vx::dense_fitq1::launch_m5_fitq1_plain8_linear(
          w.d_u8, w.d_s_row, w.d_out_signs, w.rot_out,
          x_i8, x_scale, x_sum, x_f32_eff,
          R, w.nrows, w.ncols, ld_y, add_to_y, use_a16, false,
          y_out, y_tmp_opt, rs.compute_stream);
    } else {
      vx::dense_fitq1::launch_m5_fitq1_packed_linear(
          w.code, w.d_streams, w.d_s_row, w.d_out_signs, w.unit, w.c256, w.rot_out,
          x_i8, x_scale, x_sum, x_f32_eff,
          R, w.nrows, w.ncols, ld_y, add_to_y, use_a16, false,
          y_out, y_tmp_opt, rs.compute_stream, allow_imma4);
    }
  }

  static bool imma4_attn_prefill_enabled() {
    return vx::dense_fitq1::fitq1_imma4_mode_active() >= 2;
  }

  // ---- Adaptive 3-Tier Collective Dispatch (P2P-LL128 OR 1CTA-LL128 + Graph Hardware Host-DMA) ----
  kern::tp2::Ll128Flag* dma_flag_ptr(int viewer_r, int slot, int owner_r, int chunk) const noexcept {
    const int idx = ((slot * 2 + owner_r) * kern::tp2::kHostDmaPipeChunks) + chunk;
    return d_dma_flags_ptr_[viewer_r] + idx;
  }

  void ensure_sync_id_budget(Tp2RankState& rs, int& sync_id) {
    if (sync_id >= 1020) {
      kern::tp2::k_tp2_bump_epoch<<<1, 1, 0, rs.compute_stream>>>(rs.d_epoch);
      sync_id = 0;
    }
  }

  void hostdma_exchange_bytes(Tp2RankState& rs, int r, int slot, int sid,
                              const void* d_tx_ptr, void* d_rx_ptr, size_t total_bytes) {
    constexpr unsigned long long kTimeoutNs = 15ULL * 1000ULL * 1000ULL * 1000ULL;
    uint8_t* h_tx = h_dma_buf_[slot][r];
    const uint8_t* h_rx = h_dma_buf_[slot][1 - r];
    // Adaptive Full-Duplex Crossover (`D2H || H2D`):
    //   - >= 1.5 MiB : 4-chunk full-duplex pipeline (covers M>=256 AG(3328)/AR(6656) & Prefill)
    //   - 768K..1.5M : 2-chunk full-duplex pipeline (covers M=256 AG(2048) & M=64..128 AR(6656))
    //   - < 768 KiB  : 1-barrier single-descriptor DMA (lowest flag latency for M=16..64)
    const int n_chunks = (total_bytes >= 1572864ULL) ? 4 : ((total_bytes >= 786432ULL) ? 2 : 1);
    if (n_chunks > 1) {
      const size_t chunk_b = kern::tp2::tp2_align256((total_bytes + static_cast<size_t>(n_chunks) - 1ULL) /
                                                     static_cast<size_t>(n_chunks));
      AXD_TP2_CK(cudaEventRecord(rs.ev_comm_fork, rs.compute_stream));
      AXD_TP2_CK(cudaStreamWaitEvent(rs.comm_rx_stream, rs.ev_comm_fork, 0));
      size_t off = 0;
      for (int c = 0; c < n_chunks; ++c) {
        const size_t len = (off < total_bytes) ? std::min(chunk_b, total_bytes - off) : 0ULL;
        if (len > 0) {
          AXD_TP2_CK(cudaMemcpyAsync(h_tx + off, static_cast<const uint8_t*>(d_tx_ptr) + off,
                                     len, cudaMemcpyDeviceToHost, rs.compute_stream));
        }
        kern::tp2::k_tp2_hostdma_sig_only<<<1, 1, 0, rs.compute_stream>>>(
            dma_flag_ptr(r, slot, r, c), rs.d_epoch, sid, rs.d_timeout_flag);
        kern::tp2::k_tp2_hostdma_wait_only<<<1, 1, 0, rs.comm_rx_stream>>>(
            dma_flag_ptr(r, slot, 1 - r, c), rs.d_epoch, sid, rs.d_timeout_flag, kTimeoutNs);
        if (len > 0) {
          AXD_TP2_CK(cudaMemcpyAsync(static_cast<uint8_t*>(d_rx_ptr) + off, h_rx + off,
                                     len, cudaMemcpyHostToDevice, rs.comm_rx_stream));
        }
        off += len;
      }
      AXD_TP2_CK(cudaEventRecord(rs.ev_comm_join, rs.comm_rx_stream));
      AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, rs.ev_comm_join, 0));
    } else {
      AXD_TP2_CK(cudaMemcpyAsync(h_tx, d_tx_ptr, total_bytes, cudaMemcpyDeviceToHost, rs.compute_stream));
      kern::tp2::k_tp2_hostdma_sig_wait<<<1, 1, 0, rs.compute_stream>>>(
          dma_flag_ptr(r, slot, r, 0), dma_flag_ptr(r, slot, 1 - r, 0),
          rs.d_epoch, sid, rs.d_timeout_flag, kTimeoutNs);
      AXD_TP2_CK(cudaMemcpyAsync(d_rx_ptr, h_rx, total_bytes, cudaMemcpyHostToDevice, rs.compute_stream));
    }
  }

  void p2p_dma_exchange_bytes(Tp2RankState& rs, Tp2RankState& peer, int slot, int sid,
                              const void* d_tx_ptr, size_t total_bytes) {
    constexpr unsigned long long kTimeoutNs = 15ULL * 1000ULL * 1000ULL * 1000ULL;
    // Use UVA `cudaMemcpyAsync(..., cudaMemcpyDeviceToDevice, stream)` instead of `cudaMemcpyPeerAsync`:
    // both invoke the identical NVLink/PCIe P2P hardware copy engine when Peer Access is enabled,
    // AND `cudaMemcpyAsync(D2D)` is 100% permitted inside CUDA Graph Stream Capture (avoids error 900!).
    AXD_TP2_CK(cudaMemcpyAsync(peer.d_p2p_rx[slot], d_tx_ptr, total_bytes,
                               cudaMemcpyDeviceToDevice, rs.compute_stream));
    kern::tp2::k_tp2_p2p_dma_sig_wait<<<1, 1, 0, rs.compute_stream>>>(
        peer.d_p2p_flags + slot, rs.d_p2p_flags + slot,
        rs.d_epoch, sid, rs.d_timeout_flag, kTimeoutNs);
  }

  int choose_p2p_bounded_grid(int64_t n) const noexcept {
    if (n <= p2p_1cta_max_elems_ || p2p_cta_cap_ <= 1) return 1;
    const int64_t total_chunks = (n + 7) >> 3;
    const int desired = std::clamp(static_cast<int>((n + 8191) / 8192), 2, p2p_cta_cap_);
    return static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(desired, total_chunks)));
  }

  void tp2_allreduce(int r, const float* d_src, float* d_dst, int M, int D, int& sync_id, bool allow_ll128) {
    (void)allow_ll128;
    auto& rs = ranks_[r];
    auto& peer = ranks_[1 - r];
    const int64_t n = static_cast<int64_t>(M) * static_cast<int64_t>(D);

    if (!use_p2p_) {
      // Tier 1: Ultra-low-latency 1-CTA Single-Flag LL128 (`M=1..4` at D=6656)
      if (n <= kern::tp2::kHostLl1281CtaMaxElems) {
        ensure_sync_id_budget(rs, sync_id);
        const int sid = sync_id++;
        kern::tp2::launch_tp2_bounded_allreduce(
            /*is_host_ring=*/true, tp_exact_wire_f32_, /*add_to_dst=*/false, /*grid=*/1,
            d_host_ring_ptr_[r], d_host_ring_ptr_[r], ll128_lo_, r, rs.d_epoch, sid,
            d_src, d_dst, n, rs.d_timeout_flag, rs.compute_stream);
        return;
      }

      // Tier 2 & Tier 3: Graph-Capturable Hardware Copy-Engine Host-DMA (zero host sync!)
      for (int r0 = 0; r0 < M; r0 += dma_max_rows_) {
        ensure_sync_id_budget(rs, sync_id);
        const int sid = sync_id++;
        const int slot = sid & (kern::tp2::kLl128RingSlots - 1);
        const int rc = std::min(dma_max_rows_, M - r0);
        const int64_t nc = static_cast<int64_t>(rc) * D;
        const float* s_ptr = d_src + static_cast<int64_t>(r0) * D;
        float* d_ptr = d_dst + static_cast<int64_t>(r0) * D;

        if (tp_exact_wire_f32_) {
          const size_t total_b = static_cast<size_t>(nc) * sizeof(float);
          hostdma_exchange_bytes(rs, r, slot, sid, s_ptr, rs.d_dma_rx, total_b);
          kern::tp2::k_tp2_add_f32<<<static_cast<unsigned>((nc + 255) / 256), 256, 0, rs.compute_stream>>>(
              s_ptr, reinterpret_cast<const float*>(rs.d_dma_rx), nc, d_ptr, rs.d_timeout_flag);
        } else if (tp_wire_i8_ && (nc & 127) == 0) {
          const size_t payload_b = static_cast<size_t>(nc);
          const size_t sc_off = kern::tp2::tp2_align256(payload_b);
          const int64_t n_blks = nc >> 7;
          const size_t total_b = sc_off + kern::tp2::tp2_align256(static_cast<size_t>(n_blks) * sizeof(float));
          int8_t* tx_i8 = reinterpret_cast<int8_t*>(rs.d_dma_tx);
          float* tx_sc = reinterpret_cast<float*>(rs.d_dma_tx + sc_off);
          const int8_t* rx_i8 = reinterpret_cast<const int8_t*>(rs.d_dma_rx);
          const float* rx_sc = reinterpret_cast<const float*>(rs.d_dma_rx + sc_off);
          kern::tp2::k_tp2_pack_blk128_i8<<<static_cast<unsigned>((n_blks + 7) / 8), 256, 0, rs.compute_stream>>>(
              s_ptr, nc, tx_i8, tx_sc);
          hostdma_exchange_bytes(rs, r, slot, sid, rs.d_dma_tx, rs.d_dma_rx, total_b);
          kern::tp2::k_tp2_add_blk128_i8_sym<false><<<static_cast<unsigned>(((nc >> 2) + 255) / 256), 256, 0, rs.compute_stream>>>(
              tx_i8, tx_sc, rx_i8, rx_sc, nc, d_ptr, rs.d_timeout_flag);
        } else {
          const size_t payload_b = static_cast<size_t>(nc) * sizeof(__half);
          const size_t sc_off = kern::tp2::tp2_align256(payload_b);
          const size_t total_b = sc_off + kern::tp2::tp2_align256(static_cast<size_t>(rc) * sizeof(float));
          __half* tx_f16 = reinterpret_cast<__half*>(rs.d_dma_tx);
          float* tx_sc = reinterpret_cast<float*>(rs.d_dma_tx + sc_off);
          const __half* rx_f16 = reinterpret_cast<const __half*>(rs.d_dma_rx);
          const float* rx_sc = reinterpret_cast<const float*>(rs.d_dma_rx + sc_off);
          if ((D & 7) == 0) {
            kern::tp2::k_tp2_pack_row_scaled_f16_vec<<<rc, 256, 0, rs.compute_stream>>>(
                s_ptr, rc, D, tx_f16, tx_sc);
          } else {
            kern::tp2::k_tp2_pack_row_scaled_f16<<<rc, 256, 0, rs.compute_stream>>>(
                s_ptr, rc, D, tx_f16, tx_sc);
          }
          hostdma_exchange_bytes(rs, r, slot, sid, rs.d_dma_tx, rs.d_dma_rx, total_b);
          if ((D & 7) == 0) {
            kern::tp2::k_tp2_add_row_scaled_f16_vec<false><<<static_cast<unsigned>(((nc >> 3) + 255) / 256), 256, 0, rs.compute_stream>>>(
                tx_f16, tx_sc, rx_f16, rx_sc, rc, D, d_ptr, rs.d_timeout_flag);
          } else {
            kern::tp2::k_tp2_add_row_scaled_f16_sym<<<static_cast<unsigned>((nc + 255) / 256), 256, 0, rs.compute_stream>>>(
                tx_f16, tx_sc, rx_f16, rx_sc, rc, D, d_ptr, rs.d_timeout_flag);
          }
        }
      }
      return;
    }

    // 3-Tier Direct-Push P2P Path (NVLink or real PCIe P2P, 100% Graph-Capturable, Zero Host Barriers!):
    //   Tier 1 (n <= 16K): 1-CTA Single-Flag Direct-Push P2P
    //   Tier 2 (n <= 128K PCIe / 512K NVLink): Bounded-CTA (<=16 / <=32 <= min_sm_count) Direct-Push P2P
    if (n <= p2p_bounded_max_elems_) {
      ensure_sync_id_budget(rs, sync_id);
      const int sid = sync_id++;
      const int grid = choose_p2p_bounded_grid(n);
      kern::tp2::launch_tp2_bounded_allreduce(
          /*is_host_ring=*/false, tp_exact_wire_f32_, /*add_to_dst=*/false, grid,
          peer.d_p2p_inbox, rs.d_p2p_inbox, ll128_lo_, r, rs.d_epoch, sid,
          d_src, d_dst, n, rs.d_timeout_flag, rs.compute_stream);
      return;
    }

    // Tier 3 (Bulk P2P): Graph-Capturable Rotating 4-Slot Hardware Copy-Engine UVA `cudaMemcpyAsync(D2D)` + VRAM Flag!
    for (int r0 = 0; r0 < M; r0 += dma_max_rows_) {
      ensure_sync_id_budget(rs, sync_id);
      const int sid = sync_id++;
      const int slot = sid & (kern::tp2::kLl128RingSlots - 1);
      const int rc = std::min(dma_max_rows_, M - r0);
      const int64_t nc = static_cast<int64_t>(rc) * D;
      const float* s_ptr = d_src + static_cast<int64_t>(r0) * D;
      float* d_ptr = d_dst + static_cast<int64_t>(r0) * D;
      uint8_t* rx_buf = rs.d_p2p_rx[slot];

      if (tp_exact_wire_f32_) {
        const size_t total_b = static_cast<size_t>(nc) * sizeof(float);
        p2p_dma_exchange_bytes(rs, peer, slot, sid, s_ptr, total_b);
        kern::tp2::k_tp2_add_f32<<<static_cast<unsigned>((nc + 255) / 256), 256, 0, rs.compute_stream>>>(
            s_ptr, reinterpret_cast<const float*>(rx_buf), nc, d_ptr, rs.d_timeout_flag);
      } else if (tp_wire_i8_ && (nc & 127) == 0) {
        const size_t payload_b = static_cast<size_t>(nc);
        const size_t sc_off = kern::tp2::tp2_align256(payload_b);
        const int64_t n_blks = nc >> 7;
        const size_t total_b = sc_off + kern::tp2::tp2_align256(static_cast<size_t>(n_blks) * sizeof(float));
        int8_t* tx_i8 = reinterpret_cast<int8_t*>(rs.d_dma_tx);
        float* tx_sc = reinterpret_cast<float*>(rs.d_dma_tx + sc_off);
        const int8_t* rx_i8 = reinterpret_cast<const int8_t*>(rx_buf);
        const float* rx_sc = reinterpret_cast<const float*>(rx_buf + sc_off);
        kern::tp2::k_tp2_pack_blk128_i8<<<static_cast<unsigned>((n_blks + 7) / 8), 256, 0, rs.compute_stream>>>(
            s_ptr, nc, tx_i8, tx_sc);
        p2p_dma_exchange_bytes(rs, peer, slot, sid, rs.d_dma_tx, total_b);
        kern::tp2::k_tp2_add_blk128_i8_sym<false><<<static_cast<unsigned>(((nc >> 2) + 255) / 256), 256, 0, rs.compute_stream>>>(
            tx_i8, tx_sc, rx_i8, rx_sc, nc, d_ptr, rs.d_timeout_flag);
      } else {
        const size_t payload_b = static_cast<size_t>(nc) * sizeof(__half);
        const size_t sc_off = kern::tp2::tp2_align256(payload_b);
        const size_t total_b = sc_off + kern::tp2::tp2_align256(static_cast<size_t>(rc) * sizeof(float));
        __half* tx_f16 = reinterpret_cast<__half*>(rs.d_dma_tx);
        float* tx_sc = reinterpret_cast<float*>(rs.d_dma_tx + sc_off);
        const __half* rx_f16 = reinterpret_cast<const __half*>(rx_buf);
        const float* rx_sc = reinterpret_cast<const float*>(rx_buf + sc_off);
        if ((D & 7) == 0) {
          kern::tp2::k_tp2_pack_row_scaled_f16_vec<<<rc, 256, 0, rs.compute_stream>>>(
              s_ptr, rc, D, tx_f16, tx_sc);
        } else {
          kern::tp2::k_tp2_pack_row_scaled_f16<<<rc, 256, 0, rs.compute_stream>>>(
              s_ptr, rc, D, tx_f16, tx_sc);
        }
        p2p_dma_exchange_bytes(rs, peer, slot, sid, rs.d_dma_tx, total_b);
        if ((D & 7) == 0) {
          kern::tp2::k_tp2_add_row_scaled_f16_vec<false><<<static_cast<unsigned>(((nc >> 3) + 255) / 256), 256, 0, rs.compute_stream>>>(
              tx_f16, tx_sc, rx_f16, rx_sc, rc, D, d_ptr, rs.d_timeout_flag);
        } else {
          kern::tp2::k_tp2_add_row_scaled_f16_sym<<<static_cast<unsigned>((nc + 255) / 256), 256, 0, rs.compute_stream>>>(
              tx_f16, tx_sc, rx_f16, rx_sc, rc, D, d_ptr, rs.d_timeout_flag);
        }
      }
    }
  }

  void tp2_allgather(int r, const float* d_src_local, float* d_dst_full,
                     int M, int d_local, int& sync_id, bool allow_ll128) {
    (void)allow_ll128;
    auto& rs = ranks_[r];
    auto& peer = ranks_[1 - r];
    const int64_t n_local = static_cast<int64_t>(M) * static_cast<int64_t>(d_local);
    const int d_full = d_local * 2;

    if (!use_p2p_) {
      // Tier 1: Ultra-low-latency 1-CTA Single-Flag LL128 AllGather (`n_local <= 28672`)
      if (n_local <= kern::tp2::kHostLl1281CtaMaxElems && (d_local & 7) == 0) {
        ensure_sync_id_budget(rs, sync_id);
        const int sid = sync_id++;
        kern::tp2::launch_tp2_bounded_allgather(
            /*is_host_ring=*/true, tp_exact_wire_f32_, /*grid=*/1,
            d_host_ring_ptr_[r], d_host_ring_ptr_[r], ll128_lo_, r, rs.d_epoch, sid,
            d_src_local, d_dst_full, M, d_local, rs.d_timeout_flag, rs.compute_stream);
        return;
      }

      // Tier 2 & Tier 3: Graph-Capturable Hardware Copy-Engine Host-DMA AllGather
      for (int r0 = 0; r0 < M; r0 += dma_max_rows_) {
        ensure_sync_id_budget(rs, sync_id);
        const int sid = sync_id++;
        const int slot = sid & (kern::tp2::kLl128RingSlots - 1);
        const int rc = std::min(dma_max_rows_, M - r0);
        const int64_t nc = static_cast<int64_t>(rc) * d_local;
        const float* s_ptr = d_src_local + static_cast<int64_t>(r0) * d_local;
        float* d_ptr = d_dst_full + static_cast<int64_t>(r0) * d_full;

        if (tp_exact_wire_f32_) {
          const size_t total_b = static_cast<size_t>(nc) * sizeof(float);
          hostdma_exchange_bytes(rs, r, slot, sid, s_ptr, rs.d_dma_rx, total_b);
          const float* p0 = (r == 0) ? s_ptr : reinterpret_cast<const float*>(rs.d_dma_rx);
          const float* p1 = (r == 0) ? reinterpret_cast<const float*>(rs.d_dma_rx) : s_ptr;
          kern::tp2::k_tp2_unpack_allgather_f32<<<static_cast<unsigned>((nc + 255) / 256), 256, 0, rs.compute_stream>>>(
              p0, p1, rc, d_local, d_ptr, rs.d_timeout_flag);
        } else if (tp_wire_i8_ && (d_local & 127) == 0) {
          const size_t payload_b = static_cast<size_t>(nc);
          const size_t sc_off = kern::tp2::tp2_align256(payload_b);
          const int64_t n_blks = nc >> 7;
          const size_t total_b = sc_off + kern::tp2::tp2_align256(static_cast<size_t>(n_blks) * sizeof(float));
          int8_t* tx_i8 = reinterpret_cast<int8_t*>(rs.d_dma_tx);
          float* tx_sc = reinterpret_cast<float*>(rs.d_dma_tx + sc_off);
          const int8_t* rx_i8 = reinterpret_cast<const int8_t*>(rs.d_dma_rx);
          const float* rx_sc = reinterpret_cast<const float*>(rs.d_dma_rx + sc_off);
          kern::tp2::k_tp2_pack_blk128_i8<<<static_cast<unsigned>((n_blks + 7) / 8), 256, 0, rs.compute_stream>>>(
              s_ptr, nc, tx_i8, tx_sc);
          hostdma_exchange_bytes(rs, r, slot, sid, rs.d_dma_tx, rs.d_dma_rx, total_b);
          const int8_t* i0 = (r == 0) ? tx_i8 : rx_i8;
          const float* s0 = (r == 0) ? tx_sc : rx_sc;
          const int8_t* i1 = (r == 0) ? rx_i8 : tx_i8;
          const float* s1 = (r == 0) ? rx_sc : tx_sc;
          kern::tp2::k_tp2_unpack_allgather_blk128_i8<<<static_cast<unsigned>(((nc >> 2) + 255) / 256), 256, 0, rs.compute_stream>>>(
              i0, s0, i1, s1, rc, d_local, d_ptr, rs.d_timeout_flag);
        } else {
          const size_t payload_b = static_cast<size_t>(nc) * sizeof(__half);
          const size_t sc_off = kern::tp2::tp2_align256(payload_b);
          const size_t total_b = sc_off + kern::tp2::tp2_align256(static_cast<size_t>(rc) * sizeof(float));
          __half* tx_f16 = reinterpret_cast<__half*>(rs.d_dma_tx);
          float* tx_sc = reinterpret_cast<float*>(rs.d_dma_tx + sc_off);
          const __half* rx_f16 = reinterpret_cast<const __half*>(rs.d_dma_rx);
          const float* rx_sc = reinterpret_cast<const float*>(rs.d_dma_rx + sc_off);
          if ((d_local & 7) == 0) {
            kern::tp2::k_tp2_pack_row_scaled_f16_vec<<<rc, 256, 0, rs.compute_stream>>>(
                s_ptr, rc, d_local, tx_f16, tx_sc);
          } else {
            kern::tp2::k_tp2_pack_row_scaled_f16<<<rc, 256, 0, rs.compute_stream>>>(
                s_ptr, rc, d_local, tx_f16, tx_sc);
          }
          hostdma_exchange_bytes(rs, r, slot, sid, rs.d_dma_tx, rs.d_dma_rx, total_b);
          const __half* h0 = (r == 0) ? tx_f16 : rx_f16;
          const float* s0 = (r == 0) ? tx_sc : rx_sc;
          const __half* h1 = (r == 0) ? rx_f16 : tx_f16;
          const float* s1 = (r == 0) ? rx_sc : tx_sc;
          if ((d_local & 7) == 0) {
            kern::tp2::k_tp2_unpack_allgather_row_scaled_f16_vec<<<static_cast<unsigned>(((nc >> 3) + 255) / 256), 256, 0, rs.compute_stream>>>(
                h0, s0, h1, s1, rc, d_local, d_ptr, rs.d_timeout_flag);
          } else {
            kern::tp2::k_tp2_unpack_allgather_row_scaled_f16<<<static_cast<unsigned>((nc + 255) / 256), 256, 0, rs.compute_stream>>>(
                h0, s0, h1, s1, rc, d_local, d_ptr, rs.d_timeout_flag);
          }
        }
      }
      return;
    }

    // 3-Tier Direct-Push P2P AllGather (100% Graph-Capturable, Zero Host Barriers!):
    if (n_local <= p2p_bounded_max_elems_ && (d_local & 7) == 0) {
      ensure_sync_id_budget(rs, sync_id);
      const int sid = sync_id++;
      const int grid = choose_p2p_bounded_grid(n_local);
      kern::tp2::launch_tp2_bounded_allgather(
          /*is_host_ring=*/false, tp_exact_wire_f32_, grid,
          peer.d_p2p_inbox, rs.d_p2p_inbox, ll128_lo_, r, rs.d_epoch, sid,
          d_src_local, d_dst_full, M, d_local, rs.d_timeout_flag, rs.compute_stream);
      return;
    }

    // Tier 3 (Bulk P2P): Rotating 4-Slot Hardware Copy-Engine UVA `cudaMemcpyAsync(D2D)` + VRAM Flag!
    for (int r0 = 0; r0 < M; r0 += dma_max_rows_) {
      ensure_sync_id_budget(rs, sync_id);
      const int sid = sync_id++;
      const int slot = sid & (kern::tp2::kLl128RingSlots - 1);
      const int rc = std::min(dma_max_rows_, M - r0);
      const int64_t nc = static_cast<int64_t>(rc) * d_local;
      const float* s_ptr = d_src_local + static_cast<int64_t>(r0) * d_local;
      float* d_ptr = d_dst_full + static_cast<int64_t>(r0) * d_full;
      uint8_t* rx_buf = rs.d_p2p_rx[slot];

      if (tp_exact_wire_f32_) {
        const size_t total_b = static_cast<size_t>(nc) * sizeof(float);
        p2p_dma_exchange_bytes(rs, peer, slot, sid, s_ptr, total_b);
        const float* p0 = (r == 0) ? s_ptr : reinterpret_cast<const float*>(rx_buf);
        const float* p1 = (r == 0) ? reinterpret_cast<const float*>(rx_buf) : s_ptr;
        kern::tp2::k_tp2_unpack_allgather_f32<<<static_cast<unsigned>((nc + 255) / 256), 256, 0, rs.compute_stream>>>(
            p0, p1, rc, d_local, d_ptr, rs.d_timeout_flag);
      } else if (tp_wire_i8_ && (d_local & 127) == 0) {
        const size_t payload_b = static_cast<size_t>(nc);
        const size_t sc_off = kern::tp2::tp2_align256(payload_b);
        const int64_t n_blks = nc >> 7;
        const size_t total_b = sc_off + kern::tp2::tp2_align256(static_cast<size_t>(n_blks) * sizeof(float));
        int8_t* tx_i8 = reinterpret_cast<int8_t*>(rs.d_dma_tx);
        float* tx_sc = reinterpret_cast<float*>(rs.d_dma_tx + sc_off);
        const int8_t* rx_i8 = reinterpret_cast<const int8_t*>(rx_buf);
        const float* rx_sc = reinterpret_cast<const float*>(rx_buf + sc_off);
        kern::tp2::k_tp2_pack_blk128_i8<<<static_cast<unsigned>((n_blks + 7) / 8), 256, 0, rs.compute_stream>>>(
            s_ptr, nc, tx_i8, tx_sc);
        p2p_dma_exchange_bytes(rs, peer, slot, sid, rs.d_dma_tx, total_b);
        const int8_t* i0 = (r == 0) ? tx_i8 : rx_i8;
        const float* s0 = (r == 0) ? tx_sc : rx_sc;
        const int8_t* i1 = (r == 0) ? rx_i8 : tx_i8;
        const float* s1 = (r == 0) ? rx_sc : tx_sc;
        kern::tp2::k_tp2_unpack_allgather_blk128_i8<<<static_cast<unsigned>(((nc >> 2) + 255) / 256), 256, 0, rs.compute_stream>>>(
            i0, s0, i1, s1, rc, d_local, d_ptr, rs.d_timeout_flag);
      } else {
        const size_t payload_b = static_cast<size_t>(nc) * sizeof(__half);
        const size_t sc_off = kern::tp2::tp2_align256(payload_b);
        const size_t total_b = sc_off + kern::tp2::tp2_align256(static_cast<size_t>(rc) * sizeof(float));
        __half* tx_f16 = reinterpret_cast<__half*>(rs.d_dma_tx);
        float* tx_sc = reinterpret_cast<float*>(rs.d_dma_tx + sc_off);
        const __half* rx_f16 = reinterpret_cast<const __half*>(rx_buf);
        const float* rx_sc = reinterpret_cast<const float*>(rx_buf + sc_off);
        if ((d_local & 7) == 0) {
          kern::tp2::k_tp2_pack_row_scaled_f16_vec<<<rc, 256, 0, rs.compute_stream>>>(
              s_ptr, rc, d_local, tx_f16, tx_sc);
        } else {
          kern::tp2::k_tp2_pack_row_scaled_f16<<<rc, 256, 0, rs.compute_stream>>>(
              s_ptr, rc, d_local, tx_f16, tx_sc);
        }
        p2p_dma_exchange_bytes(rs, peer, slot, sid, rs.d_dma_tx, total_b);
        const __half* h0 = (r == 0) ? tx_f16 : rx_f16;
        const float* s0 = (r == 0) ? tx_sc : rx_sc;
        const __half* h1 = (r == 0) ? rx_f16 : tx_f16;
        const float* s1 = (r == 0) ? rx_sc : tx_sc;
        if ((d_local & 7) == 0) {
          kern::tp2::k_tp2_unpack_allgather_row_scaled_f16_vec<<<static_cast<unsigned>(((nc >> 3) + 255) / 256), 256, 0, rs.compute_stream>>>(
              h0, s0, h1, s1, rc, d_local, d_ptr, rs.d_timeout_flag);
        } else {
          kern::tp2::k_tp2_unpack_allgather_row_scaled_f16<<<static_cast<unsigned>((nc + 255) / 256), 256, 0, rs.compute_stream>>>(
              h0, s0, h1, s1, rc, d_local, d_ptr, rs.d_timeout_flag);
        }
      }
    }
  }

  // ---- Vocab-Sharded LM Head per Rank ----
  void run_lm_head_slice_rank(Tp2RankState& rs, const float* d_final_in, int logit_rows, int argmax_off,
                              bool need_host_logits, bool want_top20, bool keep_device_logits) {
    const auto& head = rs.head_shard;
    const bool head_a16 = use_a16_for_rot(head.rot_in);
    bool fused_nr = false;
    if (!head.is_exact && !head_a16 && spec_.norm_kind == model::NormKind::RMSNorm && !rs.d_output_norm_bias) {
      if (is_fitq2_) {
        fused_nr = vx::dense_fitq2::launch_fitq2_rmsnorm_rot_a8(
            d_final_in, rs.d_output_norm, spec_.rms_eps, spec_.norm_add_unit_offset,
            head.d_sign_in, logit_rows, spec_.n_embd, head.rot_in, head.a8_block_size,
            rs.d_act_i8, rs.d_act_scale, rs.d_act_sum, rs.d_act_wsum, nullptr, rs.compute_stream);
      } else {
        fused_nr = vx::dense_fitq1::launch_m5_fitq1_rmsnorm_rot_a8(
            d_final_in, rs.d_output_norm, spec_.rms_eps, spec_.norm_add_unit_offset,
            head.d_sign_in, logit_rows, spec_.n_embd, head.rot_in,
            rs.d_act_i8, rs.d_act_scale, rs.d_act_sum, nullptr, rs.compute_stream);
      }
    }
    if (!fused_nr) {
      apply_norm(rs, d_final_in, rs.d_output_norm, rs.d_output_norm_bias, logit_rows, rs.d_x_norm);
      if (!head.is_exact) {
        rotate_input(rs, rs.d_x_norm, head.d_sign_in, logit_rows, spec_.n_embd, head.rot_in,
                     rs.d_act_i8, rs.d_act_scale, rs.d_act_sum, rs.d_rot_f32_tmp, rs.d_act_wsum);
      }
    }

    // Zero-`d_logits` fused Packed FITQ 2.0 sharded LM head + Argmax (`rot_out == 1`, global `rs.v0 + row` + `max_val`!)
    if (!head.is_exact && head.is_fitq2 && !head.is_plain8 && head.rot_out == 1 && !head_a16 &&
        !need_host_logits && !want_top20 && !keep_device_logits && spec_.output_multiplier > 0.0f &&
        (spec_.n_embd & 15) == 0 && (rs.v_local & 15) == 0 &&
        logit_rows <= 8 && logit_rows <= kMaxBatchTokens) {
      vx::dense_fitq2::launch_fitq2_packed_lm_head_argmax(
          head.code, head.d_streams, head.d_s_row_f32, head.unit, head.a8_block_size,
          rs.d_act_i8, rs.d_act_scale, rs.d_act_sum, rs.d_act_wsum,
          logit_rows, rs.v_local, rs.v0, spec_.n_embd,
          spec_.output_multiplier, spec_.final_logit_softcap,
          rs.d_lm_blk_val, rs.d_lm_blk_idx,
          rs.d_argmax + argmax_off, rs.d_lm_max_val + argmax_off, rs.compute_stream);
      return;
    }

    // Zero-`d_logits` fused Plain8 sharded LM head + Argmax (writes BOTH global `rs.v0 + local_idx` AND `max_val`!).
    if (!head.is_exact && head.is_plain8 && head.rot_out == 1 &&
        !need_host_logits && !want_top20 && !keep_device_logits && spec_.output_multiplier > 0.0f) {
      if (head.is_fitq2) {
        if (!head_a16 && (spec_.n_embd & 15) == 0 && logit_rows <= kMaxBatchTokens) {
          vx::dense_fitq2::launch_fitq2_plain8_lm_head_argmax(
              head.d_u8, head.d_s_row_f32, head.a8_block_size,
              rs.d_act_i8, rs.d_act_scale,
              logit_rows, rs.v_local, spec_.n_embd,
              rs.d_lm_blk_val, rs.d_lm_blk_idx,
              rs.d_argmax + argmax_off, rs.d_lm_max_val + argmax_off, rs.compute_stream);
          if (rs.v0 != 0) {
            k_tp2_add_v0_argmax<<<(logit_rows + 63) / 64, 64, 0, rs.compute_stream>>>(
                rs.d_argmax + argmax_off, rs.v0, logit_rows);
          }
          return;
        }
      } else {
        if (logit_rows >= 2 && !head_a16 && (spec_.n_embd & 31) == 0 && logit_rows <= kMaxBatchTokens) {
          const bool ok = vx::dense_fitq1::launch_m5_fitq1_plain8_imma_lm_argmax(
              head.d_u8, head.d_s_row,
              rs.d_act_i8, rs.d_act_scale, rs.d_act_sum,
              logit_rows, rs.v_local, rs.v0, spec_.n_embd,
              rs.d_lm_blk_val, rs.d_lm_blk_idx,
              rs.d_lm_max_val + argmax_off, rs.d_argmax + argmax_off, rs.compute_stream);
          if (ok) return;
        }
        if (logit_rows <= 4 && (spec_.n_embd & 15) == 0) {
          const bool ok = vx::dense_fitq1::launch_m5_fitq1_plain8_lm_argmax(
              head.d_u8, head.d_s_row,
              rs.d_act_i8, rs.d_act_scale, rs.d_act_sum,
              head_a16 ? rs.d_rot_f32_tmp : nullptr,
              logit_rows, rs.v_local, rs.v0, spec_.n_embd, head_a16,
              rs.d_lm_blk_val, rs.d_lm_blk_idx,
              rs.d_lm_max_val + argmax_off, rs.d_argmax + argmax_off, rs.compute_stream);
          if (ok) return;
        }
      }
    }

    // Materialized sharded `d_logits[logit_rows, rs.v_local]` + Top20/Argmax
    linear_prerot(rs, head, logit_rows,
                  rs.d_act_i8, rs.d_act_scale, rs.d_act_sum,
                  head_a16 ? rs.d_rot_f32_tmp : nullptr,
                  rs.d_logits, rs.v_local, /*add_to_y=*/false, nullptr, rs.d_x_norm, spec_.n_embd);

    if (want_top20) {
      kern::gpu::launch_logit_softcap_and_topk20(
          rs.compute_stream, rs.d_logits, logit_rows, rs.v_local,
          spec_.final_logit_softcap, spec_.output_multiplier, need_host_logits,
          rs.d_top20_s1_val, rs.d_top20_s1_idx, rs.d_top20_val, rs.d_top20_idx, rs.d_argmax + argmax_off);
    } else {
      // Reuse top20 path or argmax + grab local max value via `k_tp2_extract_argmax_vals`!
      kern::gpu::launch_logit_softcap_and_argmax(
          rs.compute_stream, rs.d_logits, logit_rows, rs.v_local,
          spec_.final_logit_softcap, rs.d_argmax + argmax_off, spec_.output_multiplier,
          need_host_logits, rs.d_argmax_pval, rs.d_argmax_pidx);
      extract_shard_argmax_vals(rs, logit_rows, argmax_off, need_host_logits);
    }
  }

  void extract_shard_argmax_vals(Tp2RankState& rs, int rows, int argmax_off, bool already_scaled) {
    const float mult = already_scaled ? 1.0f : spec_.output_multiplier;
    const float cap = already_scaled ? 0.0f : spec_.final_logit_softcap;
    k_tp2_gather_argmax_val_and_offset<<<(rows + 63) / 64, 64, 0, rs.compute_stream>>>(
        rs.d_logits, rs.v_local, rs.v0, mult, cap, rows,
        rs.d_argmax + argmax_off, rs.d_lm_max_val + argmax_off);
  }

  void run_lm_head_rank(Tp2RankState& rs, const float* d_final_in, int logit_rows,
                        bool need_host_logits, bool want_top20, bool keep_device_logits) {
    if (logit_rows <= logit_row_cap_) {
      run_lm_head_slice_rank(rs, d_final_in, logit_rows, 0, need_host_logits, want_top20, keep_device_logits);
      return;
    }
    if (need_host_logits || want_top20 || keep_device_logits) {
      vx::fail("Fitq1Tp2Backend::run_lm_head_rank: logit_rows {} > cap {}", logit_rows, logit_row_cap_);
    }
    for (int off = 0; off < logit_rows; off += logit_row_cap_) {
      const int chunk = std::min(logit_row_cap_, logit_rows - off);
      run_lm_head_slice_rank(rs, d_final_in + static_cast<size_t>(off) * spec_.n_embd,
                             chunk, off, false, false, false);
    }
  }

  void collect_merged_argmax(int rows, int32_t* argmax_out) {
    exec_->run_both([&](int r) {
      auto& rs = ranks_[r];
      AXD_TP2_CK(cudaMemcpyAsync(rs.h_argmax_pin, rs.d_argmax,
                                 static_cast<size_t>(rows) * sizeof(int32_t),
                                 cudaMemcpyDeviceToHost, rs.compute_stream));
      AXD_TP2_CK(cudaMemcpyAsync(rs.h_lm_max_val_pin, rs.d_lm_max_val,
                                 static_cast<size_t>(rows) * sizeof(float),
                                 cudaMemcpyDeviceToHost, rs.compute_stream));
      if (rs.d_timeout_flag && rs.h_timeout_pin) {
        AXD_TP2_CK(cudaMemcpyAsync(rs.h_timeout_pin, rs.d_timeout_flag, sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, rs.compute_stream));
      }
      AXD_TP2_CK(cudaStreamSynchronize(rs.compute_stream));
      rs.embd_pin_pending = false;
    });
    const uint32_t to0 = ranks_[0].h_timeout_pin ? *ranks_[0].h_timeout_pin : 0u;
    const uint32_t to1 = ranks_[1].h_timeout_pin ? *ranks_[1].h_timeout_pin : 0u;
    if (to0 != 0u || to1 != 0u) {
      handle_collective_timeout("collect_merged_argmax", to0, to1);
    }
    if (!argmax_out) return;
    for (int m = 0; m < rows; ++m) {
      const float v0 = ranks_[0].h_lm_max_val_pin[m];
      const float v1 = ranks_[1].h_lm_max_val_pin[m];
      argmax_out[m] = (v0 >= v1) ? ranks_[0].h_argmax_pin[m] : ranks_[1].h_argmax_pin[m];
    }
  }

  void collect_merged_top20(int rows, Top20Row* top20_out, int32_t* argmax_out) {
    const size_t k_cnt = static_cast<size_t>(rows) * kern::gpu::kTopK20;
    exec_->run_both([&](int r) {
      auto& rs = ranks_[r];
      AXD_TP2_CK(cudaMemcpyAsync(rs.h_top20_val_pin, rs.d_top20_val, k_cnt * sizeof(float),
                                 cudaMemcpyDeviceToHost, rs.compute_stream));
      AXD_TP2_CK(cudaMemcpyAsync(rs.h_top20_idx_pin, rs.d_top20_idx, k_cnt * sizeof(int32_t),
                                 cudaMemcpyDeviceToHost, rs.compute_stream));
      if (rs.d_timeout_flag && rs.h_timeout_pin) {
        AXD_TP2_CK(cudaMemcpyAsync(rs.h_timeout_pin, rs.d_timeout_flag, sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, rs.compute_stream));
      }
      AXD_TP2_CK(cudaStreamSynchronize(rs.compute_stream));
      rs.embd_pin_pending = false;
    });
    const uint32_t to0 = ranks_[0].h_timeout_pin ? *ranks_[0].h_timeout_pin : 0u;
    const uint32_t to1 = ranks_[1].h_timeout_pin ? *ranks_[1].h_timeout_pin : 0u;
    if (to0 != 0u || to1 != 0u) {
      handle_collective_timeout("collect_merged_top20", to0, to1);
    }
    std::array<std::pair<float, int32_t>, Top20Row::kK * 2> tmp{};
    for (int m = 0; m < rows; ++m) {
      for (int k = 0; k < Top20Row::kK; ++k) {
        const size_t off = static_cast<size_t>(m) * Top20Row::kK + static_cast<size_t>(k);
        tmp[static_cast<size_t>(k)] = {ranks_[0].h_top20_val_pin[off], ranks_[0].v0 + ranks_[0].h_top20_idx_pin[off]};
        tmp[static_cast<size_t>(Top20Row::kK + k)] = {ranks_[1].h_top20_val_pin[off], ranks_[1].v0 + ranks_[1].h_top20_idx_pin[off]};
      }
      std::sort(tmp.begin(), tmp.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
      });
      if (top20_out) {
        for (int k = 0; k < Top20Row::kK; ++k) {
          top20_out[m].vals[k] = tmp[static_cast<size_t>(k)].first;
          top20_out[m].ids[k] = tmp[static_cast<size_t>(k)].second;
        }
      }
      if (argmax_out) argmax_out[m] = tmp[0].second;
    }
  }

  // ---- Per-Rank Full Transformer Body Execution (Capturable into Multi-GPU CUDA Graphs!) ----
  void run_tp2_body_rank(int r, int M, int prefix_before,
                         bool has_slots_swa, bool has_slots_glob, bool has_tree_mask,
                         bool is_prefill_chunk, bool last_token_logits_only,
                         bool need_host_logits, bool want_top20, bool skip_lm_head,
                         bool keep_device_logits, bool allow_ll128,
                         const int32_t* d_prefix_len_ptr,
                         const Tp2BatchRunArgs* batch_args,
                         int single_paged_slot,
                         bool has_vision_blocks,
                         bool prof_step) {
    auto& rs = ranks_[r];
    const float post_eps = spec_.effective_post_rms_eps();
    const int32_t* d_ss = has_slots_swa ? rs.d_slots_swa : nullptr;
    const int32_t* d_sg = has_slots_glob ? rs.d_slots_glob : nullptr;
    const uint32_t* d_tm = has_tree_mask ? rs.d_tree_mask : nullptr;
    const int32_t* d_vis_bid = has_vision_blocks ? rs.d_vision_block_id : nullptr;
    const int32_t* single_bt_swa = (single_paged_slot >= 0 && has_swa_layers_)
                                       ? (rs.d_block_tables_swa + static_cast<size_t>(single_paged_slot) * bt_stride_)
                                       : nullptr;
    const int32_t* single_bt_glob = (single_paged_slot >= 0)
                                        ? (rs.d_block_tables_glob + static_cast<size_t>(single_paged_slot) * bt_stride_)
                                        : nullptr;

    // Always bump device-resident step epoch (used by ALL collective tiers: P2P Tier 1/2/3 & Host-DMA Tier 1/2/3!).
    kern::tp2::k_tp2_bump_epoch<<<1, 1, 0, rs.compute_stream>>>(rs.d_epoch);

    double t_attn_c = 0.0, t_attn_comm = 0.0, t_ffn_c = 0.0, t_ffn_comm = 0.0, t_post = 0.0, t_head = 0.0;
    auto ptic = [&]() {
      if (prof_step && r == 0) AXD_TP2_CK(cudaEventRecord(rs.prof_ev0, rs.compute_stream));
    };
    auto ptoc = [&](double& acc) {
      if (prof_step && r == 0) {
        AXD_TP2_CK(cudaEventRecord(rs.prof_ev1, rs.compute_stream));
        AXD_TP2_CK(cudaEventSynchronize(rs.prof_ev1));
        float ms = 0.0f;
        AXD_TP2_CK(cudaEventElapsedTime(&ms, rs.prof_ev0, rs.prof_ev1));
        acc += static_cast<double>(ms);
      }
    };

    int sync_id = 0;
    bool next_attn_in_ready = false;

    for (int l = 0; l < spec_.n_layer; ++l) {
      const auto& ls = spec_.layers[static_cast<size_t>(l)];
      const auto& sm = shard_meta_[static_cast<size_t>(l)];
      const auto& rt = rs.layers[static_cast<size_t>(l)];
      const bool cur_attn_in_ready = next_attn_in_ready;
      next_attn_in_ready = false;

      // ========== 1. ATTENTION SUB-LAYER ==========
      ptic();
      const DevTp2Mat* shared_in = rt.shared_attn_in_mat(ls.k_eq_v, ls.has_attn_gate);
      bool shared_rot_ready = false;
      if (shared_in != nullptr) {
        if (cur_attn_in_ready) {
          shared_rot_ready = true;
        } else {
          const bool fused_nr =
              !use_a16_for_rot(shared_in->rot_in) && spec_.norm_kind == model::NormKind::RMSNorm && !rt.d_attn_norm_bias &&
              (is_fitq2_
                   ? vx::dense_fitq2::launch_fitq2_rmsnorm_rot_a8(
                         rs.d_x, rt.d_attn_norm, spec_.rms_eps, spec_.norm_add_unit_offset,
                         shared_in->d_sign_in, M, spec_.n_embd, shared_in->rot_in, a8_block_size_,
                         rs.d_act_i8, rs.d_act_scale, rs.d_act_sum, rs.d_act_wsum, nullptr, rs.compute_stream)
                   : vx::dense_fitq1::launch_m5_fitq1_rmsnorm_rot_a8(
                         rs.d_x, rt.d_attn_norm, spec_.rms_eps, spec_.norm_add_unit_offset,
                         shared_in->d_sign_in, M, spec_.n_embd, shared_in->rot_in,
                         rs.d_act_i8, rs.d_act_scale, rs.d_act_sum, nullptr, rs.compute_stream));
          if (fused_nr) {
            shared_rot_ready = true;
          } else {
            apply_norm(rs, rs.d_x, rt.d_attn_norm, rt.d_attn_norm_bias, M, rs.d_x_norm);
            rotate_input(rs, rs.d_x_norm, shared_in->d_sign_in, M, spec_.n_embd, shared_in->rot_in,
                         rs.d_act_i8, rs.d_act_scale, rs.d_act_sum, rs.d_rot_f32_tmp, rs.d_act_wsum);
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
            segs2.y[i] = (kind == 0) ? rs.d_q
                         : ((kind == 1) ? rs.d_k_raw
                            : ((kind == 2) ? rs.d_v_raw : rs.d_attn_gate));
            segs2.end_row[i] = rt.qkvg_end_row[i];
            segs2.ldy[i] = rt.qkvg_ldy[i];
          }
          vx::dense_fitq2::launch_fitq2_packed_linear_segs(
              rt.wqkvg.code, rt.wqkvg.d_streams, rt.wqkvg.d_s_row_f32, rt.wqkvg.d_out_signs,
              rt.wqkvg.unit, rt.wqkvg.rot_out, rt.wqkvg.a8_block_size,
              rs.d_act_i8, rs.d_act_scale, rs.d_act_sum, rs.d_act_wsum,
              qkvg_a16 ? rs.d_rot_f32_tmp : nullptr,
              M, rt.wqkvg.nrows, rt.wqkvg.ncols, segs2, /*add_to_y=*/false,
              qkvg_a16, false, rs.compute_stream);
        } else {
          vx::dense_fitq1::Fitq1OutSeg4 segs{};
          segs.nseg = rt.qkvg_nseg;
          for (int i = 0; i < rt.qkvg_nseg; ++i) {
            const uint8_t kind = rt.qkvg_seg_kind[i];
            segs.y[i] = (kind == 0) ? rs.d_q
                        : ((kind == 1) ? rs.d_k_raw
                           : ((kind == 2) ? rs.d_v_raw : rs.d_attn_gate));
            segs.end_row[i] = rt.qkvg_end_row[i];
            segs.ldy[i] = rt.qkvg_ldy[i];
          }
          vx::dense_fitq1::launch_m5_fitq1_packed_linear_segs(
              rt.wqkvg.code, rt.wqkvg.d_streams, rt.wqkvg.d_s_row, rt.wqkvg.d_out_signs,
              rt.wqkvg.unit, rt.wqkvg.c256, rt.wqkvg.rot_out,
              rs.d_act_i8, rs.d_act_scale, rs.d_act_sum,
              qkvg_a16 ? rs.d_rot_f32_tmp : nullptr,
              M, rt.wqkvg.nrows, rt.wqkvg.ncols, segs, /*add_to_y=*/false,
              qkvg_a16, false, rs.compute_stream,
              is_prefill_chunk && imma4_attn_prefill_enabled());
        }
      } else {
        bool rot_valid = shared_rot_ready;
        if (!shared_rot_ready) {
          apply_norm(rs, rs.d_x, rt.d_attn_norm, rt.d_attn_norm_bias, M, rs.d_x_norm);
          if (!rt.wq.is_exact) {
            rotate_input(rs, rs.d_x_norm, rt.wq.d_sign_in, M, spec_.n_embd, rt.wq.rot_in,
                         rs.d_act_i8, rs.d_act_scale, rs.d_act_sum, rs.d_rot_f32_tmp);
            rot_valid = true;
          }
        }
        auto proj_a = [&](const DevTp2Mat& w, float* y_dst) {
          if (!w.valid) return;
          if (!w.is_exact && (!rot_valid || (!rt.qkvg_share_rot && &w != &rt.wq))) {
            rotate_input(rs, rs.d_x_norm, w.d_sign_in, M, spec_.n_embd, w.rot_in,
                         rs.d_act_i8, rs.d_act_scale, rs.d_act_sum, rs.d_rot_f32_tmp);
            rot_valid = true;
          }
          linear_prerot(rs, w, M, rs.d_act_i8, rs.d_act_scale, rs.d_act_sum,
                        use_a16_for_rot(w.rot_in) ? rs.d_rot_f32_tmp : nullptr,
                        y_dst, w.nrows, false, nullptr, rs.d_x_norm, spec_.n_embd,
                        is_prefill_chunk && imma4_attn_prefill_enabled());
        };
        proj_a(rt.wq, rs.d_q);
        proj_a(rt.wk, rs.d_k_raw);
        if (!ls.k_eq_v) proj_a(rt.wv, rs.d_v_raw);
        if (ls.has_attn_gate) proj_a(rt.wgate, rs.d_attn_gate);
      }

      // QK-Norm + RoPE + KV Cache Write + FlashAttention (on sharded `n_head_local` / `n_head_kv_local`!)
      const bool use_long_rope = (rt.d_rope_inv_freq_long != nullptr) && ((prefix_before + M) > ls.rope_llama3_orig_ctx);
      const float* d_rope_tbl = use_long_rope ? rt.d_rope_inv_freq_long : rt.d_rope_inv_freq_short;
      const float rope_mscale = use_long_rope ? rt.rope_mscale_long : rt.rope_mscale_short;
      const int32_t* d_layer_slots = ls.is_sliding ? d_ss : d_sg;
      const int32_t* d_layer_bt_single = ls.is_sliding ? single_bt_swa : single_bt_glob;
      const int32_t* d_layer_bt_batch = batch_args ? (use_paged_kv_ ? (ls.is_sliding ? rs.d_block_tables_swa : rs.d_block_tables_glob) : nullptr) : nullptr;
      const int bt_stride_batch = batch_args ? batch_args->bt_stride : 0;
      const int32_t* d_attn_slots = (batch_args == nullptr && d_layer_bt_single != nullptr && d_tm == nullptr)
                                        ? nullptr
                                        : d_layer_slots;
      const int ring_or_cap = ls.is_sliding ? rt.swa_ring_cap : rt.kv_cap_tokens;
      const int prep_items = M * (sm.n_head_local + sm.n_head_kv_local);
      const int prep_grid = std::min(1024, (prep_items + 7) / 8);

      const bool can_fuse_comb_sg =
          !sm.wo_row_sharded && !sm.wo_replicated && !kv_fp4_ && !rt.wo.is_exact && !cfg_.exact_fp32_fitq &&
          ((ls.head_dim == 128 || ls.head_dim == 256 || ls.head_dim == 512) && sm.n_head_local <= 64 && sm.q_local <= 8192 &&
           (is_fitq2_
                ? ((rt.wo.rot_in == 128 && (sm.q_local & 127) == 0) ||
                   (rt.wo.rot_in == 256 && (sm.q_local & 255) == 0) ||
                   (rt.wo.rot_in == 512 && (sm.q_local & 511) == 0))
                : ((rt.wo.rot_in == 512 && (sm.q_local & 511) == 0) ||
                   (rt.wo.rot_in == 256 && (sm.q_local & 255) == 0))));
      kern::gpu::FlashSpecDeferCombine defer_comb{};

      const size_t slot_row_off =
          (!use_paged_kv_ && batch_args == nullptr && active_prefill_slot_ > 0)
              ? (static_cast<size_t>(active_prefill_slot_) * static_cast<size_t>(rt.kv_cap_tokens))
              : 0u;
      const size_t kv_row_bytes = kv_fp4_ ? static_cast<size_t>(sm.kv_local >> 1)
                                          : (static_cast<size_t>(sm.kv_local) * (kv_int8_ ? sizeof(int8_t) : sizeof(__half)));
      const size_t sc_per_row = kv_fp4_ ? static_cast<size_t>(sm.kv_local >> 5)
                                        : static_cast<size_t>(sm.n_head_kv_local);
      void* k_cache_eff = static_cast<uint8_t*>(rt.d_k_cache) + slot_row_off * kv_row_bytes;
      void* v_cache_eff = static_cast<uint8_t*>(rt.d_v_cache) + slot_row_off * kv_row_bytes;
      __half* k_scale_eff = rt.d_k_scale ? (rt.d_k_scale + slot_row_off * sc_per_row) : nullptr;
      __half* v_scale_eff = rt.d_v_scale ? (rt.d_v_scale + slot_row_off * sc_per_row) : nullptr;

      if (kv_fp4_) {
        kern::gpu::launch_qkv_prep_and_cache_write<false>(
            rs.compute_stream, prep_grid, rs.d_q, rs.d_k_raw, ls.k_eq_v ? nullptr : rs.d_v_raw,
            rt.d_bq, rt.d_bk, rt.d_bv, rt.d_q_norm, rt.d_k_norm,
            M, sm.n_head_local, sm.n_head_kv_local, ls.head_dim, ls.rope_dim,
            ls.rope_base, spec_.rope_neox, ls.rope_proportional, spec_.rms_eps, spec_.norm_add_unit_offset,
            ls.k_eq_v, ls.has_v_norm, false, max_batch_,
            rs.d_positions, rs.d_seq_linear_slots, rs.d_kv_f16_k_tmp, rs.d_kv_f16_v_tmp,
            nullptr, nullptr, nullptr, 0, 0,
            ls.rope_llama3_factor, ls.rope_llama3_low_freq, ls.rope_llama3_high_freq, ls.rope_llama3_orig_ctx,
            d_rope_tbl, rope_mscale);
        const int fp4_grid = std::min(1024, (M * (sm.n_head_local + sm.n_head_kv_local) + 7) / 8);
        kern::gpu::k_quantize_kv_fp4_fwht32_and_rot_q<<<fp4_grid, 256, 0, rs.compute_stream>>>(
            rs.d_q, rs.d_kv_f16_k_tmp, rs.d_kv_f16_v_tmp,
            M, sm.n_head_local, sm.n_head_kv_local, ls.head_dim, ls.is_sliding, ring_or_cap,
            rs.d_positions, d_layer_slots,
            static_cast<uint8_t*>(k_cache_eff), static_cast<uint8_t*>(v_cache_eff),
            k_scale_eff, v_scale_eff);
        if (batch_args != nullptr) {
          kern::gpu::launch_flash_attention_fp4(
              rs.compute_stream, rs.d_q,
              static_cast<const uint8_t*>(rt.d_k_cache), static_cast<const uint8_t*>(rt.d_v_cache),
              rt.d_k_scale, rt.d_v_scale,
              ls.is_sliding ? rs.d_batch_seqs_swa : rs.d_batch_seqs_glob,
              rs.d_tok_seq_id, batch_args->n_seqs, batch_args->max_seq_toks,
              M, batch_args->max_prefix_len,
              sm.n_head_local, sm.n_head_kv_local, ls.head_dim,
              ls.attn_scale, ls.attn_softcap, ls.is_sliding, ls.sliding_window, ring_or_cap,
              rs.d_positions, d_layer_slots, d_tm, rs.d_attn_out,
              d_layer_bt_batch, bt_stride_batch, nullptr, nullptr);
        } else {
          kern::gpu::launch_flash_attention_fp4(
              rs.compute_stream, rs.d_q,
              static_cast<const uint8_t*>(k_cache_eff), static_cast<const uint8_t*>(v_cache_eff),
              k_scale_eff, v_scale_eff,
              nullptr, nullptr, 1, M, M, prefix_before,
              sm.n_head_local, sm.n_head_kv_local, ls.head_dim,
              ls.attn_scale, ls.attn_softcap, ls.is_sliding, ls.sliding_window, ring_or_cap,
              rs.d_positions, d_attn_slots, d_tm, rs.d_attn_out,
              d_layer_bt_single, d_layer_bt_single ? 1 : 0, d_prefix_len_ptr, d_vis_bid);
        }
      } else if (kv_int8_) {
        kern::gpu::launch_qkv_prep_and_cache_write<true>(
            rs.compute_stream, prep_grid, rs.d_q, rs.d_k_raw, ls.k_eq_v ? nullptr : rs.d_v_raw,
            rt.d_bq, rt.d_bk, rt.d_bv, rt.d_q_norm, rt.d_k_norm,
            M, sm.n_head_local, sm.n_head_kv_local, ls.head_dim, ls.rope_dim,
            ls.rope_base, spec_.rope_neox, ls.rope_proportional, spec_.rms_eps, spec_.norm_add_unit_offset,
            ls.k_eq_v, ls.has_v_norm, ls.is_sliding, ring_or_cap,
            rs.d_positions, d_layer_slots, k_cache_eff, v_cache_eff, k_scale_eff, v_scale_eff,
            nullptr, 0, 0,
            ls.rope_llama3_factor, ls.rope_llama3_low_freq, ls.rope_llama3_high_freq, ls.rope_llama3_orig_ctx,
            d_rope_tbl, rope_mscale);
        if (batch_args != nullptr) {
          kern::gpu::launch_flash_attention_batch<true>(
              rs.compute_stream, rs.d_q, rt.d_k_cache, rt.d_v_cache,
              M, ls.is_sliding ? rs.d_batch_seqs_swa : rs.d_batch_seqs_glob,
              rs.d_tok_seq_id, batch_args->n_seqs, batch_args->max_seq_toks, batch_args->max_prefix_len,
              sm.n_head_local, sm.n_head_kv_local, ls.head_dim,
              ls.attn_scale, ls.attn_softcap, ls.is_sliding, ls.sliding_window, ring_or_cap,
              rs.d_positions, d_layer_slots, d_tm, rs.d_attn_out, rt.d_k_scale, rt.d_v_scale,
              can_fuse_comb_sg ? &defer_comb : nullptr, d_layer_bt_batch, bt_stride_batch);
        } else {
          kern::gpu::launch_flash_attention<true>(
              rs.compute_stream, rs.d_q, k_cache_eff, v_cache_eff,
              M, prefix_before, sm.n_head_local, sm.n_head_kv_local, ls.head_dim,
              ls.attn_scale, ls.attn_softcap, ls.is_sliding, ls.sliding_window, ring_or_cap,
              rs.d_positions, d_attn_slots, d_tm, rs.d_attn_out, k_scale_eff, v_scale_eff,
              d_prefix_len_ptr, can_fuse_comb_sg ? &defer_comb : nullptr, d_layer_bt_single, d_vis_bid);
        }
      } else {
        kern::gpu::launch_qkv_prep_and_cache_write<false>(
            rs.compute_stream, prep_grid, rs.d_q, rs.d_k_raw, ls.k_eq_v ? nullptr : rs.d_v_raw,
            rt.d_bq, rt.d_bk, rt.d_bv, rt.d_q_norm, rt.d_k_norm,
            M, sm.n_head_local, sm.n_head_kv_local, ls.head_dim, ls.rope_dim,
            ls.rope_base, spec_.rope_neox, ls.rope_proportional, spec_.rms_eps, spec_.norm_add_unit_offset,
            ls.k_eq_v, ls.has_v_norm, ls.is_sliding, ring_or_cap,
            rs.d_positions, d_layer_slots, k_cache_eff, v_cache_eff, nullptr, nullptr,
            nullptr, 0, 0,
            ls.rope_llama3_factor, ls.rope_llama3_low_freq, ls.rope_llama3_high_freq, ls.rope_llama3_orig_ctx,
            d_rope_tbl, rope_mscale);
        if (batch_args != nullptr) {
          kern::gpu::launch_flash_attention_batch<false>(
              rs.compute_stream, rs.d_q, rt.d_k_cache, rt.d_v_cache,
              M, ls.is_sliding ? rs.d_batch_seqs_swa : rs.d_batch_seqs_glob,
              rs.d_tok_seq_id, batch_args->n_seqs, batch_args->max_seq_toks, batch_args->max_prefix_len,
              sm.n_head_local, sm.n_head_kv_local, ls.head_dim,
              ls.attn_scale, ls.attn_softcap, ls.is_sliding, ls.sliding_window, ring_or_cap,
              rs.d_positions, d_layer_slots, d_tm, rs.d_attn_out, nullptr, nullptr,
              can_fuse_comb_sg ? &defer_comb : nullptr, d_layer_bt_batch, bt_stride_batch);
        } else {
          kern::gpu::launch_flash_attention<false>(
              rs.compute_stream, rs.d_q, k_cache_eff, v_cache_eff,
              M, prefix_before, sm.n_head_local, sm.n_head_kv_local, ls.head_dim,
              ls.attn_scale, ls.attn_softcap, ls.is_sliding, ls.sliding_window, ring_or_cap,
              rs.d_positions, d_attn_slots, d_tm, rs.d_attn_out, nullptr, nullptr,
              d_prefix_len_ptr, can_fuse_comb_sg ? &defer_comb : nullptr, d_layer_bt_single, d_vis_bid);
        }
      }

      // Attention Gate + `o_proj` + Collective!
      if (sm.wo_replicated) {
        // Muse-Glimmer Replicated Full-Wo (`wo.rot_in = 4096 > q_local = 2048`):
        //   1. Local Sigmoid Gate on [M, 2048]
        //   2. Single AllGather(2048 -> 4096) [4 KB/tok] -> eliminates 52 second collectives/step!
        //   3. Exact R_4096 + A8 (100% bit-exact A8 parity with 1-GPU!)
        //   4. Full Wo (6656 rows) directly into `rs.d_proj_tmp` + full `d_bo` -> bit-identical on both ranks!
        if (ls.has_attn_gate) {
          const int gtot = M * sm.q_local;
          kern::gpu::k_sigmoid_gate_mul_inplace<<<(gtot + 255) / 256, 256, 0, rs.compute_stream>>>(
              rs.d_attn_out, rs.d_attn_gate, gtot);
        }
        ptoc(t_attn_c);

        ptic();
        tp2_allgather(r, rs.d_attn_out, rs.d_attn_full, M, sm.q_local, sync_id, allow_ll128);
        ptoc(t_attn_comm);

        ptic();
        if (!rt.wo.is_exact) {
          rotate_input(rs, rs.d_attn_full, rt.wo.d_sign_in, M, ls.q_dim(), rt.wo.rot_in,
                       rs.d_act_i8, rs.d_act_scale, rs.d_act_sum, rs.d_rot_f32_tmp);
        }
        linear_prerot(rs, rt.wo, M, rs.d_act_i8, rs.d_act_scale, rs.d_act_sum,
                      use_a16_for_rot(rt.wo.rot_in) ? rs.d_rot_f32_tmp : nullptr,
                      rs.d_proj_tmp, spec_.n_embd, /*add_to_y=*/false, nullptr, rs.d_attn_full, ls.q_dim(),
                      is_prefill_chunk && imma4_attn_prefill_enabled());
        add_bias(rs, rs.d_proj_tmp, spec_.n_embd, rt.d_bo, M, spec_.n_embd);
        ptoc(t_attn_c);
      } else if (sm.wo_row_sharded) {
        // Muse-Glimmer `wo.rot_in = 4096 > q_local = 2048`:
        //   1. Local Sigmoid Gate on [M, 2048]
        //   2. AllGather(2048 -> 4096) [4 KB/tok]
        //   3. Exact R_4096 + A8 (100% bit-exact A8 parity with 1-GPU!)
        //   4. Row-Sharded Wo (3328 rows/GPU)
        //   5. AllGather(3328 -> 6656) [6.65 KB/tok]
        if (ls.has_attn_gate) {
          const int gtot = M * sm.q_local;
          kern::gpu::k_sigmoid_gate_mul_inplace<<<(gtot + 255) / 256, 256, 0, rs.compute_stream>>>(
              rs.d_attn_out, rs.d_attn_gate, gtot);
        }
        ptoc(t_attn_c);

        ptic();
        tp2_allgather(r, rs.d_attn_out, rs.d_attn_full, M, sm.q_local, sync_id, allow_ll128);
        ptoc(t_attn_comm);

        ptic();
        if (!rt.wo.is_exact) {
          rotate_input(rs, rs.d_attn_full, rt.wo.d_sign_in, M, ls.q_dim(), rt.wo.rot_in,
                       rs.d_act_i8, rs.d_act_scale, rs.d_act_sum, rs.d_rot_f32_tmp);
        }
        linear_prerot(rs, rt.wo, M, rs.d_act_i8, rs.d_act_scale, rs.d_act_sum,
                      use_a16_for_rot(rt.wo.rot_in) ? rs.d_rot_f32_tmp : nullptr,
                      rs.d_wo_local, sm.wo_out_half, /*add_to_y=*/false, nullptr, rs.d_attn_full, ls.q_dim(),
                      is_prefill_chunk && imma4_attn_prefill_enabled());
        add_bias(rs, rs.d_wo_local, sm.wo_out_half, rt.d_bo, M, sm.wo_out_half);
        ptoc(t_attn_c);

        ptic();
        tp2_allgather(r, rs.d_wo_local, rs.d_proj_tmp, M, sm.wo_out_half, sync_id, allow_ll128);
        ptoc(t_attn_comm);
      } else {
        // Row-Parallel column-sharded `Wo` + single AllReduce(`n_embd`)!
        bool fused_gr = false;
        if (can_fuse_comb_sg && defer_comb.n_splits > 1) {
          fused_gr = is_fitq2_
                         ? vx::dense_fitq2::launch_fitq2_flash_combine_rot_a8(
                               defer_comb.part_o, defer_comb.part_m, defer_comb.part_l, defer_comb.n_splits,
                               sm.n_head_local, ls.head_dim, ls.has_attn_gate ? rs.d_attn_gate : nullptr, rt.wo.d_sign_in,
                               M, sm.q_local, rt.wo.rot_in, a8_block_size_,
                               rs.d_act_i8, rs.d_act_scale, rs.d_act_sum, rs.d_act_wsum, rs.compute_stream)
                         : vx::dense_fitq1::launch_m5_fitq1_flash_combine_rot_a8(
                               defer_comb.part_o, defer_comb.part_m, defer_comb.part_l, defer_comb.n_splits,
                               sm.n_head_local, ls.head_dim, ls.has_attn_gate ? rs.d_attn_gate : nullptr, rt.wo.d_sign_in,
                               M, sm.q_local, rt.wo.rot_in, rs.d_act_i8, rs.d_act_scale, rs.d_act_sum, rs.compute_stream);
        } else if (ls.has_attn_gate && !rt.wo.is_exact && !use_a16_for_rot(rt.wo.rot_in)) {
          fused_gr = is_fitq2_
                         ? vx::dense_fitq2::launch_fitq2_sigmoid_gate_rot_a8(
                               rs.d_attn_out, rs.d_attn_gate, rt.wo.d_sign_in, M, sm.q_local, rt.wo.rot_in,
                               a8_block_size_, rs.d_act_i8, rs.d_act_scale, rs.d_act_sum, rs.d_act_wsum, rs.compute_stream)
                         : vx::dense_fitq1::launch_m5_fitq1_sigmoid_gate_rot_a8(
                               rs.d_attn_out, rs.d_attn_gate, rt.wo.d_sign_in, M, sm.q_local, rt.wo.rot_in,
                               rs.d_act_i8, rs.d_act_scale, rs.d_act_sum, rs.compute_stream);
        }
        if (!fused_gr) {
          if (defer_comb.n_splits > 1) {
            const int tot_q = M * sm.n_head_local;
            const unsigned cg = static_cast<unsigned>((tot_q + 7) / 8);
            if (ls.head_dim == 128) {
              kern::gpu::k_flash_spec_combine_d128<<<cg, 256, 0, rs.compute_stream>>>(
                  defer_comb.part_o, defer_comb.part_m, defer_comb.part_l,
                  tot_q, defer_comb.n_splits, rs.d_attn_out);
            } else if (ls.head_dim == 256) {
              kern::gpu::k_flash_spec_combine_wide<256><<<cg, 256, 0, rs.compute_stream>>>(
                  defer_comb.part_o, defer_comb.part_m, defer_comb.part_l,
                  tot_q, defer_comb.n_splits, rs.d_attn_out);
            } else {
              kern::gpu::k_flash_spec_combine_wide<512><<<cg, 256, 0, rs.compute_stream>>>(
                  defer_comb.part_o, defer_comb.part_m, defer_comb.part_l,
                  tot_q, defer_comb.n_splits, rs.d_attn_out);
            }
          }
          if (ls.has_attn_gate) {
            const int gtot = M * sm.q_local;
            kern::gpu::k_sigmoid_gate_mul_inplace<<<(gtot + 255) / 256, 256, 0, rs.compute_stream>>>(
                rs.d_attn_out, rs.d_attn_gate, gtot);
          }
          if (!rt.wo.is_exact) {
            rotate_input(rs, rs.d_attn_out, rt.wo.d_sign_in, M, sm.q_local, rt.wo.rot_in,
                         rs.d_act_i8, rs.d_act_scale, rs.d_act_sum, rs.d_rot_f32_tmp);
          }
        }
        linear_prerot(rs, rt.wo, M, rs.d_act_i8, rs.d_act_scale, rs.d_act_sum,
                      use_a16_for_rot(rt.wo.rot_in) ? rs.d_rot_f32_tmp : nullptr,
                      rs.d_wo_local, spec_.n_embd, /*add_to_y=*/false, nullptr, rs.d_attn_out, sm.q_local,
                      is_prefill_chunk && imma4_attn_prefill_enabled());
        if (r == 0 && rt.d_bo) add_bias(rs, rs.d_wo_local, spec_.n_embd, rt.d_bo, M, spec_.n_embd);
        ptoc(t_attn_c);

        ptic();
        tp2_allreduce(r, rs.d_wo_local, rs.d_proj_tmp, M, spec_.n_embd, sync_id, allow_ll128);
        ptoc(t_attn_comm);
      }

      // Post-Attn Norm + Residual + Fused FFN Pre-RMSNorm + Rot + A8!
      ptic();
      const bool can_fuse_post_ffn =
          !cfg_.exact_fp32_fitq && rt.gu_share_rot &&
          spec_.norm_kind == model::NormKind::RMSNorm && !rt.d_ffn_norm_bias &&
          (is_fitq2_
               ? (rt.ffn_gate_rot_in == 128 || rt.ffn_gate_rot_in == 256 || rt.ffn_gate_rot_in == 512)
               : (rt.ffn_gate_rot_in == 512 || rt.ffn_gate_rot_in == 256)) &&
          (rt.gu_fused_ok || (!rt.ffn_up.is_exact && (!ls.has_ffn_gate || !rt.ffn_gate.is_exact)));
      bool ffn_in_ready = false;
      if (can_fuse_post_ffn) {
        ffn_in_ready =
            is_fitq2_
                ? vx::dense_fitq2::launch_fitq2_postnorm_res_rmsnorm_rot_a8(
                      rs.d_x, rs.d_proj_tmp, nullptr,
                      ls.has_post_attn_norm ? rt.d_post_attn_norm : nullptr,
                      nullptr, post_eps,
                      rt.d_ffn_norm, spec_.rms_eps, spec_.norm_add_unit_offset,
                      rt.d_ffn_gate_sign_in, M, spec_.n_embd, rt.ffn_gate_rot_in, a8_block_size_,
                      rs.d_ffn_in_i8, rs.d_ffn_in_scale, rs.d_ffn_in_sum, rs.d_ffn_in_wsum, rs.compute_stream)
                : vx::dense_fitq1::launch_m5_fitq1_postnorm_res_rmsnorm_rot_a8(
                      rs.d_x, rs.d_proj_tmp, nullptr,
                      ls.has_post_attn_norm ? rt.d_post_attn_norm : nullptr,
                      nullptr, post_eps,
                      rt.d_ffn_norm, spec_.rms_eps, spec_.norm_add_unit_offset,
                      rt.d_ffn_gate_sign_in, M, spec_.n_embd, rt.ffn_gate_rot_in,
                      rs.d_ffn_in_i8, rs.d_ffn_in_scale, rs.d_ffn_in_sum, rs.compute_stream);
      }
      if (!ffn_in_ready) {
        kern::gpu::k_sublayer_postnorm_residual<<<M, 256, 0, rs.compute_stream>>>(
            rs.d_x, spec_.n_embd, rs.d_proj_tmp, spec_.n_embd, nullptr, 0,
            ls.has_post_attn_norm ? rt.d_post_attn_norm : nullptr,
            nullptr, spec_.n_embd, post_eps, spec_.norm_add_unit_offset);
      }
      ptoc(t_post);

      // ========== 2. FFN SUB-LAYER ==========
      ptic();
      const int fn = rt.n_ff_local;
      const bool ffn_in_a16 = use_a16_for_rot(rt.ffn_gate_rot_in);
      bool gate_rot_ready = ffn_in_ready;
      if (!ffn_in_ready) {
        const bool fused_ffn_nr =
            !ffn_in_a16 && rt.gu_share_rot && spec_.norm_kind == model::NormKind::RMSNorm && !rt.d_ffn_norm_bias &&
            (rt.gu_fused_ok || (!rt.ffn_up.is_exact && (!ls.has_ffn_gate || !rt.ffn_gate.is_exact))) &&
            (is_fitq2_
                 ? vx::dense_fitq2::launch_fitq2_rmsnorm_rot_a8(
                       rs.d_x, rt.d_ffn_norm, spec_.rms_eps, spec_.norm_add_unit_offset,
                       rt.d_ffn_gate_sign_in, M, spec_.n_embd, rt.ffn_gate_rot_in, a8_block_size_,
                       rs.d_ffn_in_i8, rs.d_ffn_in_scale, rs.d_ffn_in_sum, rs.d_ffn_in_wsum, nullptr, rs.compute_stream)
                 : vx::dense_fitq1::launch_m5_fitq1_rmsnorm_rot_a8(
                       rs.d_x, rt.d_ffn_norm, spec_.rms_eps, spec_.norm_add_unit_offset,
                       rt.d_ffn_gate_sign_in, M, spec_.n_embd, rt.ffn_gate_rot_in,
                       rs.d_ffn_in_i8, rs.d_ffn_in_scale, rs.d_ffn_in_sum, nullptr, rs.compute_stream));
        if (fused_ffn_nr) {
          gate_rot_ready = true;
        } else {
          apply_norm(rs, rs.d_x, rt.d_ffn_norm, rt.d_ffn_norm_bias, M, rs.d_x_norm);
          if (rt.gu_fused_ok) {
            rotate_input(rs, rs.d_x_norm, rt.d_ffn_gate_sign_in, M, spec_.n_embd, rt.ffn_gate_rot_in,
                         rs.d_ffn_in_i8, rs.d_ffn_in_scale, rs.d_ffn_in_sum,
                         ffn_in_a16 ? rs.d_ffn_in_rot_f32 : rs.d_rot_f32_tmp, rs.d_ffn_in_wsum);
            gate_rot_ready = true;
          }
        }
      }

      if (rt.gu_fused_ok) {
        if (rt.ffn_gu_fused.is_fitq2) {
          vx::dense_fitq2::Fitq2OutSeg4 segs2{};
          segs2.y[0] = rs.d_gate_buf; segs2.end_row[0] = fn;     segs2.ldy[0] = fn;
          segs2.y[1] = rs.d_up_buf;   segs2.end_row[1] = 2 * fn; segs2.ldy[1] = fn;
          segs2.nseg = 2;
          vx::dense_fitq2::launch_fitq2_packed_linear_segs(
              rt.ffn_gu_fused.code, rt.ffn_gu_fused.d_streams, rt.ffn_gu_fused.d_s_row_f32, rt.ffn_gu_fused.d_out_signs,
              rt.ffn_gu_fused.unit, rt.ffn_gu_fused.rot_out, rt.ffn_gu_fused.a8_block_size,
              rs.d_ffn_in_i8, rs.d_ffn_in_scale, rs.d_ffn_in_sum, rs.d_ffn_in_wsum,
              ffn_in_a16 ? rs.d_ffn_in_rot_f32 : nullptr,
              M, 2 * fn, spec_.n_embd, segs2, /*add_to_y=*/false, ffn_in_a16, false, rs.compute_stream);
        } else {
          vx::dense_fitq1::Fitq1OutSeg4 segs{};
          segs.y[0] = rs.d_gate_buf; segs.end_row[0] = fn;     segs.ldy[0] = fn;
          segs.y[1] = rs.d_up_buf;   segs.end_row[1] = 2 * fn; segs.ldy[1] = fn;
          segs.nseg = 2;
          vx::dense_fitq1::launch_m5_fitq1_packed_linear_segs(
              rt.ffn_gu_fused.code, rt.ffn_gu_fused.d_streams, rt.ffn_gu_fused.d_s_row, rt.ffn_gu_fused.d_out_signs,
              rt.ffn_gu_fused.unit, rt.ffn_gu_fused.c256, rt.ffn_gu_fused.rot_out,
              rs.d_ffn_in_i8, rs.d_ffn_in_scale, rs.d_ffn_in_sum,
              ffn_in_a16 ? rs.d_ffn_in_rot_f32 : nullptr,
              M, 2 * fn, spec_.n_embd, segs, /*add_to_y=*/false, ffn_in_a16, false, rs.compute_stream,
              is_prefill_chunk);
        }
        add_bias(rs, rs.d_gate_buf, fn, rt.d_b_ffn_gate, M, fn);
        add_bias(rs, rs.d_up_buf, fn, rt.d_b_ffn_up, M, fn);
      } else {
        if (ls.has_ffn_gate) {
          if (!rt.ffn_gate.is_exact && !gate_rot_ready) {
            rotate_input(rs, rs.d_x_norm, rt.d_ffn_gate_sign_in, M, spec_.n_embd, rt.ffn_gate_rot_in,
                         rs.d_ffn_in_i8, rs.d_ffn_in_scale, rs.d_ffn_in_sum,
                         ffn_in_a16 ? rs.d_ffn_in_rot_f32 : rs.d_rot_f32_tmp, rs.d_ffn_in_wsum);
            gate_rot_ready = true;
          }
          linear_prerot(rs, rt.ffn_gate, M, rs.d_ffn_in_i8, rs.d_ffn_in_scale, rs.d_ffn_in_sum,
                        ffn_in_a16 ? rs.d_ffn_in_rot_f32 : nullptr,
                        rs.d_gate_buf, fn, false, nullptr, rs.d_x_norm, spec_.n_embd, is_prefill_chunk,
                        rs.d_ffn_in_wsum);
          add_bias(rs, rs.d_gate_buf, fn, rt.d_b_ffn_gate, M, fn);
        }
        const bool up_a16 = use_a16_for_rot(rt.ffn_up_rot_in);
        const int8_t* ui8 = rs.d_ffn_in_i8;
        const float* usc = rs.d_ffn_in_scale;
        const int32_t* usm = rs.d_ffn_in_sum;
        const float* uws = rs.d_ffn_in_wsum;
        const float* uf32 = ffn_in_a16 ? rs.d_ffn_in_rot_f32 : nullptr;
        if (!rt.ffn_up.is_exact && !(gate_rot_ready && rt.gu_share_rot)) {
          rotate_input(rs, rs.d_x_norm, rt.d_ffn_up_sign_in, M, spec_.n_embd, rt.ffn_up_rot_in,
                       rs.d_act_i8, rs.d_act_scale, rs.d_act_sum, rs.d_rot_f32_tmp, rs.d_act_wsum);
          ui8 = rs.d_act_i8;
          usc = rs.d_act_scale;
          usm = rs.d_act_sum;
          uws = rs.d_act_wsum;
          uf32 = up_a16 ? rs.d_rot_f32_tmp : nullptr;
        }
        linear_prerot(rs, rt.ffn_up, M, ui8, usc, usm, uf32,
                      rs.d_up_buf, fn, false, nullptr, rs.d_x_norm, spec_.n_embd, is_prefill_chunk, uws);
        add_bias(rs, rs.d_up_buf, fn, rt.d_b_ffn_up, M, fn);
      }

      const bool dn_a16 = use_a16_for_rot(rt.ffn_down.rot_in);
      if (ls.has_ffn_gate && !rt.ffn_down.is_exact && !dn_a16 &&
          (is_fitq2_
               ? ((rt.ffn_down.rot_in == 128 && (fn & 127) == 0) ||
                  (rt.ffn_down.rot_in == 256 && (fn & 255) == 0) ||
                  (rt.ffn_down.rot_in == 512 && (fn & 511) == 0))
               : ((rt.ffn_down.rot_in == 512 && (fn & 511) == 0) ||
                  (rt.ffn_down.rot_in == 256 && (fn & 255) == 0)))) {
        if (is_fitq2_) {
          vx::dense_fitq2::launch_fitq2_glu_rot_a8(
              rs.d_gate_buf, rs.d_up_buf, rt.ffn_down.d_sign_in, M, fn, rt.ffn_down.rot_in,
              a8_block_size_, spec_.act == model::ActKind::GeGLU,
              rs.d_act_i8, rs.d_act_scale, rs.d_act_sum, rs.d_act_wsum, rs.d_up_buf, rs.compute_stream);
        } else {
          vx::dense_fitq1::launch_m5_fitq1_glu_rot_a8(
              rs.d_gate_buf, rs.d_up_buf, rt.ffn_down.d_sign_in, M, fn, rt.ffn_down.rot_in,
              spec_.act == model::ActKind::GeGLU,
              rs.d_act_i8, rs.d_act_scale, rs.d_act_sum, rs.d_up_buf, rs.compute_stream);
        }
      } else {
        const int tot = M * fn;
        if (ls.has_ffn_gate) {
          kern::gpu::k_glu_activate<<<(tot + 255) / 256, 256, 0, rs.compute_stream>>>(
              rs.d_gate_buf, rs.d_up_buf, tot, spec_.act == model::ActKind::GeGLU, rs.d_gate_buf);
        } else {
          const int act_mode = (spec_.act == model::ActKind::GELU || spec_.act == model::ActKind::GeGLU)
                                   ? 0
                                   : ((spec_.act == model::ActKind::ReLU) ? 2 : 1);
          kern::gpu::k_mlp_activate_nongated<<<(tot + 255) / 256, 256, 0, rs.compute_stream>>>(
              rs.d_up_buf, tot, act_mode, rs.d_gate_buf);
        }
        if (!rt.ffn_down.is_exact) {
          rotate_input(rs, rs.d_gate_buf, rt.ffn_down.d_sign_in, M, fn, rt.ffn_down.rot_in,
                       rs.d_act_i8, rs.d_act_scale, rs.d_act_sum, rs.d_up_buf, rs.d_act_wsum);
        }
      }

      linear_prerot(rs, rt.ffn_down, M, rs.d_act_i8, rs.d_act_scale, rs.d_act_sum,
                    dn_a16 ? rs.d_up_buf : nullptr,
                    rs.d_ffn_partial, spec_.n_embd, /*add_to_y=*/false, nullptr, rs.d_gate_buf, fn,
                    is_prefill_chunk, rs.d_act_wsum);
      if (r == 0 && rt.d_b_ffn_down) add_bias(rs, rs.d_ffn_partial, spec_.n_embd, rt.d_b_ffn_down, M, spec_.n_embd);
      ptoc(t_ffn_c);

      ptic();
      tp2_allreduce(r, rs.d_ffn_partial, rs.d_ffn_accum, M, spec_.n_embd, sync_id, allow_ll128);
      ptoc(t_ffn_comm);

      // Post-FFN Norm + Residual (+ Fused Next Layer Pre-Attn RMSNorm + Rot + A8!)
      ptic();
      bool fused_post_next = false;
      if (l + 1 < spec_.n_layer && !cfg_.exact_fp32_fitq && spec_.norm_kind == model::NormKind::RMSNorm) {
        const auto& ls_next = spec_.layers[static_cast<size_t>(l + 1)];
        const auto& rt_next = rs.layers[static_cast<size_t>(l + 1)];
        const DevTp2Mat* next_in = rt_next.shared_attn_in_mat(ls_next.k_eq_v, ls_next.has_attn_gate);
        if (next_in && !rt_next.d_attn_norm_bias &&
            (is_fitq2_
                 ? (next_in->rot_in == 128 || next_in->rot_in == 256 || next_in->rot_in == 512)
                 : (next_in->rot_in == 512 || next_in->rot_in == 256))) {
          fused_post_next =
              is_fitq2_
                  ? vx::dense_fitq2::launch_fitq2_postnorm_res_rmsnorm_rot_a8(
                        rs.d_x, rs.d_ffn_accum, nullptr,
                        ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr,
                        rt.d_layer_scalar, post_eps,
                        rt_next.d_attn_norm, spec_.rms_eps, spec_.norm_add_unit_offset,
                        next_in->d_sign_in, M, spec_.n_embd, next_in->rot_in, a8_block_size_,
                        rs.d_act_i8, rs.d_act_scale, rs.d_act_sum, rs.d_act_wsum, rs.compute_stream)
                  : vx::dense_fitq1::launch_m5_fitq1_postnorm_res_rmsnorm_rot_a8(
                        rs.d_x, rs.d_ffn_accum, nullptr,
                        ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr,
                        rt.d_layer_scalar, post_eps,
                        rt_next.d_attn_norm, spec_.rms_eps, spec_.norm_add_unit_offset,
                        next_in->d_sign_in, M, spec_.n_embd, next_in->rot_in,
                        rs.d_act_i8, rs.d_act_scale, rs.d_act_sum, rs.compute_stream);
        }
      }
      if (fused_post_next) {
        next_attn_in_ready = true;
      } else {
        kern::gpu::k_sublayer_postnorm_residual<<<M, 256, 0, rs.compute_stream>>>(
            rs.d_x, spec_.n_embd, rs.d_ffn_accum, spec_.n_embd, nullptr, 0,
            ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr,
            rt.d_layer_scalar, spec_.n_embd, post_eps, spec_.norm_add_unit_offset);
      }

      const int cur_min_tap_pos =
          (batch_args != nullptr) ? 0 : slot_prefill_tap_min_pos(active_prefill_slot_);
      if (rs.d_tap_bf16 != nullptr && !tap_layer_ids_.empty() &&
          (!is_prefill_chunk || cur_min_tap_pos <= 0 || (prefix_before + M > cur_min_tap_pos))) {
        const int num_taps = static_cast<int>(tap_layer_ids_.size());
        for (int ts = 0; ts < num_taps; ++ts) {
          if (tap_layer_ids_[static_cast<size_t>(ts)] == l) {
            const int tot_el = M * spec_.n_embd;
            k_tp2_pack_layer_tap_bf16<<<(tot_el + 255) / 256, 256, 0, rs.compute_stream>>>(
                rs.d_x, spec_.n_embd, M, ts, num_taps, rs.d_tap_bf16);
          }
        }
      }
      ptoc(t_post);
    }

    if (!skip_lm_head) {
      ptic();
      const int logit_rows = last_token_logits_only ? 1 : M;
      const float* d_final_in = last_token_logits_only
                                    ? (rs.d_x + static_cast<size_t>(M - 1) * spec_.n_embd)
                                    : rs.d_x;
      run_lm_head_rank(rs, d_final_in, logit_rows, need_host_logits, want_top20, keep_device_logits);
      ptoc(t_head);
    }

    if (prof_step && r == 0) {
      const double tot = t_attn_c + t_attn_comm + t_ffn_c + t_ffn_comm + t_post + t_head;
      std::printf("[%s] M=%d | link=%s | attn_c=%.2f ms | attn_comm=%.2f ms | ffn_c=%.2f ms | ffn_comm=%.2f ms | post=%.2f ms | head=%.2f ms | sum=%.2f ms (%.1f%% comm)\n",
                  is_prefill_chunk ? "TP2-PREFILL-PROF" : "TP2-DECODE-PROF",
                  M, link_label_.c_str(), t_attn_c, t_attn_comm, t_ffn_c, t_ffn_comm, t_post, t_head, tot,
                  tot > 0.0 ? (100.0 * (t_attn_comm + t_ffn_comm) / tot) : 0.0);
    }
  }

  // ---- Top-Level Lockstep Forward Driver (with Synchronized Multi-GPU CUDA Graphs!) ----
  void forward_tp2(const int32_t* token_ids, int M, int prefix_before,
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
                   bool keep_device_logits,
                   const Tp2BatchRunArgs* batch_args,
                   int single_paged_slot) {
    if (!skip_lm_head) last_logits_scaled_ = need_host_logits;
    wait_embd_pins();

    // 1. Decode token embeddings ONCE on CPU into shared pinned staging buffer (reused for BOTH GPUs!).
    auto fill_embeds = [&](float* dst_buf) {
      const int hw_t = static_cast<int>(std::thread::hardware_concurrency());
      const int nt = (M >= 128 && hw_t > 1) ? std::min({8, hw_t, M / 32}) : 1;
      if (nt <= 1) {
        for (int m = 0; m < M; ++m) {
          dequant_token_embedding(token_ids[m], dst_buf + static_cast<size_t>(m) * spec_.n_embd, spec_.embd_scale);
        }
      } else {
        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(nt - 1));
        for (int t = 1; t < nt; ++t) {
          const int m0 = (M * t) / nt;
          const int m1 = (M * (t + 1)) / nt;
          workers.emplace_back([&, m0, m1]() {
            for (int m = m0; m < m1; ++m) {
              dequant_token_embedding(token_ids[m], dst_buf + static_cast<size_t>(m) * spec_.n_embd, spec_.embd_scale);
            }
          });
        }
        const int m1_0 = M / nt;
        for (int m = 0; m < m1_0; ++m) {
          dequant_token_embedding(token_ids[m], dst_buf + static_cast<size_t>(m) * spec_.n_embd, spec_.embd_scale);
        }
        for (auto& w : workers) w.join();
      }
    };
    float* h_emb_src = h_embd_stage_pin_;
    if (M > h_embd_stage_cap_ || !h_emb_src) {
      h_embd_dyn_.resize(static_cast<size_t>(M) * spec_.n_embd);
      h_emb_src = h_embd_dyn_.data();
    }
    fill_embeds(h_emb_src);

    // Build Gemma 4 bidirectional intra-image SWA block IDs when multimodal spans are present.
    bool has_vision_blocks = false;
    if (M >= 1 && spec_.family == model::Family::Gemma4 && !chunk_mm_spans.empty() &&
        M <= static_cast<int>(ranks_[0].h_vision_block_id.size())) {
      auto& h_bid = ranks_[0].h_vision_block_id;
      std::fill_n(h_bid.data(), M, -1);
      int next_bid = 0;
      for (const auto& sp : chunk_mm_spans) {
        if (sp.num_tokens > 0 && sp.embeds_f32 != nullptr &&
            sp.token_offset >= 0 && sp.token_offset + sp.num_tokens <= M) {
          std::fill_n(h_bid.data() + sp.token_offset, sp.num_tokens, next_bid++);
        }
      }
      has_vision_blocks = (next_bid > 0);
    }

    // 2. Upload text embeddings -> apply optional text-only embed RMSNorm -> overlay multimodal spans
    //    (exact match with `Fitq1EngineBackend`: image vectors are NOT re-normalized by text embed norm!).
    const size_t emb_bytes = static_cast<size_t>(M) * spec_.n_embd * sizeof(float);
    exec_->run_both([&](int r) {
      auto& rs = ranks_[r];
      AXD_TP2_CK(cudaMemcpyAsync(rs.d_x, h_emb_src, emb_bytes, cudaMemcpyHostToDevice, rs.compute_stream));
      if (spec_.has_embed_norm) {
        kern::gpu::k_rmsnorm_rows<<<M, 256, 0, rs.compute_stream>>>(
            rs.d_x, spec_.n_embd, nullptr, spec_.n_embd, spec_.rms_eps, false, rs.d_x, spec_.n_embd);
      }
      for (const auto& sp : chunk_mm_spans) {
        if (sp.num_tokens > 0 && sp.embeds_f32 && sp.token_offset >= 0 && sp.token_offset + sp.num_tokens <= M) {
          AXD_TP2_CK(cudaMemcpyAsync(rs.d_x + static_cast<size_t>(sp.token_offset) * spec_.n_embd,
                                     sp.embeds_f32,
                                     static_cast<size_t>(sp.num_tokens) * spec_.n_embd * sizeof(float),
                                     cudaMemcpyHostToDevice, rs.compute_stream));
        }
      }
      if (has_vision_blocks && rs.d_vision_block_id != nullptr) {
        AXD_TP2_CK(cudaMemcpyAsync(rs.d_vision_block_id, ranks_[0].h_vision_block_id.data(),
                                   static_cast<size_t>(M) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, rs.compute_stream));
      }
      std::memcpy(rs.h_positions_pin, h_positions, static_cast<size_t>(M) * sizeof(int32_t));
      AXD_TP2_CK(cudaMemcpyAsync(rs.d_positions, rs.h_positions_pin,
                                 static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, rs.compute_stream));
      if (h_slots_swa) {
        std::memcpy(rs.h_slots_swa_pin, h_slots_swa, static_cast<size_t>(M) * sizeof(int32_t));
        AXD_TP2_CK(cudaMemcpyAsync(rs.d_slots_swa, rs.h_slots_swa_pin,
                                   static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, rs.compute_stream));
      }
      if (h_slots_glob) {
        std::memcpy(rs.h_slots_glob_pin, h_slots_glob, static_cast<size_t>(M) * sizeof(int32_t));
        AXD_TP2_CK(cudaMemcpyAsync(rs.d_slots_glob, rs.h_slots_glob_pin,
                                   static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, rs.compute_stream));
      }
      if (h_tree_mask) {
        std::memcpy(rs.h_tree_mask_pin, h_tree_mask, static_cast<size_t>(M) * sizeof(uint32_t));
        AXD_TP2_CK(cudaMemcpyAsync(rs.d_tree_mask, rs.h_tree_mask_pin,
                                   static_cast<size_t>(M) * sizeof(uint32_t), cudaMemcpyHostToDevice, rs.compute_stream));
      }
      if (batch_args == nullptr && rs.h_step_meta_pin && rs.d_step_meta) {
        rs.h_step_meta_pin->prefix_len = prefix_before;
        AXD_TP2_CK(cudaMemcpyAsync(rs.d_step_meta, rs.h_step_meta_pin, sizeof(Tp2StepMeta),
                                   cudaMemcpyHostToDevice, rs.compute_stream));
      }
      if (rs.ev_embd_copied) {
        AXD_TP2_CK(cudaEventRecord(rs.ev_embd_copied, rs.compute_stream));
        rs.embd_pin_pending = true;
      }
    });

    const bool prof_dec = dec_prof_enabled_ && !is_prefill_chunk && (stats_.decode_steps == 2);
    const bool prof_pf = pf_prof_enabled_ && is_prefill_chunk && (pf_prof_printed_ < 2);
    const bool prof_step = prof_dec || prof_pf;
    if (prof_pf) ++pf_prof_printed_;

    // All collective tiers (P2P Tier 1/2/3 & Host-DMA Tier 1/2/3) are 100% Graph-Capturable with zero host barriers!
    const bool allow_ll128 = true;

    // 3. Synchronized Multi-GPU CUDA Graph Capture & Replay (for decode / spec / batched decode!).
    const bool single_graph_ok = (!use_paged_kv_ && batch_args == nullptr && M <= kMaxSpecWindow && active_prefill_slot_ == 0);
    const bool batch_graph_ok = (batch_args != nullptr && M <= kMaxBatchTokens && batch_args->max_seq_toks <= 32);
    if (!is_prefill_chunk && !last_token_logits_only && !prof_step && !cuda_graph_disabled_ &&
        !kv_fp4_ && allow_ll128 && chunk_mm_spans.empty() && (single_graph_ok || batch_graph_ok)) {
      uint64_t lr_mask = 0;
      uint64_t sp_hash = 0;
      for (int l = 0; l < spec_.n_layer; ++l) {
        const auto& ls = spec_.layers[static_cast<size_t>(l)];
        const auto& sm = shard_meta_[static_cast<size_t>(l)];
        if (ranks_[0].layers[static_cast<size_t>(l)].d_rope_inv_freq_long != nullptr &&
            (prefix_before + M) > ls.rope_llama3_orig_ctx) {
          lr_mask ^= (0x9E3779B97F4A7C15ULL + static_cast<uint64_t>(l) * 0xBF58476D1CE4E5B9ULL);
        }
        if (batch_args != nullptr) {
          const int ns = kern::gpu::compute_flash_batch_splits(
              M, batch_args->n_seqs, batch_args->max_seq_toks, batch_args->max_prefix_len,
              sm.n_head_local, sm.n_head_kv_local, ls.head_dim, ls.is_sliding, ls.sliding_window,
              h_tree_mask != nullptr);
          sp_hash ^= (static_cast<uint64_t>(ns) + 1ULL) *
                     (0x9E3779B97F4A7C15ULL + static_cast<uint64_t>(l) * 0x94D049BB133111EBULL);
        }
      }
      const Tp2GraphKey gkey{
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
          static_cast<uint8_t>(ranks_[0].d_tap_bf16 != nullptr && !tap_layer_ids_.empty()),
          static_cast<uint8_t>(keep_device_logits),
          lr_mask,
          sp_hash};

      Tp2GraphEntry* ent = nullptr;
      for (auto& g : cuda_graphs_) {
        if (g.key == gkey) { ent = &g; break; }
      }
      if (!ent && cuda_graphs_.size() < 32u) {
        cuda_graphs_.push_back(Tp2GraphEntry{gkey, 0, {nullptr, nullptr}});
        ent = &cuda_graphs_.back();
      }
      if (ent) {
        if (ent->exec[0] != nullptr && ent->exec[1] != nullptr) {
          cudaError_t lerr[2] = {cudaSuccess, cudaSuccess};
          exec_->run_both([&](int r) {
            lerr[r] = cudaGraphLaunch(ent->exec[r], ranks_[r].compute_stream);
            if (lerr[r] != cudaSuccess) (void)cudaGetLastError();
          });
          if (lerr[0] == cudaSuccess && lerr[1] == cudaSuccess) {
            return;
          }
          for (int r = 0; r < 2; ++r) {
            if (lerr[r] != cudaSuccess && lerr[r] != cudaErrorMemoryAllocation) AXD_TP2_CK(lerr[r]);
          }
          // WDDM OOM on one or both ranks: finish any unlaunched rank eagerly, sync, then drop graphs cleanly.
          if (lerr[0] == cudaErrorMemoryAllocation || lerr[1] == cudaErrorMemoryAllocation) {
            exec_->run_both([&](int r) {
              if (lerr[r] == cudaErrorMemoryAllocation) {
                run_tp2_body_rank(r, M, prefix_before, h_slots_swa != nullptr, h_slots_glob != nullptr,
                                  h_tree_mask != nullptr, is_prefill_chunk, last_token_logits_only,
                                  need_host_logits, want_top20, skip_lm_head, keep_device_logits,
                                  allow_ll128, nullptr, batch_args, single_paged_slot, has_vision_blocks, prof_step);
              }
            });
            sync_both_streams();
            invalidate_cuda_graphs();
            cuda_graph_disabled_ = true;
            return;
          }
        }
        if (ent->seen == 0) {
          ent->seen = 1;
        } else {
          // Warmup done -> capture BOTH ranks simultaneously in thread-local mode (RAII ScopedStreamCapture)!
          sync_both_streams();
#if defined(CX_ARCH_PACK_HOPPER)
          exec_->run_both([&](int r) {
            vx::arch::hopper::prealloc_hopper_fa3_splitkv_scratch(ranks_[r].dev, ranks_[r].compute_stream);
          });
#endif
          cudaGraph_t graphs[2] = {nullptr, nullptr};
          cudaGraphExec_t execs[2] = {nullptr, nullptr};
          bool cap_ok[2] = {false, false};
          exec_->run_both([&](int r) {
            auto& rs = ranks_[r];
            vx::gpu::ScopedStreamCapture cap(rs.compute_stream);
            if (cap.active) {
              bool body_ok = false;
              try {
                run_tp2_body_rank(r, M, prefix_before, h_slots_swa != nullptr, h_slots_glob != nullptr,
                                  h_tree_mask != nullptr, false, last_token_logits_only, need_host_logits,
                                  want_top20, skip_lm_head, keep_device_logits, /*allow_ll128=*/true,
                                  batch_args ? nullptr : &rs.d_step_meta->prefix_len,
                                  batch_args, single_paged_slot, /*has_vision_blocks=*/false, false);
                body_ok = true;
              } catch (...) {
                body_ok = false;
              }
              const cudaError_t end_rc = cap.end(&graphs[r]);
              if (body_ok && end_rc == cudaSuccess && graphs[r] != nullptr) {
                if (cudaGraphInstantiate(&execs[r], graphs[r], nullptr, nullptr, 0) == cudaSuccess) {
                  cap_ok[r] = true;
                }
              }
            }
            if (graphs[r] != nullptr) (void)cudaGraphDestroy(graphs[r]);
            if (!cap_ok[r]) (void)cudaGetLastError();
          });

          if (cap_ok[0] && cap_ok[1]) {
            cudaError_t lerr[2] = {cudaSuccess, cudaSuccess};
            exec_->run_both([&](int r) {
              lerr[r] = cudaGraphLaunch(execs[r], ranks_[r].compute_stream);
              if (lerr[r] != cudaSuccess) (void)cudaGetLastError();
            });
            if (lerr[0] == cudaSuccess && lerr[1] == cudaSuccess) {
              ent->exec[0] = execs[0];
              ent->exec[1] = execs[1];
              return;
            }
            cudaError_t fatal_err = cudaSuccess;
            for (int r = 0; r < 2; ++r) {
              if (lerr[r] != cudaSuccess && lerr[r] != cudaErrorMemoryAllocation && fatal_err == cudaSuccess) {
                fatal_err = lerr[r];
              }
            }
            if (fatal_err != cudaSuccess) {
              for (int r = 0; r < 2; ++r) {
                if (execs[r]) {
                  (void)cudaSetDevice(ranks_[r].dev);
                  (void)cudaGraphExecDestroy(execs[r]);
                }
              }
              AXD_TP2_CK(fatal_err);
            }
            exec_->run_both([&](int r) {
              if (lerr[r] == cudaErrorMemoryAllocation) {
                run_tp2_body_rank(r, M, prefix_before, h_slots_swa != nullptr, h_slots_glob != nullptr,
                                  h_tree_mask != nullptr, is_prefill_chunk, last_token_logits_only,
                                  need_host_logits, want_top20, skip_lm_head, keep_device_logits,
                                  allow_ll128, nullptr, batch_args, single_paged_slot, has_vision_blocks, prof_step);
              }
            });
            sync_both_streams();
            for (int r = 0; r < 2; ++r) {
              if (execs[r]) {
                (void)cudaSetDevice(ranks_[r].dev);
                (void)cudaGraphExecDestroy(execs[r]);
              }
            }
            invalidate_cuda_graphs();
            cuda_graph_disabled_ = true;
            return;
          }
          for (int r = 0; r < 2; ++r) {
            if (execs[r]) {
              (void)cudaSetDevice(ranks_[r].dev);
              (void)cudaGraphExecDestroy(execs[r]);
            }
          }
          invalidate_cuda_graphs();
          cuda_graph_disabled_ = true;
        }
      }
    }

    // 4. Eager Multi-GPU Execution on BOTH ranks in lockstep.
    exec_->run_both([&](int r) {
      run_tp2_body_rank(r, M, prefix_before, h_slots_swa != nullptr, h_slots_glob != nullptr,
                        h_tree_mask != nullptr, is_prefill_chunk, last_token_logits_only,
                        need_host_logits, want_top20, skip_lm_head, keep_device_logits,
                        allow_ll128, nullptr, batch_args, single_paged_slot, has_vision_blocks, prof_step);
    });
  }

  void cleanup() noexcept {
    invalidate_cuda_graphs();
    if (exec_) {
      try {
        exec_->run_both([&](int r) {
          auto& rs = ranks_[r];
          if (rs.compute_stream) (void)cudaStreamSynchronize(rs.compute_stream);
          rs.gpu_sampler.free_all();
          free_dev_tp2_mat(rs.head_shard);
          free_dev_tp2_mat(rs.head_full);
          if (rs.d_output_norm) (void)cudaFree(rs.d_output_norm);
          if (rs.d_output_norm_bias) (void)cudaFree(rs.d_output_norm_bias);
          for (auto& rt : rs.layers) {
            if (rt.d_attn_norm) (void)cudaFree(rt.d_attn_norm);
            if (rt.d_attn_norm_bias) (void)cudaFree(rt.d_attn_norm_bias);
            if (rt.d_q_norm) (void)cudaFree(rt.d_q_norm);
            if (rt.d_k_norm) (void)cudaFree(rt.d_k_norm);
            if (rt.d_post_attn_norm) (void)cudaFree(rt.d_post_attn_norm);
            if (rt.d_ffn_norm) (void)cudaFree(rt.d_ffn_norm);
            if (rt.d_ffn_norm_bias) (void)cudaFree(rt.d_ffn_norm_bias);
            if (rt.d_post_ffn_norm) (void)cudaFree(rt.d_post_ffn_norm);
            if (rt.d_layer_scalar) (void)cudaFree(rt.d_layer_scalar);
            if (rt.d_bq) (void)cudaFree(rt.d_bq);
            if (rt.d_bk) (void)cudaFree(rt.d_bk);
            if (rt.d_bv) (void)cudaFree(rt.d_bv);
            if (rt.d_bo) (void)cudaFree(rt.d_bo);
            if (rt.d_b_ffn_gate) (void)cudaFree(rt.d_b_ffn_gate);
            if (rt.d_b_ffn_up) (void)cudaFree(rt.d_b_ffn_up);
            if (rt.d_b_ffn_down) (void)cudaFree(rt.d_b_ffn_down);
            if (rt.d_rope_inv_freq_short) (void)cudaFree(rt.d_rope_inv_freq_short);
            if (rt.d_rope_inv_freq_long) (void)cudaFree(rt.d_rope_inv_freq_long);
            free_dev_tp2_mat(rt.wqkvg);
            free_dev_tp2_mat(rt.wq);
            free_dev_tp2_mat(rt.wk);
            free_dev_tp2_mat(rt.wv);
            free_dev_tp2_mat(rt.wgate);
            free_dev_tp2_mat(rt.wo);
            if (rt.d_sign_in_qkv) (void)cudaFree(rt.d_sign_in_qkv);
            free_dev_tp2_mat(rt.ffn_gu_fused);
            free_dev_tp2_mat(rt.ffn_gate);
            free_dev_tp2_mat(rt.ffn_up);
            free_dev_tp2_mat(rt.ffn_down);
            if (rt.d_ffn_up_sign_in && rt.d_ffn_up_sign_in != rt.d_ffn_gate_sign_in) {
              (void)cudaFree(rt.d_ffn_up_sign_in);
            }
            if (rt.d_ffn_gate_sign_in) (void)cudaFree(rt.d_ffn_gate_sign_in);
            if (rt.d_v_cache && rt.d_v_cache != rt.d_k_cache) (void)cudaFree(rt.d_v_cache);
            if (rt.d_k_cache) (void)cudaFree(rt.d_k_cache);
            if (rt.d_v_scale && rt.d_v_scale != rt.d_k_scale) (void)cudaFree(rt.d_v_scale);
            if (rt.d_k_scale) (void)cudaFree(rt.d_k_scale);
          }
          rs.layers.clear();
          auto fdev = [](auto*& p) { if (p) { (void)cudaFree(p); p = nullptr; } };
          auto fhost = [](auto*& p) { if (p) { (void)cudaFreeHost(p); p = nullptr; } };
          fdev(rs.d_kv_commit_descs);
          fdev(rs.d_p2p_inbox);
          for (int s = 0; s < kern::tp2::kLl128RingSlots; ++s) fdev(rs.d_p2p_rx[s]);
          fdev(rs.d_p2p_flags);
          fdev(rs.d_epoch);
          fdev(rs.d_timeout_flag);
          fhost(rs.h_timeout_pin);
          fdev(rs.d_dma_tx);
          fdev(rs.d_dma_rx);
          fdev(rs.d_block_tables_glob); fdev(rs.d_block_tables_swa);
          fhost(rs.h_bt_glob_pin); fhost(rs.h_bt_swa_pin);
          fdev(rs.d_kv_f16_k_tmp); fdev(rs.d_kv_f16_v_tmp); fdev(rs.d_seq_linear_slots);
          fdev(rs.d_x); fdev(rs.d_x_norm); fdev(rs.d_q); fdev(rs.d_k_raw); fdev(rs.d_v_raw);
          fdev(rs.d_attn_gate); fdev(rs.d_attn_out); fdev(rs.d_attn_full);
          fdev(rs.d_wo_local); fdev(rs.d_proj_tmp); fdev(rs.d_gate_buf); fdev(rs.d_up_buf);
          fdev(rs.d_ffn_partial); fdev(rs.d_ffn_accum); fdev(rs.d_embd_pool);
          fdev(rs.d_act_i8); fdev(rs.d_act_scale); fdev(rs.d_act_sum); fdev(rs.d_act_wsum); fdev(rs.d_rot_f32_tmp);
          fdev(rs.d_ffn_in_i8); fdev(rs.d_ffn_in_scale); fdev(rs.d_ffn_in_sum); fdev(rs.d_ffn_in_wsum); fdev(rs.d_ffn_in_rot_f32);
          fdev(rs.d_logits); fdev(rs.d_argmax); fdev(rs.d_lm_max_val);
          fdev(rs.d_lm_blk_val); fdev(rs.d_lm_blk_idx);
          fdev(rs.d_argmax_pval); fdev(rs.d_argmax_pidx);
          fdev(rs.d_top20_s1_val); fdev(rs.d_top20_s1_idx);
          fdev(rs.d_top20_val); fdev(rs.d_top20_idx);
          fdev(rs.d_positions); fdev(rs.d_slots_swa); fdev(rs.d_slots_glob); fdev(rs.d_tree_mask);
          fdev(rs.d_vision_block_id);
          fdev(rs.d_step_meta); fhost(rs.h_step_meta_pin);
          fhost(rs.h_positions_pin); fhost(rs.h_slots_swa_pin);
          fhost(rs.h_slots_glob_pin); fhost(rs.h_tree_mask_pin);
          fdev(rs.d_batch_seqs_swa); fdev(rs.d_batch_seqs_glob);
          fhost(rs.h_batch_seqs_swa_pin); fhost(rs.h_batch_seqs_glob_pin);
          fdev(rs.d_tok_seq_id); fhost(rs.h_tok_seq_id_pin);
          fdev(rs.d_gather_rows); fhost(rs.h_gather_rows_pin);
          fdev(rs.d_commit_src_swa); fdev(rs.d_commit_dst_swa);
          fdev(rs.d_commit_src_glob); fdev(rs.d_commit_dst_glob);
          fhost(rs.h_commit_src_swa_pin); fhost(rs.h_commit_dst_swa_pin);
          fhost(rs.h_commit_src_glob_pin); fhost(rs.h_commit_dst_glob_pin);
          fhost(rs.h_argmax_pin); fhost(rs.h_lm_max_val_pin);
          fhost(rs.h_top20_val_pin); fhost(rs.h_top20_idx_pin);
          fdev(rs.d_tap_bf16);
          if (rs.prof_ev0) { (void)cudaEventDestroy(rs.prof_ev0); rs.prof_ev0 = nullptr; }
          if (rs.prof_ev1) { (void)cudaEventDestroy(rs.prof_ev1); rs.prof_ev1 = nullptr; }
          if (rs.ev_embd_copied) { (void)cudaEventDestroy(rs.ev_embd_copied); rs.ev_embd_copied = nullptr; }
          if (rs.ev_comm_fork) { (void)cudaEventDestroy(rs.ev_comm_fork); rs.ev_comm_fork = nullptr; }
          if (rs.ev_comm_join) { (void)cudaEventDestroy(rs.ev_comm_join); rs.ev_comm_join = nullptr; }
          if (rs.comm_rx_stream) {
            (void)cudaStreamSynchronize(rs.comm_rx_stream);
            (void)cudaStreamDestroy(rs.comm_rx_stream);
            rs.comm_rx_stream = nullptr;
          }
          if (rs.compute_stream) {
            vx::dense_fitq1::release_m5_fitq1_scratch(rs.compute_stream);
            vx::dense_fitq2::release_fitq2_scratch(rs.compute_stream);
#if defined(CX_ARCH_PACK_HOPPER)
            vx::arch::hopper::release_hopper_fa3_splitkv_scratch(rs.dev, rs.compute_stream);
#endif
            (void)cudaStreamDestroy(rs.compute_stream);
            rs.compute_stream = nullptr;
          }
        });
      } catch (...) {
      }
      exec_.reset();
    }
    rollback_peer_access();
    if (h_ll128_ring_) { (void)cudaFreeHost(h_ll128_ring_); h_ll128_ring_ = nullptr; }
    if (h_dma_flags_) { (void)cudaFreeHost(h_dma_flags_); h_dma_flags_ = nullptr; }
    for (int s = 0; s < kern::tp2::kLl128RingSlots; ++s) {
      for (int r = 0; r < 2; ++r) {
        if (h_dma_buf_[s][r]) { (void)cudaFreeHost(h_dma_buf_[s][r]); h_dma_buf_[s][r] = nullptr; }
      }
    }
    if (h_embd_stage_pin_) { (void)cudaFreeHost(h_embd_stage_pin_); h_embd_stage_pin_ = nullptr; }
  }

  model::DenseModelSpec spec_;
  plan::SplitPlan plan_;
  EngineConfig cfg_;
  EngineStats stats_{};

  bool is_fitq2_ = false;
  int a8_block_size_ = 128;
  std::shared_ptr<vx::fitq::FitqFile> fitq_file_;
  std::shared_ptr<vx::fitq2::Fitq2Model> fitq2_file_;
  const vx::fitq::TensorRecord* embed_rec_ = nullptr;
  const vx::fitq2::TensorRecord* embed_rec_v2_ = nullptr;

  std::vector<Tp2LayerShardMeta> shard_meta_;
  std::unique_ptr<DualRankExecutor> exec_;
  Tp2RankState ranks_[2];
  size_t rank_free_after_weights_[2] = {0, 0};
  size_t rank_free_after_ws_[2] = {0, 0};

  kern::tp2::Ll128RingLayout ll128_lo_{};
  uint8_t* h_ll128_ring_ = nullptr;
  uint8_t* d_host_ring_ptr_[2] = {nullptr, nullptr};
  uint8_t* h_dma_buf_[kern::tp2::kLl128RingSlots][2] = {};
  kern::tp2::Ll128Flag* h_dma_flags_ = nullptr;
  kern::tp2::Ll128Flag* d_dma_flags_ptr_[2] = {nullptr, nullptr};
  int dma_max_rows_ = 512;
  size_t dma_slot_bytes_ = 0;
  bool use_p2p_ = false;
  bool peer_lease_held_[2] = {false, false};
  bool p2p_is_nvlink_ = false;
  double p2p_bi_gbs_ = 0.0;
  int min_sm_count_ = 16;
  int p2p_cta_cap_ = kern::tp2::kPcieP2pCtaCap;
  int p2p_1cta_max_elems_ = kern::tp2::kP2p1CtaMaxElems;
  int p2p_bounded_max_elems_ = kern::tp2::kPcieP2pBoundedMaxElems;
  bool any_wo_replicated_ = false;
  bool tp_exact_wire_f32_ = false;
  bool tp_wire_i8_ = false;
  std::string link_label_ = "PCIe-Host-DMA";

  int bulk_max_cols_ = 6656;

  float* h_embd_stage_pin_ = nullptr;
  int h_embd_stage_cap_ = 0;
  std::vector<float> h_embd_dyn_;

  int v_split_ = 0;
  bool keep_full_head_on_rank0_ = false;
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

  int max_slots_ = 1;
  int max_batch_ = kPrefillChunkSize;
  int logit_row_cap_ = kMaxSpecWindow;
  int max_q_local_ = 0;
  int max_q_full_ = 0;
  int max_kv_local_ = 0;
  int max_n_ff_local_ = 0;
  int uniform_swa_ring_cap_ = 0;
  int uniform_swa_slot_stride_ = 0;
  int uniform_glob_slot_stride_ = 0;
  int active_prefill_slot_ = 0;

  int seq_len_ = 0;
  int max_seq_since_reset_ = 0;
  std::vector<int> slot_seq_len_;
  std::vector<int> slot_max_seq_;
  int last_tree_m_ = 0;
  std::vector<int32_t> last_slots_swa_;
  std::vector<int32_t> last_slots_glob_;
  std::vector<Tp2LastBatchRec> last_batch_recs_;
  bool last_logits_scaled_ = false;
  std::vector<double> last_shard_mass0_;
  std::vector<double> last_shard_mass1_;

  std::vector<int32_t> tap_layer_ids_;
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

  std::vector<Tp2GraphEntry> cuda_graphs_;
  bool cuda_graph_disabled_ = false;
  bool dec_prof_enabled_ = false;
  bool pf_prof_enabled_ = false;
  int pf_prof_printed_ = 0;
};

}  // namespace

bool can_use_fitq1_tp2(const fitq::Fitq1DenseWeights& weights,
                       const plan::SplitPlan& split_plan,
                       const EngineConfig& cfg,
                       std::string* why_not) {
  if (cfg.devices.size() != 2 || cfg.devices[0] == cfg.devices[1]) {
    if (why_not) *why_not = "requires exactly 2 distinct GPUs";
    return false;
  }
  if (cfg.parallel_pref == plan::ParallelPref::Pipeline) {
    if (why_not) *why_not = "--parallel pp selected";
    return false;
  }
  if (!cfg.lora_adapters.empty()) {
    if (why_not) *why_not = "runtime LoRA adapters are not supported in TP=2";
    return false;
  }
  if (cfg.engram_adapter != nullptr) {
    if (why_not) *why_not = "--engram-adapter (.vxeg) is currently supported on GGUF models only";
    return false;
  }
  if (split_plan.tp_world != 2) {
    if (why_not) *why_not = "planner selected non-TP=2 mode (asymmetric or insufficient per-GPU VRAM)";
    return false;
  }
  if (split_plan.ffn_vram_ratio < 0.999 ||
      split_plan.attn_layers_in_vram < weights.spec.n_layer ||
      split_plan.host_pinned_dma_bytes > 0 ||
      split_plan.host_avx2_ram_bytes > 0) {
    if (why_not) *why_not = "TP=2 requires 100% Full-VRAM weight residency per GPU";
    return false;
  }
  std::vector<Tp2LayerShardMeta> tmp;
  return compute_fitq1_tp2_layer_shards(weights, tmp, why_not);
}

std::unique_ptr<EngineBackend> make_fitq1_tp2_engine_backend(const fitq::Fitq1DenseWeights& weights,
                                                             const plan::SplitPlan& split_plan,
                                                             const EngineConfig& cfg) {
  return std::make_unique<Fitq1Tp2Backend>(weights, split_plan, cfg);
}

}  // namespace axd::engine
