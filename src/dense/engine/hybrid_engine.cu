#include "engine/engine_backend.h"
#include "dense/engine/pp_engine.h"
#include "dense/engine/tp2_engine.h"
#include "spec/paged_attn_policy.h"
#include "spec/dflash_policy.h"
#include "spec/ple_host_worker.h"
#include "engine/hybrid_engine.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include "arch/rank_route.h"
#include "core/error.h"
#include "fitq/fitq_dense_model.h"
#include "gpu/device_ctx.cuh"
#include "gpu/green_ctx.cuh"
#include "kern/cpu_fitq_avx2.h"
#include "kern/gpu_dense_ops.cuh"
#include "kern/gpu_fitq_sm86.cuh"
#include "kern/gpu_nvfp4_sm120.cuh"
#include "kern/gpu_persistent_decode.cuh"
#include "kern/gpu_vtq_sm70.cuh"
#include "kern/gpu_xq_v22.cuh"
#include "kern/gpu_xq_kv_v2.cuh"
#include "multi/peer_link_policy.h"
#include "quant/nvfp4.h"
#include "platform/platform.h"
#include "platform/ram_probe.h"
#include "quant/dequant.h"
#include "quant/fitq_encoder_128.h"
#include "quant/vtq.h"
#include "quant/vtq_encoder_sm70.h"

namespace axd::engine {

namespace {

#define AXD_CU_CK(call)                                                                          \
  do {                                                                                           \
    cudaError_t err__ = (call);                                                                  \
    if (err__ != cudaSuccess) {                                                                  \
      vx::fail("CUDA error at {}:{}: {} ({})", __FILE__, __LINE__, cudaGetErrorString(err__),    \
               static_cast<int>(err__));                                                         \
    }                                                                                            \
  } while (0)

inline void host_spin_wait_event(cudaEvent_t ev) {
  // User-space `cudaEventQuery` flushes WDDM command queues immediately and avoids 50-200 us Win32 kernel sleep jitter!
  for (int spin = 0; spin < 500000; ++spin) {
    const cudaError_t st = cudaEventQuery(ev);
    if (st == cudaSuccess) return;
    if (st != cudaErrorNotReady) AXD_CU_CK(st);
#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
  }
  AXD_CU_CK(cudaEventSynchronize(ev));
}

inline void host_spin_wait_flag(volatile uint32_t* flag, uint32_t expected, cudaStream_t fallback_stream) {
  // Zero-WDDM-flush mapped spin-word (`~2.7 us` PCIe RTT on Ampere WDDM!) with periodic WDDM kick & error safety fallback.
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
  AXD_CU_CK(cudaStreamSynchronize(fallback_stream));
}

void* cuda_alloc_padded(size_t nbytes) {
  if (nbytes == 0) return nullptr;
  void* p = nullptr;
  AXD_CU_CK(cudaMalloc(&p, nbytes + 64));
  AXD_CU_CK(cudaMemset(static_cast<uint8_t*>(p) + nbytes, 0, 64));
  return p;
}

// Fast VRAM Q8_0 Token Embedding Gather + Dequant (`1 block = 34 B -> 32 FP32` = `8x float4` stores!).
// Eliminates single-threaded CPU dequant + 67 MB unpinned PCIe H2D on 4K/32K prefill & 2 MB H2D on C=128 decode!
static __global__ void __launch_bounds__(256) k_gather_dequant_q8_0_embd_f32(
    const uint8_t* __restrict__ table,
    int n_vocab,
    size_t row_bytes,
    const int32_t* __restrict__ tokens,
    int M,
    int n_embd,
    float scale,
    float* __restrict__ out) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int32_t tid = tokens[m];
  if (tid < 0 || tid >= n_vocab) return;
  const uint8_t* row = table + static_cast<size_t>(tid) * row_bytes;
  float* dst = out + static_cast<size_t>(m) * static_cast<size_t>(n_embd);
  const int nb32 = n_embd >> 5;
  const int lane = static_cast<int>(threadIdx.x);
  // 256 threads = 8 warps; each thread handles 1 Q8_0 block (32 elems) per stride -> 8x float4 coalesced writes!
  // Better: 32 threads per 8 blocks (1 thread = 8 elems = 2x float4 -> 100% coalesced across warp!).
  const int grp4 = lane >> 2;   // 0..63 (64 blocks of 32 elems per pass!)
  const int l4 = lane & 3;      // 0..3  (8 elems = 2x float4 per lane)
  for (int b = grp4; b < nb32; b += 64) {
    const uint8_t* bp = row + static_cast<size_t>(b) * 34u;
    const uint16_t d_bits = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
    __half dh;
    std::memcpy(&dh, &d_bits, sizeof(dh));
    const float sc = __half2float(dh) * scale;
    const int8_t* qp = reinterpret_cast<const int8_t*>(bp + 2 + (l4 << 3));
    const float4 v0 = make_float4(static_cast<float>(qp[0]) * sc, static_cast<float>(qp[1]) * sc,
                                  static_cast<float>(qp[2]) * sc, static_cast<float>(qp[3]) * sc);
    const float4 v1 = make_float4(static_cast<float>(qp[4]) * sc, static_cast<float>(qp[5]) * sc,
                                  static_cast<float>(qp[6]) * sc, static_cast<float>(qp[7]) * sc);
    float* dp = dst + (b << 5) + (l4 << 3);
    *reinterpret_cast<float4*>(dp) = v0;
    *reinterpret_cast<float4*>(dp + 4) = v1;
  }
}

float* upload_fp32_vec(const std::vector<float>& v) {
  if (v.empty()) return nullptr;
  void* d = nullptr;
  AXD_CU_CK(cudaMalloc(&d, v.size() * sizeof(float)));
  AXD_CU_CK(cudaMemcpy(d, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));
  return static_cast<float*>(d);
}

uint8_t* upload_raw_rows(const uint8_t* src, size_t bytes) {
  if (!src || bytes == 0) return nullptr;
  uint8_t* d = static_cast<uint8_t*>(cuda_alloc_padded(bytes));
  AXD_CU_CK(cudaMemcpy(d, src, bytes, cudaMemcpyHostToDevice));
  return d;
}

inline constexpr bool is_vtq_type(uint32_t t) {
  return vx::quant::vtq::is_vtq(static_cast<int>(t));
}

inline constexpr bool is_trellis128_type(uint32_t t) {
  return vx::quant::fitq::is_fitq(static_cast<int>(t)) ||
         vx::quant::vtq::is_vtq(static_cast<int>(t)) ||
         vx::ggml_is_xq_v22(t);
}

inline void copy_col_slice(uint32_t type, const uint8_t* src, size_t src_rb, size_t src_col_off,
                           uint8_t* dst, size_t dst_rb, int nrows) {
  if (vx::ggml_is_txq(type)) {
    const int n_st = nrows >> 4;
    const size_t dst_st = 16u * dst_rb;
    const size_t src_st = 16u * src_rb;
    const size_t off_st = 16u * src_col_off;
    for (int st = 0; st < n_st; ++st) {
      std::memcpy(dst + static_cast<size_t>(st) * dst_st,
                  src + static_cast<size_t>(st) * src_st + off_st, dst_st);
    }
  } else {
    for (int i = 0; i < nrows; ++i) {
      std::memcpy(dst + static_cast<size_t>(i) * dst_rb,
                  src + static_cast<size_t>(i) * src_rb + src_col_off, dst_rb);
    }
  }
}

uint8_t* upload_fitq_sp_concat(uint32_t type,
                               std::span<const std::pair<const uint8_t*, int>> segs,
                               size_t src_rb,
                               int ncols,
                               bool& out_is_sp,
                               bool allow_adapair = true) {
  int total_rows = 0;
  for (const auto& sg : segs) total_rows += sg.second;
  if (total_rows <= 0 || src_rb == 0) {
    out_is_sp = false;
    return nullptr;
  }
  const size_t total_bytes = static_cast<size_t>(total_rows) * src_rb;
  std::vector<uint8_t> host_buf(total_bytes);
  if (vx::quant::fitq::is_fitq(static_cast<int>(type)) && (ncols % 128 == 0)) {
    kern::fitq_sp::pack_fitq_concat_sp(type, segs, src_rb, host_buf.data(), ncols / 128);
    out_is_sp = true;
  } else if (is_vtq_type(type) && (ncols % 128 == 0)) {
    if (allow_adapair && vx::arch::ada::device_uses_adapair_s8()) {
      vx::arch::ada::pack_vtq_concat_adapair(type, segs, src_rb, host_buf.data(), ncols / 128);
    } else {
      kern::vtq_gpu::pack_vtq_concat_qp(type, segs, src_rb, host_buf.data(), ncols / 128);
    }
    out_is_sp = true;
  } else if (vx::ggml_is_vxq2(type) && (ncols % 128 == 0)) {
    kern::xq_gpu::pack_vxq2_concat_qp(type, segs, src_rb, host_buf.data(), ncols / 128);
    out_is_sp = true;
  } else if (vx::ggml_is_atxq(type) && (ncols % 128 == 0)) {
    kern::xq_gpu::pack_atxq_concat_aligned(type, segs, src_rb, host_buf.data(), ncols / 128);
    out_is_sp = true;
  } else if (vx::ggml_is_txq(type) && (ncols % 128 == 0)) {
    size_t off = 0;
    for (const auto& sg : segs) {
      if (sg.first && sg.second > 0) {
        const size_t nb = static_cast<size_t>(sg.second) * src_rb;
        std::memcpy(host_buf.data() + off, sg.first, nb);
        off += nb;
      }
    }
    out_is_sp = true;
  } else if (vx::quant::nvfp4::is_nvfp4(static_cast<int>(type)) && (ncols % 64 == 0)) {
    kern::nvfp4_gpu::pack_nvfp4_concat_sp(segs, src_rb, host_buf.data(), ncols / 64);
    out_is_sp = true;
#if defined(CX_ARCH_PACK_HOPPER)
  } else if (type == static_cast<uint32_t>(vx::GgmlType::Q8_0) && (ncols % 128 == 0) &&
             kern::gpu::current_device_cc() == 90 && vx::arch::hopper::hopper_q8s_enabled()) {
    const size_t q8s_bytes = vx::arch::hopper::hopper_q8s_total_bytes(total_rows, ncols);
    if (q8s_bytes > 0u) {
      std::vector<uint8_t> q8s_buf(q8s_bytes, 0u);
      std::vector<const uint8_t*> ptrs;
      std::vector<int> rows;
      ptrs.reserve(segs.size());
      rows.reserve(segs.size());
      for (const auto& sg : segs) {
        ptrs.push_back(sg.first);
        rows.push_back(sg.second);
      }
      vx::arch::hopper::hopper_pack_q8_0_concat_q8s(
          ptrs.data(), rows.data(), static_cast<int>(segs.size()), src_rb, q8s_buf.data(), ncols);
      out_is_sp = true;
      return upload_raw_rows(q8s_buf.data(), q8s_bytes);
    }
    out_is_sp = false;
#endif
  } else {
    size_t off = 0;
    for (const auto& sg : segs) {
      if (sg.first && sg.second > 0) {
        const size_t nb = static_cast<size_t>(sg.second) * src_rb;
        std::memcpy(host_buf.data() + off, sg.first, nb);
        off += nb;
      }
    }
    out_is_sp = false;
  }
  return upload_raw_rows(host_buf.data(), total_bytes);
}

uint8_t* upload_fitq_sp_matrix(uint32_t type, const uint8_t* src, int nrows, size_t src_rb, int ncols, bool& out_is_sp,
                               bool allow_adapair = true) {
  const std::pair<const uint8_t*, int> one{src, nrows};
  return upload_fitq_sp_concat(type, std::span<const std::pair<const uint8_t*, int>>(&one, 1), src_rb, ncols, out_is_sp, allow_adapair);
}

struct alignas(16) DecodeStepMeta {
  int32_t prefix_before;
  int32_t pad[3];
  int32_t tokens[kMaxSpecWindow];
  int32_t positions[kMaxSpecWindow];
  int32_t slots_swa[kMaxSpecWindow];
  int32_t slots_glob[kMaxSpecWindow];
  uint32_t tree_mask[kMaxSpecWindow];
};

struct DecodeGraphEntry {
  DecodeGraphKey key;
  int seen = 0;
  cudaGraphExec_t exec = nullptr;
};

struct LayerKvCommitDesc {
  void* d_k = nullptr;
  void* d_v = nullptr;
  __half* d_ks = nullptr;
  __half* d_vs = nullptr;
  uint32_t* d_k_qjl5 = nullptr;
  uint16_t* d_v_unit = nullptr;
  int kv_dim = 0;
  int n_head_kv = 0;
  int swa_ring_cap = 0;
  int is_sliding = 0;
  int xq_code_bytes = 0;
};

struct TreeCommitPlan32 {
  int32_t src_swa[kMaxSpecWindow];
  int32_t src_glob[kMaxSpecWindow];
  int seq_base = 0;
};

struct DevGgufLoraPair {
  float* d_A = nullptr;
  float* d_B = nullptr;
  int rank = 0;
  int in_dim = 0;
  int out_dim = 0;
  float scale = 0.0f;
};

template <int KV_FMT>
static __global__ void __launch_bounds__(256) k_commit_kv_all_layers(
    const LayerKvCommitDesc* __restrict__ layers,
    TreeCommitPlan32 plan,
    int K) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int l = static_cast<int>(blockIdx.y);
  const LayerKvCommitDesc d = layers[l];

  if constexpr (KV_FMT == 3) {
    uint8_t* kc = static_cast<uint8_t*>(d.d_k);
    uint8_t* vc = static_cast<uint8_t*>(d.d_v);
    const int code_row = d.n_head_kv * d.xq_code_bytes;
    const int qjl_row = d.n_head_kv * 5;
    for (int step = 0; step < K; ++step) {
      const int src_slot = d.is_sliding ? plan.src_swa[step] : plan.src_glob[step];
      const int dst_slot = d.is_sliding ? ((plan.seq_base + step) % d.swa_ring_cap) : (plan.seq_base + step);
      if (src_slot == dst_slot) continue;
      if (idx < code_row) {
        kc[static_cast<size_t>(dst_slot) * code_row + idx] = kc[static_cast<size_t>(src_slot) * code_row + idx];
        if (vc != kc) vc[static_cast<size_t>(dst_slot) * code_row + idx] = vc[static_cast<size_t>(src_slot) * code_row + idx];
      }
      if (idx < qjl_row) {
        d.d_k_qjl5[static_cast<size_t>(dst_slot) * qjl_row + idx] =
            d.d_k_qjl5[static_cast<size_t>(src_slot) * qjl_row + idx];
      }
      if (idx < d.n_head_kv) {
        d.d_v_unit[static_cast<size_t>(dst_slot) * d.n_head_kv + idx] =
            d.d_v_unit[static_cast<size_t>(src_slot) * d.n_head_kv + idx];
      }
    }
  } else if constexpr (KV_FMT == 2) {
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

static __global__ void __launch_bounds__(256) k_scale_f32_inplace(
    float* __restrict__ d_x, int total, float scale) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < total) {
    d_x[idx] *= scale;
  }
}

template <int KV_FMT>
static __global__ void __launch_bounds__(256) k_commit_kv_batch_all_layers(
    const LayerKvCommitDesc* __restrict__ layers,
    const int32_t* __restrict__ src_swa,
    const int32_t* __restrict__ dst_swa,
    int n_swa,
    const int32_t* __restrict__ src_glob,
    const int32_t* __restrict__ dst_glob,
    int n_glob) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int l = static_cast<int>(blockIdx.y);
  const LayerKvCommitDesc d = layers[l];
  const int n = d.is_sliding ? n_swa : n_glob;
  if (n <= 0) return;
  const int32_t* src_arr = d.is_sliding ? src_swa : src_glob;
  const int32_t* dst_arr = d.is_sliding ? dst_swa : dst_glob;

  if constexpr (KV_FMT == 3) {
    uint8_t* kc = static_cast<uint8_t*>(d.d_k);
    uint8_t* vc = static_cast<uint8_t*>(d.d_v);
    const int code_row = d.n_head_kv * d.xq_code_bytes;
    const int qjl_row = d.n_head_kv * 5;
    for (int i = 0; i < n; ++i) {
      const int s = src_arr[i];
      const int t = dst_arr[i];
      if (s == t) continue;
      if (idx < code_row) {
        kc[static_cast<size_t>(t) * code_row + idx] = kc[static_cast<size_t>(s) * code_row + idx];
        if (vc != kc) vc[static_cast<size_t>(t) * code_row + idx] = vc[static_cast<size_t>(s) * code_row + idx];
      }
      if (idx < qjl_row) {
        d.d_k_qjl5[static_cast<size_t>(t) * qjl_row + idx] =
            d.d_k_qjl5[static_cast<size_t>(s) * qjl_row + idx];
      }
      if (idx < d.n_head_kv) {
        d.d_v_unit[static_cast<size_t>(t) * d.n_head_kv + idx] =
            d.d_v_unit[static_cast<size_t>(s) * d.n_head_kv + idx];
      }
    }
  } else if constexpr (KV_FMT == 2) {
    uint8_t* kc = static_cast<uint8_t*>(d.d_k);
    uint8_t* vc = static_cast<uint8_t*>(d.d_v);
    const int kv_bytes = d.kv_dim >> 1;
    const int kv_groups = d.kv_dim >> 5;
    for (int i = 0; i < n; ++i) {
      const int s = src_arr[i];
      const int t = dst_arr[i];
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
    for (int i = 0; i < n; ++i) {
      const int s = src_arr[i];
      const int t = dst_arr[i];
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
    for (int i = 0; i < n; ++i) {
      const int s = src_arr[i];
      const int t = dst_arr[i];
      if (s == t) continue;
      if (idx < d.kv_dim) {
        kc[static_cast<size_t>(t) * d.kv_dim + idx] = kc[static_cast<size_t>(s) * d.kv_dim + idx];
        if (vc != kc) vc[static_cast<size_t>(t) * d.kv_dim + idx] = vc[static_cast<size_t>(s) * d.kv_dim + idx];
      }
    }
  }
}

static __global__ void __launch_bounds__(256) k_pack_layer_tap_bf16(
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

static __global__ void __launch_bounds__(256) k_pack_single_tap_bf16(
    const float* __restrict__ d_x, int n_elems, uint16_t* __restrict__ d_out_bf16) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < n_elems) {
    const uint32_t u = __float_as_uint(d_x[idx]);
    d_out_bf16[idx] = ((u & 0x7FFFFFFFu) > 0x7F800000u)
                          ? static_cast<uint16_t>((u >> 16) | 0x0040u)
                          : static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
  }
}

static __global__ void __launch_bounds__(256) k_gather_rows_f32(
    const float* __restrict__ src, const int32_t* __restrict__ row_idx,
    int n_rows, int cols, float* __restrict__ dst) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int total = n_rows * cols;
  if (idx < total) {
    const int r = idx / cols;
    const int c = idx - r * cols;
    const int sr = row_idx[r];
    dst[idx] = src[static_cast<size_t>(sr) * static_cast<size_t>(cols) + c];
  }
}

}  // namespace

struct GgufEngineImpl {
  struct NumaSlabAllocation {
    uint8_t* ptr = nullptr;
    size_t bytes = 0;
    bool cuda_registered = false;
  };

  struct LayerRuntime {
    // Norms & scalars (VRAM)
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
    std::vector<float> h_b_ffn_gate;
    std::vector<float> h_b_ffn_up;

    // Optional custom RoPE inv_freq tables (`Linear`, `YaRN`, `LongRoPE` short/long)
    float* d_rope_inv_freq_short = nullptr;
    float* d_rope_inv_freq_long = nullptr;
    float rope_mscale_short = 1.0f;
    float rope_mscale_long = 1.0f;

    // Attention weights (VRAM: concatenated `[wq; wk; wv; wgate]` when homogeneous, or separate when heterogeneous)
    bool attn_homog = true;
    uint32_t attn_type = 0;
    uint32_t wq_type = 0, wk_type = 0, wv_type = 0, wgate_type = 0, wo_type = 0;
    size_t rb_qkv_in = 0;
    size_t rb_wq = 0, rb_wk = 0, rb_wv = 0, rb_wgate = 0;
    size_t rb_wo_in = 0;
    int qkvg_rows = 0;
    bool qkvg_is_sp = false;
    bool wo_is_sp = false;
    float qkvg_scale2[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float wq_scale2 = 1.0f, wk_scale2 = 1.0f, wv_scale2 = 1.0f, wgate_scale2 = 1.0f, wo_scale2 = 1.0f;
    uint8_t* d_qkvg = nullptr;
    uint8_t* d_wq = nullptr;
    uint8_t* d_wk = nullptr;
    uint8_t* d_wv = nullptr;
    uint8_t* d_wgate = nullptr;
    uint8_t* d_wo = nullptr;
    float* d_qkvg_row_scales = nullptr;
    float* d_wq_row_scales = nullptr;
    float* d_wk_row_scales = nullptr;
    float* d_wv_row_scales = nullptr;
    float* d_wgate_row_scales = nullptr;
    float* d_wo_row_scales = nullptr;

    // KV Cache (VRAM): FP16 (`__half*`), INT8, FP4, or XQ-KV v2 (`2|3|4`-bit + QJL + per-slot `mu_k/mu_v`)
    int swa_ring_cap = 0;
    int kv_cap_tokens = 0;
    void* d_k_cache = nullptr;
    void* d_v_cache = nullptr;
    __half* d_k_scale = nullptr;
    __half* d_v_scale = nullptr;
    uint32_t* d_k_qjl5 = nullptr;
    uint16_t* d_v_unit = nullptr;
    float* d_xq_kv_mu_k = nullptr;
    float* d_xq_kv_mu_v = nullptr;

    // 3-Way + VRAM-Gated GeGLU-Sparse Split FFN Weights:
    bool ffn_homog_gated = true;
    uint32_t ffn_type = 0;
    uint32_t ffn_gate_type = 0, ffn_up_type = 0, ffn_down_type = 0;
    int n_vram = 0;
    int n_dma = 0;
    int n_cpu = 0;
    size_t rb_gu = 0;
    size_t rb_gate = 0, rb_up = 0;
    float gate_scale2 = 1.0f, up_scale2 = 1.0f, down_scale2 = 1.0f;

    // (1) Static VRAM FFN slice (concatenated `[gate; up]` in FITQ-SP when homogeneous, or separate `d_gate_vram`/`d_up_vram`)
    size_t rb_down_vram = 0;
    bool gu_vram_is_sp = false;
    bool down_vram_is_sp = false;
    uint8_t* d_gate_up_vram = nullptr;
    uint8_t* d_gate_vram = nullptr;
    uint8_t* d_up_vram = nullptr;
    uint8_t* d_down_vram = nullptr;
    float* d_gu_vram_row_scales = nullptr;
    float* d_gate_vram_row_scales = nullptr;
    float* d_up_vram_row_scales = nullptr;
    float* d_down_vram_row_scales = nullptr;
    float* d_gu_dma_row_scales = nullptr;
    float* d_gate_dma_row_scales = nullptr;
    float* d_up_dma_row_scales = nullptr;
    float* d_gu_cpu_row_scales = nullptr;
    float* d_gate_cpu_row_scales = nullptr;
    float* d_up_cpu_row_scales = nullptr;
    std::vector<float> h_gate_cpu_row_scales;
    std::vector<float> h_up_cpu_row_scales;
    std::vector<float> h_down_row_scales;

    // Optional VRAM GeGLU Gate Router for CPU-spilled neurons (`[n_cpu, n_embd]` in VRAM!)
    bool cpu_gate_in_vram = false;
    bool router_is_sp = false;
    uint8_t* d_gate_cpu_router = nullptr;

    // (2) Async PCIe H2D Ping-Pong DMA FFN slice (1 contiguous page-locked host slab: FITQ-SP8 `[gate;up] | down`!)
    size_t rb_down_dma = 0;
    size_t dma_gate_off = 0;
    size_t dma_up_off = 0;
    size_t dma_down_off = 0;
    size_t dma_total_bytes = 0;
    bool dma_is_sp = false;
    uint8_t* h_dma_slab = nullptr;
    size_t h_dma_alloc_bytes = 0;
    bool h_dma_registered = false;
    bool h_dma_cuda_host = false;

    // (3) Dual-NUMA Memory-Controller Striped CPU FFN slice (`VirtualAllocExNuma` per active memory die!)
    size_t rb_down_cpu = 0;
    size_t pf_cpu_gate_off = 0;
    size_t pf_cpu_up_off = 0;
    size_t pf_cpu_down_off = 0;
    size_t pf_cpu_total_bytes = 0;
    bool pf_cpu_is_sp = false;
    uint8_t* h_pf_fitq_slab = nullptr;  // Zero-copy driver-pinned contiguous FITQ-SP8 slab for GPU Prefill!
    size_t h_pf_alloc_bytes = 0;
    bool h_pf_registered = false;
    bool h_pf_cuda_host = false;
    std::vector<NumaSlabAllocation> numa_allocs;
    std::vector<kern::cpu::CpuNumaStripe> cpu_stripes;

    // Gemma 4 Small (E2B / E4B) Per-Layer Embeddings (PLE)
    uint32_t ple_gate_type = 0, ple_proj_type = 0;
    size_t rb_ple_gate = 0, rb_ple_proj = 0;
    bool ple_gate_is_sp = false, ple_proj_is_sp = false;
    float ple_gate_scale2 = 1.0f, ple_proj_scale2 = 1.0f;
    uint8_t* d_ple_gate = nullptr;
    uint8_t* d_ple_proj = nullptr;
    float* d_ple_post_norm = nullptr;

    // Runtime LoRA adapters per target projection
    std::vector<DevGgufLoraPair> lora[static_cast<size_t>(model::LoraTarget::Count)];
    bool has_qkv_lora = false;
    bool has_o_lora = false;
    bool has_ffn_in_lora = false;
    bool has_ffn_dn_lora = false;

    // Post-hoc Conditional Memory Engram Adapter (`--engram-adapter <file.vxeg>`)
    bool has_engram_adapter = false;
    __half* d_engram_wproj_f16 = nullptr;
    float* d_engram_wm = nullptr;
    float* d_engram_wu = nullptr;
  };

  model::DenseModelSpec spec;
  plan::SplitPlan plan;
  EngineConfig cfg;
  StageSlice stage{};
  EngineStats stats;
  bool kv_int8 = true;
  bool kv_fp4 = false;
  int kv_xq_bits = 0;
  std::vector<uint8_t> slot_mu_frozen;
  bool use_paged_kv = false;
  bool has_swa_layers = false;
  int uniform_swa_win = 0;
  int bt_stride = 0;
  int paged_glob_blocks = 0;
  int paged_swa_blocks = 0;
  PagedKvManager paged_glob;
  PagedKvManager paged_swa;
  int32_t* d_block_tables_glob = nullptr;
  int32_t* d_block_tables_swa = nullptr;
  int32_t* h_bt_glob_pin = nullptr;
  int32_t* h_bt_swa_pin = nullptr;
  std::vector<int32_t> h_bt_stage;
  __half* d_kv_f16_k_tmp = nullptr;
  __half* d_kv_f16_v_tmp = nullptr;
  int32_t* d_seq_linear_slots = nullptr;
  int max_lora_rank = 0;
  float* d_lora_tmp = nullptr;
  float* d_embd_pool = nullptr;

  // Post-hoc Conditional Memory Engram Adapter state (Host tables + GPU step staging):
  std::shared_ptr<model::EngramAdapter> engram_adapter;
  bool has_engram_adapter = false;
  bool engram_step_active = false;
  int engram_concat_dim = 0;
  float engram_alpha = 0.2f;
  float* d_engram_c = nullptr;
  uint8_t* d_engram_active = nullptr;
  std::vector<float> h_engram_c_stage;
  std::vector<uint8_t> h_engram_active_stage;
  std::vector<std::vector<int32_t>> slot_tok_history;

  // Gemma 4 PLE global state
  bool has_ple = false;
  uint32_t ple_embd_type = 0;
  size_t ple_embd_rb = 0;
  float ple_embd_scale2 = 1.0f;
  std::vector<uint8_t> h_ple_table;
  std::vector<float> h_ple_tok_stage;
  uint32_t ple_model_proj_type = 0;
  size_t ple_model_proj_rb = 0;
  bool ple_model_proj_is_sp = false;
  float ple_model_proj_scale2 = 1.0f;
  uint8_t* d_ple_model_proj = nullptr;
  float* d_ple_proj_norm = nullptr;
  float* d_ple_tok = nullptr;
  float* d_ple_all = nullptr;
  float* d_ple_gate_buf = nullptr;
  int decode_split_S = 0;
  int max_n_head = 0;
  float* d_split_val = nullptr;
  float* d_split_meta = nullptr;

  bool use_wmma_fp16 = false;
  int seq_len = 0;
  int max_seq_since_reset = 0;
  int max_slots = 1;
  int active_prefill_slot = 0;
  int uniform_swa_ring_cap = 0;
  int uniform_swa_slot_stride = 0;
  int uniform_glob_slot_stride = 0;
  bool has_long_rope = false;
  int logit_row_cap = kMaxSpecWindow;
  int max_decode_m = kMaxSpecWindow;
  int argmax_row_cap = kMaxSpecWindow;
  int argmax_chunk_cap = kern::gpu::kFastArgmaxChunks;
  std::vector<int> slot_seq_len;
  std::vector<int> slot_max_seq;

  // Host embedding lookup copy (`[n_vocab, n_embd]`) + optional GPU NVFP4 zero-copy/VRAM table view
  uint32_t embd_type = 0;
  size_t embd_rb = 0;
  float embd_scale2 = 1.0f;
  std::vector<uint8_t> h_token_embd;
  uint8_t* d_token_embd_table = nullptr;
  bool token_embd_host_registered = false;
  bool token_embd_device_alloc = false;
  int32_t* d_prefill_tokens = nullptr;

  float* d_output_norm = nullptr;
  float* d_output_norm_bias = nullptr;
  uint32_t head_type = 0;
  size_t head_rb = 0;
  bool head_is_sp = false;
  float head_scale2 = 1.0f;
  uint8_t* d_output_head = nullptr;
  float* d_head_row_scales = nullptr;

  std::vector<LayerRuntime> layers;
  LayerKvCommitDesc* d_kv_commit_descs = nullptr;
  bool any_non_sp_gpu_slice = false;
  bool any_offload_slice = false;
  bool any_xq_v22 = false;
  bool any_non_xq_trellis = false;
  bool need_xq_fp32_fallback = false;
  bool allow_adapair_mode = false;

  // Streams & Events for 3-Way Hardware Overlap (optional CUDA 12.5+ Green Contexts SM partition)
  vx::gpu::GreenCtxPartition green_ctx;
  cudaStream_t compute_stream = nullptr;
  cudaStream_t dma_stream = nullptr;
  // Optional SM-Level Single-Launch Persistent Megakernel FFN Decode (`VX_PERSISTENT_DECODE`)
  axd::kern::persistent::PersistentDecodeWorkspace persistent_ws;
  axd::kern::persistent::PersistentFfnLayerDesc* d_persistent_ffn_descs = nullptr;
  std::vector<uint8_t> layer_can_persistent_ffn;
  int persistent_decode_mode = 2;  // 0=off, 1=force all ATXQ/VXQ tiers, 2=auto (sm_80+, <=T3.0)
  bool persistent_decode_det = false;
  cudaEvent_t ev_x_ready = nullptr;
  cudaEvent_t ev_embd_raw_copied = nullptr;
  bool embd_raw_pending = false;
  cudaEvent_t ev_dma_ready[2] = {nullptr, nullptr};
  cudaEvent_t ev_dma_consumed[2] = {nullptr, nullptr};
  bool dma_pp_in_use[2] = {false, false};
  cudaEvent_t ev_pf_cpu_ready[2] = {nullptr, nullptr};
  cudaEvent_t ev_pf_cpu_consumed[2] = {nullptr, nullptr};
  bool pf_cpu_pp_in_use[2] = {false, false};
  std::string dev_pci_bus_id;

  // Ping-pong VRAM & Host Prefill staging buffers (2 slots)
  size_t max_dma_slab_bytes = 0;
  size_t max_cpu_slab_bytes = 0;
  uint8_t* d_dma_pingpong[2] = {nullptr, nullptr};
  uint8_t* d_pf_cpu_pingpong[2] = {nullptr, nullptr};
  uint8_t* h_pf_cpu_stage[2] = {nullptr, nullptr};
  size_t h_pf_stage_alloc_bytes = 0;
  bool h_pf_stage_registered[2] = {false, false};
  bool h_pf_stage_cuda_host[2] = {false, false};

  // Activation Workspace
  int max_batch = kPrefillChunkSize;
  int max_q_dim = 0;
  int max_kv_dim = 0;
  int max_n_ff = 0;
  int max_n_cpu = 0;
  int32_t* d_vision_block_id = nullptr;
  std::vector<int32_t> h_vision_block_id;

  float* d_x = nullptr;
  float* d_x_norm = nullptr;
  float* d_q = nullptr;
  float* d_k_raw = nullptr;
  float* d_v_raw = nullptr;
  float* d_attn_gate = nullptr;
  float* d_attn_out = nullptr;
  float* d_proj_tmp = nullptr;
  float* d_gate_buf = nullptr;
  float* d_up_buf = nullptr;
  float* d_h_buf = nullptr;
  float* d_gate_router_act = nullptr;
  float* d_ffn_accum = nullptr;
  float* d_logits = nullptr;
  int32_t* d_argmax = nullptr;
  float* d_argmax_pval = nullptr;
  int32_t* d_argmax_pidx = nullptr;
  float* d_top20_s1_val = nullptr;
  int32_t* d_top20_s1_idx = nullptr;
  float* d_top20_val = nullptr;
  int32_t* d_top20_idx = nullptr;
  float* h_top20_val_pin = nullptr;
  int32_t* h_top20_idx_pin = nullptr;
  kern::gpu::GpuSpecSamplerState gpu_sampler{};
  bool last_logits_scaled = false;
  int32_t* d_positions = nullptr;
  int32_t* d_slots_swa = nullptr;
  int32_t* d_slots_glob = nullptr;
  uint32_t* d_tree_mask = nullptr;

  kern::gpu::FitqAct128* d_xq = nullptr;
  kern::gpu::FitqAct128* d_xq_ffn_in = nullptr;  // Preserves rotated FFN input across VRAM + DMA + Prefill-CPU slices!
  float* d_x_rot = nullptr;
  float* d_x_sum = nullptr;
  __half* d_x_rot_f16 = nullptr;
  __half* d_act_f16 = nullptr;  // Raw (unrotated) FP16 activation buffer for NVFP4/MXFP4/MXFP8 when !use_wmma_fp16
  size_t act_f16_cap_elems = 0;
  void* d_w_full_f16 = nullptr;
  size_t w_full_f16_bytes = 0;
  size_t q_attn_slab_bytes = 0;
  size_t gate_up_slab_bytes = 0;

  // Zero-Copy Mapped Pinned Host Memory for CPU AVX2 Co-Execution (written directly by SM shaders over full-duplex PCIe,
  // avoiding ALL `cudaMemcpyAsync(D2H)` Copy-Engine contention behind H2D weight DMAs!)
  float* h_x_pin = nullptr;
  float* d_x_pin_mapped = nullptr;
  kern::gpu::FitqAct128* h_xq_pin = nullptr;
  kern::gpu::FitqAct128* d_xq_pin_mapped = nullptr;
  volatile uint32_t* h_x_ready_flag = nullptr;
  volatile uint32_t* d_x_ready_flag = nullptr;
  uint32_t* d_x_done_cnt = nullptr;
  uint32_t x_ready_tag = 0;
  bool layer0_dma_prefetched = false;
  float* h_gate_act_pin = nullptr;
  float* d_gate_act_mapped = nullptr;
  float* h_y_cpu_mapped = nullptr;
  float* d_y_cpu_mapped = nullptr;
  std::vector<float> h_embd_stage;

  // Pinned staging + GPU VTQ/FITQ embedding dequant + Full-VRAM CUDA Graph cache:
  uint8_t* h_embd_raw_pin = nullptr;
  uint8_t* d_embd_raw_stage = nullptr;
  float* h_embd_stage_pin = nullptr;
  int32_t* h_argmax_pin = nullptr;
  DecodeStepMeta* h_step_meta_pin = nullptr;
  DecodeStepMeta* d_step_meta = nullptr;
  int32_t* h_positions_pin = nullptr;
  int h_positions_pin_cap = 0;
  int32_t* h_slots_swa_pin = nullptr;
  int32_t* h_slots_glob_pin = nullptr;
  uint32_t* h_tree_mask_pin = nullptr;
  bool cuda_graph_disabled = false;
  std::vector<DecodeGraphEntry> decode_graphs;

  int last_tree_m = 0;
  std::vector<int32_t> last_slots_swa;
  std::vector<int32_t> last_slots_glob;
  std::vector<int32_t> last_tree_tokens;

  struct BatchRunArgs {
    int n_seqs = 0;
    int max_seq_toks = 0;
    int max_prefix_len = 0;
    const kern::gpu::BatchSeqDesc* d_seqs_swa = nullptr;
    const kern::gpu::BatchSeqDesc* d_seqs_glob = nullptr;
    const kern::gpu::BatchSeqDesc* h_seqs_swa = nullptr;
    const kern::gpu::BatchSeqDesc* h_seqs_glob = nullptr;
    const int32_t* d_tok_seq_id = nullptr;
    const int32_t* d_bt_swa = nullptr;
    const int32_t* d_bt_glob = nullptr;
    int bt_stride = 0;
    bool xq_init_mu = false;
  };
  struct LastBatchRec {
    int slot_id = 0;
    int tok_offset = 0;
    int tok_count = 0;
    std::vector<int32_t> slots_swa;
    std::vector<int32_t> slots_glob;
    std::vector<int32_t> tokens;
  };
  kern::gpu::BatchSeqDesc* d_batch_seqs_swa = nullptr;
  kern::gpu::BatchSeqDesc* d_batch_seqs_glob = nullptr;
  int32_t* d_tok_seq_id = nullptr;
  int32_t* d_gather_rows = nullptr;
  int32_t* h_gather_rows_pin = nullptr;
  int32_t* d_batch_commit_src_swa = nullptr;
  int32_t* d_batch_commit_dst_swa = nullptr;
  int32_t* d_batch_commit_src_glob = nullptr;
  int32_t* d_batch_commit_dst_glob = nullptr;
  kern::gpu::BatchSeqDesc* h_batch_seqs_swa_pin = nullptr;
  kern::gpu::BatchSeqDesc* h_batch_seqs_glob_pin = nullptr;
  int32_t* h_tok_seq_id_pin = nullptr;
  int32_t* h_batch_commit_src_swa_pin = nullptr;
  int32_t* h_batch_commit_dst_swa_pin = nullptr;
  int32_t* h_batch_commit_src_glob_pin = nullptr;
  int32_t* h_batch_commit_dst_glob_pin = nullptr;
  std::vector<LastBatchRec> last_batch_recs;

  // Optional Multi-Layer Hidden-State Tap Capture (for DFlash Block-Diffusion Drafter)
  std::vector<int32_t> tap_layer_ids;
  uint16_t* d_tap_bf16 = nullptr;
  size_t d_tap_alloc_bytes = 0;
  PrefillTapCallback on_prefill_tap_chunk;
  SlotPrefillTapCallback on_slot_prefill_tap_chunk;
  int prefill_tap_min_pos = 0;
  std::vector<int> prefill_tap_min_pos_per_slot;

  int slot_prefill_tap_min_pos(int slot_id) const noexcept {
    if (slot_id >= 0 && static_cast<size_t>(slot_id) < prefill_tap_min_pos_per_slot.size()) {
      return prefill_tap_min_pos_per_slot[static_cast<size_t>(slot_id)];
    }
    return prefill_tap_min_pos;
  }

  std::unique_ptr<kern::cpu::CpuFfnPool> cpu_pool;

  bool pf_prof_enabled = false;
  bool dec_prof_enabled = false;
  double pf_prof_ms[15] = {};
  double dec_prof_ms[15] = {};
  int pf_prof_chunks = 0;
  int pf_prof_tokens = 0;
  int dec_prof_steps = 0;
  int dec_prof_last_m = 0;
  cudaEvent_t pf_ev0 = nullptr;
  cudaEvent_t pf_ev1 = nullptr;
  bool cur_prefill_imma4 = false;
  bool match_q4k_decode = false;
  bool stable_q4k_batch = false;
  bool prompt_rows = false;
  bool long_prompt = false;

  GgufEngineImpl(const ref::RawDenseWeights& rw, const plan::SplitPlan& sp, const EngineConfig& c,
                 StageSlice st = {})
      : spec(rw.spec), plan(sp), cfg(c), stage(st) {
    stage.l_begin = std::clamp(stage.l_begin, 0, spec.n_layer);
    stage.l_end = (stage.l_end < 0) ? spec.n_layer : std::clamp(stage.l_end, stage.l_begin, spec.n_layer);
    try {
      init(rw);
    } catch (...) {
      cleanup();
      throw;
    }
  }

  void init(const ref::RawDenseWeights& rw) {
    AXD_CU_CK(cudaSetDevice(cfg.device));
    char pci_buf[64] = {};
    if (cudaDeviceGetPCIBusId(pci_buf, static_cast<int>(sizeof(pci_buf)), cfg.device) == cudaSuccess) {
      dev_pci_bus_id = pci_buf;
    } else {
      (void)cudaGetLastError();
    }
    if (static_cast<int>(plan.layers.size()) != spec.n_layer) {
      vx::fail("HybridDenseEngine: split plan layer count {} != model n_layer {}",
               plan.layers.size(), spec.n_layer);
    }
    if (plan.attn_layers_in_vram < spec.n_layer ||
        plan.pinned_head_vram_bytes < (spec.bytes_head + spec.bytes_norms)) {
      vx::fail("HybridDenseEngine: insufficient VRAM to keep output head and all {} attention layers resident "
               "(attn_in_vram={}/{}, head_vram={} MiB < {} MiB). Try smaller --ctx, --drafter none, or higher compression.",
               spec.n_layer, plan.attn_layers_in_vram, spec.n_layer,
               plan.pinned_head_vram_bytes / (1024 * 1024),
               (spec.bytes_head + spec.bytes_norms) / (1024 * 1024));
    }
    unsigned int dev_flags = 0;
    if (cudaGetDeviceFlags(&dev_flags) == cudaSuccess && (dev_flags & cudaDeviceMapHost) == 0) {
      (void)cudaGetLastError();
    }

    if (cfg.kv_xq_bits != 0) {
      if (cfg.kv_xq_bits != 2 && cfg.kv_xq_bits != 3 && cfg.kv_xq_bits != 4) {
        vx::fail("HybridDenseEngine: --kv-mode xq{} unsupported (expected xq2, xq3, or xq4)", cfg.kv_xq_bits);
      }
      for (int l = stage.l_begin; l < stage.l_end; ++l) {
        const int hd = spec.layers[l].head_dim;
        if (hd != 128 && hd != 256 && hd != 512) {
          vx::fail("HybridDenseEngine: --kv-mode xq{} requires head_dim in {{128, 256, 512}} (layer {} has {})",
                   cfg.kv_xq_bits, l, hd);
        }
      }
      kv_xq_bits = cfg.kv_xq_bits;
      kv_fp4 = false;
      kv_int8 = false;
    } else if (cfg.kv_fp4) {
      for (int l = stage.l_begin; l < stage.l_end; ++l) {
        if ((spec.layers[l].head_dim % 32) != 0) {
          vx::fail("HybridDenseEngine: --kv-mode fp4 requires head_dim % 32 == 0 (layer {} has {})",
                   l, spec.layers[l].head_dim);
        }
      }
      kv_fp4 = true;
      kv_int8 = false;
    } else if (cfg.kv_int8_override >= 0) {
      kv_int8 = (cfg.kv_int8_override != 0);
    } else {
      kv_int8 = (!cfg.exact_fp32_fitq) && plan.opts.kv_fp8_or_q8;
    }
    max_slots = std::clamp(cfg.max_slots, 1, kMaxBatchSlots);
    slot_mu_frozen.assign(static_cast<size_t>(max_slots), 0u);
    stable_q4k_batch = max_slots > 1 && kv_int8 && !cfg.exact_fp32_fitq &&
        !spec.layers.empty() && kern::gpu::current_device_cc() == 70 &&
        plan.host_pinned_dma_bytes == 0 && plan.host_avx2_ram_bytes == 0 &&
        std::all_of(spec.layers.begin(), spec.layers.end(), [](const auto& layer) {
          return layer.eff_wq_type() == static_cast<uint32_t>(vx::GgmlType::Q4_K) &&
                 layer.head_dim == 128;
        });
    slot_seq_len.assign(static_cast<size_t>(max_slots), 0);
    slot_max_seq.assign(static_cast<size_t>(max_slots), 0);
    slot_tok_history.assign(static_cast<size_t>(max_slots), {});
    prefill_tap_min_pos_per_slot.assign(static_cast<size_t>(max_slots), 0);
    if (cfg.engram_adapter) {
      if (cfg.engram_adapter->hidden_size != spec.n_embd) {
        vx::fail("HybridDenseEngine: Engram adapter hidden_size {} != model n_embd {}",
                 cfg.engram_adapter->hidden_size, spec.n_embd);
      }
      engram_adapter = cfg.engram_adapter;
      engram_concat_dim = engram_adapter->concat_dim;
      engram_alpha = engram_adapter->alpha;
      has_engram_adapter = !engram_adapter->layers.empty();
    }
    use_paged_kv = (max_slots > 1) && (cfg.paged_kv_pool_tokens > 0 || plan.paged_kv_global_blocks > 0);

    if (green_ctx.init(cfg.device)) {
      compute_stream = green_ctx.compute_stream();
      dma_stream = green_ctx.aux_stream();
    } else {
      AXD_CU_CK(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking));
      AXD_CU_CK(cudaStreamCreateWithFlags(&dma_stream, cudaStreamNonBlocking));
    }
    AXD_CU_CK(cudaEventCreateWithFlags(&ev_x_ready, cudaEventDisableTiming));
    AXD_CU_CK(cudaEventCreateWithFlags(&ev_embd_raw_copied, cudaEventDisableTiming));
    for (int i = 0; i < 2; ++i) {
      AXD_CU_CK(cudaEventCreateWithFlags(&ev_dma_ready[i], cudaEventDisableTiming));
      AXD_CU_CK(cudaEventCreateWithFlags(&ev_dma_consumed[i], cudaEventDisableTiming));
      AXD_CU_CK(cudaEventCreateWithFlags(&ev_pf_cpu_ready[i], cudaEventDisableTiming));
      AXD_CU_CK(cudaEventCreateWithFlags(&ev_pf_cpu_consumed[i], cudaEventDisableTiming));
    }

    // Initialize NUMA-aware CPU worker pool FIRST so we know the exact memory-controller NUMA stripes!
    bool any_cpu_slice = false;
    for (int l = stage.l_begin; l < stage.l_end; ++l) {
      if (plan.layers[l].cpu_neurons() > 0) {
        any_cpu_slice = true;
        break;
      }
    }
    if (any_cpu_slice) {
      // Pass `cfg.cpu_threads` (0 = auto DRAM-local cores for M<=2 + ALL physical cores for M>=3 on multi-die Threadripper!)
      cpu_pool = std::make_unique<kern::cpu::CpuFfnPool>(cfg.cpu_threads, plan.hw.active_numa_nodes, cfg.exact_fp32_fitq);
    }
    const int num_stripes = cpu_pool ? std::max(1, cpu_pool->num_stripes()) : 1;

    // Detect the physical NUMA memory die attached to the GPU's PCIe Root Complex
    // (e.g., on Threadripper X399, PCIe Bus >= 0x40 attaches directly to Die 2 / NUMA Node 2).
    int pci_bus_id = 0;
    (void)cudaDeviceGetAttribute(&pci_bus_id, cudaDevAttrPciBusId, cfg.device);
    int gpu_numa_node = -1;
    if (!plan.hw.active_numa_nodes.empty()) {
      if (pci_bus_id >= 0x40 &&
          std::find(plan.hw.active_numa_nodes.begin(), plan.hw.active_numa_nodes.end(), 2) !=
              plan.hw.active_numa_nodes.end()) {
        gpu_numa_node = 2;
      } else {
        gpu_numa_node = plan.hw.active_numa_nodes[0];
      }
    }

    if (const char* pfe = std::getenv("AXD_PROFILE_PREFILL"); pfe && pfe[0] == '1') {
      pf_prof_enabled = true;
    } else if (const char* pfe2 = std::getenv("VXD_PROFILE_PREFILL"); pfe2 && pfe2[0] == '1') {
      pf_prof_enabled = true;
    }
    if (pf_prof_enabled) {
      AXD_CU_CK(cudaEventCreate(&pf_ev0));
      AXD_CU_CK(cudaEventCreate(&pf_ev1));
    }
    if (const char* dpe = std::getenv("AXD_PROFILE_DECODE"); dpe && dpe[0] == '1') {
      dec_prof_enabled = true;
    } else if (const char* dpe2 = std::getenv("VXD_PROFILE_DECODE"); dpe2 && dpe2[0] == '1') {
      dec_prof_enabled = true;
    }
    if (dec_prof_enabled) {
      cuda_graph_disabled = true;
      if (!pf_ev0) AXD_CU_CK(cudaEventCreate(&pf_ev0));
      if (!pf_ev1) AXD_CU_CK(cudaEventCreate(&pf_ev1));
    }
    int env_max_batch_cap = 0;
    const char* mb_env = std::getenv("AXD_MAX_BATCH");
    if (!mb_env || !*mb_env) mb_env = std::getenv("BXD_MAX_BATCH");
    if (!mb_env || !*mb_env) mb_env = std::getenv("VXD_MAX_BATCH");
    if (mb_env && *mb_env) {
      char* endp = nullptr;
      const long parsed = std::strtol(mb_env, &endp, 10);
      if (endp != mb_env && (*endp == '\0' || std::isspace(static_cast<unsigned char>(*endp))) && parsed > 0) {
        const int clamped = static_cast<int>(std::clamp<long>(parsed, 256l, 4096l));
        env_max_batch_cap = std::max(256, (clamped / 64) * 64);
        if (env_max_batch_cap < max_batch) {
          max_batch = env_max_batch_cap;
        }
      }
    }
    const int ctx_promo_lim = std::max(kPrefillChunkSize, ((cfg.max_context + 63) / 64) * 64);
    const int default_promo_max = plan.hw.is_wddm ? 1024 : 4096;
    const int promo_cap = (env_max_batch_cap > 0) ? env_max_batch_cap : std::min(default_promo_max, ctx_promo_lim);
    if (promo_cap > kPrefillChunkSize && plan.host_pinned_dma_bytes == 0 && plan.host_avx2_ram_bytes == 0) {
      const uint64_t plan_reserved = plan.drafter_vram_bytes + plan.opts.vision_vram_bytes;
      const uint64_t extra_reserved = (cfg.reserved_vram_after_engine > plan_reserved)
                                          ? (cfg.reserved_vram_after_engine - plan_reserved)
                                          : 0ull;
      const uint64_t raw_spare = (plan.usable_vram_budget > plan.total_vram_used_bytes)
                                     ? (plan.usable_vram_budget - plan.total_vram_used_bytes)
                                     : 0ull;
      const uint64_t spare_vram = (raw_spare > extra_reserved) ? (raw_spare - extra_reserved) : 0ull;
      uint64_t swa_kv_row_bytes = 0;
      uint64_t promo_max_q = static_cast<uint64_t>(spec.n_embd);
      uint64_t promo_max_kv = static_cast<uint64_t>(spec.n_embd);
      uint64_t promo_max_ff = static_cast<uint64_t>(spec.n_embd);
      for (int l = stage.l_begin; l < stage.l_end; ++l) {
        const auto& ls = spec.layers[l];
        promo_max_q = std::max<uint64_t>(promo_max_q, static_cast<uint64_t>(ls.q_dim()));
        promo_max_kv = std::max<uint64_t>(promo_max_kv, static_cast<uint64_t>(ls.kv_dim()));
        promo_max_ff = std::max<uint64_t>(promo_max_ff, static_cast<uint64_t>(ls.n_ff));
        if (!use_paged_kv && ls.is_sliding) {
          swa_kv_row_bytes +=
              (kv_xq_bits > 0)
                  ? (static_cast<uint64_t>(ls.n_head_kv * (ls.head_dim / 128)) *
                     static_cast<uint64_t>(kern::gpu::xq_kv2_k_bytes_per_head(kv_xq_bits) +
                                           kern::gpu::xq_kv2_v_bytes_per_head(kv_xq_bits)))
                  : (kv_fp4 ? (static_cast<uint64_t>(ls.kv_dim() >> 1) * 2ull + static_cast<uint64_t>(ls.kv_dim() >> 5) * 4ull)
                            : (kv_int8 ? (static_cast<uint64_t>(ls.kv_dim()) * 2ull + static_cast<uint64_t>(ls.n_head_kv) * 4ull)
                                       : (static_cast<uint64_t>(ls.kv_dim()) * 4ull)));
        }
      }
      const uint64_t engram_act_row_bytes =
          (has_engram_adapter && engram_concat_dim > 0)
              ? (static_cast<uint64_t>(engram_concat_dim) * sizeof(float) + sizeof(uint8_t))
              : 0ull;
      const uint64_t tap_row_bytes =
          (plan.drafter_vram_bytes > 0 || cfg.reserved_vram_after_engine > 0)
              ? (8ull * static_cast<uint64_t>(spec.n_embd) * sizeof(uint16_t))
              : 0ull;
      const uint64_t act_row_bytes =
          (4ull * static_cast<uint64_t>(spec.n_embd) + 2ull * promo_max_q + 2ull * promo_max_kv + 2ull * promo_max_ff) *
              sizeof(float) +
          std::max<uint64_t>(promo_max_ff, promo_max_q) * 3ull + tap_row_bytes;
      auto fits_promo = [&](int cand, uint64_t base_guard) {
        const uint64_t extra_toks = (cand > kPrefillChunkSize) ? static_cast<uint64_t>(cand - kPrefillChunkSize) : 0ull;
        const uint64_t extra_swa =
            extra_toks * (swa_kv_row_bytes * static_cast<uint64_t>(max_slots) + engram_act_row_bytes);
        const uint64_t extra_act = extra_toks * act_row_bytes + (384ull << 20);
        return spare_vram > (std::max(base_guard, extra_act) + extra_swa);
      };
      if (fits_promo(std::min(4096, promo_cap), 1700ull * 1024 * 1024)) {
        max_batch = std::min(4096, promo_cap);
      } else if (fits_promo(std::min(2048, promo_cap), 1200ull * 1024 * 1024)) {
        max_batch = std::min(2048, promo_cap);
      } else if (fits_promo(std::min(1024, promo_cap), 580ull * 1024 * 1024)) {
        max_batch = std::min(1024, promo_cap);
      }
    }
    stats.max_batch = max_batch;

    auto align64 = [](size_t x) { return (x + 63ull) & ~size_t(63); };

    // Host RAM preflight BEFORE allocating `h_token_embd`, `h_ple_table`, and CPU offload stripes
    // so tight-RAM hosts warn cleanly (>85%) or fail with an actionable GiB breakdown instead of SIGKILL!
    embd_type = rw.token_embd.type;
    embd_rb = rw.token_embd.row_bytes();
    embd_scale2 = rw.token_embd.scale2;
    const size_t embd_total = static_cast<size_t>(spec.n_vocab) * embd_rb;
    const bool ple_present = (spec.ple_dim > 0 && rw.ple_table.ptr() != nullptr && rw.ple_model_proj.ptr() != nullptr);
    const size_t ple_tot_est = ple_present ? (static_cast<size_t>(spec.n_vocab) * rw.ple_table.row_bytes()) : 0u;
    uint64_t total_pf_cpu_bytes = 0;
    uint64_t total_comp_stripe_bytes = 0;
    for (int l = stage.l_begin; l < stage.l_end; ++l) {
      const auto& ls = spec.layers[l];
      const auto& lw = rw.layers[l];
      const auto& lp = plan.layers[l];
      const int n_cpu = lp.cpu_neurons();
      if (n_cpu <= 0) continue;
      const uint32_t fg_t = ls.has_ffn_gate ? lw.ffn_gate.type : 0;
      const uint32_t fu_t = lw.ffn_up.type;
      const uint32_t fd_t = lw.ffn_down.type;
      const uint32_t f_t = ls.has_ffn_gate ? fg_t : fu_t;
      const bool homog = ls.has_ffn_gate && (fg_t == fu_t) && (fu_t == fd_t) && !ls.has_ffn_bias;
      const bool gate_in_vram = lp.cpu_gate_in_vram && homog &&
                                vx::quant::fitq::is_fitq(static_cast<int>(f_t)) &&
                                (spec.n_embd % 128 == 0);
      const size_t rb_g = ls.has_ffn_gate ? lw.ffn_gate.row_bytes() : 0;
      const size_t rb_u = lw.ffn_up.row_bytes();
      const size_t rb_dc = vx::quant::row_bytes(fd_t, n_cpu);
      const size_t g_full = ls.has_ffn_gate ? (static_cast<size_t>(n_cpu) * rb_g) : 0;
      const size_t u_full = static_cast<size_t>(n_cpu) * rb_u;
      const size_t dn_full = static_cast<size_t>(spec.n_embd) * rb_dc;
      const bool pf_sp = homog && (!gate_in_vram) &&
                         vx::quant::fitq::is_fitq(static_cast<int>(f_t)) &&
                         (spec.n_embd % 128 == 0) && (n_cpu % 128 == 0);
      const size_t pf_tot = pf_sp
                                ? align64(align64(g_full + u_full) + dn_full)
                                : align64(align64(((gate_in_vram || !ls.has_ffn_gate) ? size_t(0) : align64(g_full)) +
                                                  u_full) +
                                          dn_full);
      total_pf_cpu_bytes += static_cast<uint64_t>(pf_tot + 64);
      for (int s = 0; s < num_stripes; ++s) {
        const int p1_len = (n_cpu * (s + 1)) / num_stripes - (n_cpu * s) / num_stripes;
        const int p2_len = (spec.n_embd * (s + 1)) / num_stripes - (spec.n_embd * s) / num_stripes;
        const size_t s_g = (!ls.has_ffn_gate || gate_in_vram) ? 0 : (static_cast<size_t>(p1_len) * rb_g);
        const size_t s_u = static_cast<size_t>(p1_len) * rb_u;
        const size_t s_d = static_cast<size_t>(p2_len) * rb_dc;
        const size_t s_dt = gate_in_vram ? (static_cast<size_t>(p1_len) * rb_u) : 0;
        const size_t off_u = align64(s_g);
        const size_t off_d = align64(off_u + s_u);
        const size_t off_dt = align64(off_d + s_d);
        total_comp_stripe_bytes += static_cast<uint64_t>(align64(off_dt + s_dt) + 64);
      }
    }
    {
      const auto rp_pre = vx::platform::ram_probe();
      const auto hm_pre = vx::platform::memory_info();
      const uint64_t avail_pre = (rp_pre.avail > 0) ? rp_pre.avail
                                                    : ((hm_pre.available > 0) ? hm_pre.available : plan.hw.host_ram_avail_bytes);
      const uint64_t embd_b = static_cast<uint64_t>(embd_total) + 64ull;
      const uint64_t ple_b = static_cast<uint64_t>(ple_tot_est);
      const uint64_t cpu_b = total_pf_cpu_bytes + total_comp_stripe_bytes;
      const uint64_t dma_b = plan.host_pinned_dma_bytes;
      const uint64_t planned_host_b = embd_b + ple_b + dma_b + cpu_b;
      const char* ign_pf = std::getenv("AXD_IGNORE_RAM_PREFLIGHT");
      const bool ignore_preflight = (ign_pf && *ign_pf && std::atoi(ign_pf) != 0);
      constexpr double kGiB = 1073741824.0;
      if (avail_pre > 0 && planned_host_b > 0) {
        const uint64_t os_cushion = (avail_pre > (512ull << 20)) ? (256ull << 20) : 0ull;
        if (!ignore_preflight && planned_host_b + os_cushion > avail_pre) {
          vx::fail(
              "HybridDenseEngine: planned host RAM allocation ({:.2f} GiB: token_embd={:.2f} GiB, "
              "ple_table={:.2f} GiB, pinned_dma={:.2f} GiB, cpu_offload={:.2f} GiB) exceeds available "
              "host RAM ({:.2f} GiB); reduce --ctx / --slots, use a smaller quantization, or free system memory "
              "(override with AXD_IGNORE_RAM_PREFLIGHT=1)",
              planned_host_b / kGiB, embd_b / kGiB, ple_b / kGiB, dma_b / kGiB, cpu_b / kGiB, avail_pre / kGiB);
        }
        if (planned_host_b * 100ull > avail_pre * 85ull) {
          std::fprintf(stderr,
                       "[WARN] HybridDenseEngine: planned host RAM allocation %.2f GiB / %.2f GiB available "
                       "(%.0f%%: token_embd=%.2f GiB, ple_table=%.2f GiB, pinned_dma=%.2f GiB, cpu_offload=%.2f GiB)\n",
                       planned_host_b / kGiB, avail_pre / kGiB,
                       (100.0 * static_cast<double>(planned_host_b)) / static_cast<double>(avail_pre),
                       embd_b / kGiB, ple_b / kGiB, dma_b / kGiB, cpu_b / kGiB);
        }
      }
    }

    // Host token embedding table copy (+ optional GPU NVFP4/Q8_0 zero-copy/VRAM view) + GPU output norm & head + optional Gemma 4 PLE
    h_token_embd.resize(embd_total + 64);
    std::memcpy(h_token_embd.data(), rw.token_embd.ptr(), embd_total);
    std::memset(h_token_embd.data() + embd_total, 0, 64);
    const bool embd_gpu_gather_fmt =
        (vx::quant::nvfp4::is_nvfp4(static_cast<int>(embd_type)) && (spec.n_embd % 64 == 0)) ||
        (embd_type == static_cast<uint32_t>(vx::GgmlType::Q8_0) && (spec.n_embd % 32 == 0) &&
         (embd_rb == static_cast<size_t>(spec.n_embd / 32) * 34u));
    if (embd_gpu_gather_fmt && embd_total > 0) {
      if (plan.hw.is_unified) {
        if (cudaHostRegister(h_token_embd.data(), h_token_embd.size(), cudaHostRegisterMapped) == cudaSuccess) {
          token_embd_host_registered = true;
          if (cudaHostGetDevicePointer(&d_token_embd_table, h_token_embd.data(), 0) != cudaSuccess) {
            (void)cudaGetLastError();
            d_token_embd_table = nullptr;
          }
        } else {
          (void)cudaGetLastError();
        }
      } else if (!plan.hw.is_wddm) {
        const uint64_t plan_reserved = plan.drafter_vram_bytes + plan.opts.vision_vram_bytes;
        const uint64_t extra_reserved = (cfg.reserved_vram_after_engine > plan_reserved)
                                            ? (cfg.reserved_vram_after_engine - plan_reserved)
                                            : 0ull;
        const uint64_t raw_spare = (plan.usable_vram_budget > plan.total_vram_used_bytes)
                                       ? (plan.usable_vram_budget - plan.total_vram_used_bytes)
                                       : 0ull;
        const uint64_t embd_spare = (raw_spare > extra_reserved) ? (raw_spare - extra_reserved) : 0ull;
        if (embd_spare > static_cast<uint64_t>(embd_total) + (4ull << 30)) {
          if (cudaMalloc(&d_token_embd_table, h_token_embd.size()) == cudaSuccess) {
            token_embd_device_alloc = true;
            AXD_CU_CK(cudaMemcpy(d_token_embd_table, h_token_embd.data(), h_token_embd.size(), cudaMemcpyHostToDevice));
          } else {
            (void)cudaGetLastError();
            d_token_embd_table = nullptr;
          }
        }
      }
    }

    bool allow_adapair_upload = (!cfg.force_wmma_fp16) &&
                                cfg.allow_imma &&
                                (plan.host_pinned_dma_bytes == 0) &&
                                (plan.host_avx2_ram_bytes == 0) &&
                                ((spec.n_embd % 128) == 0);
    if (allow_adapair_upload) {
      for (int l = stage.l_begin; l < stage.l_end; ++l) {
        const auto& ls = spec.layers[l];
        const auto& lw = rw.layers[l];
        const auto& lp = plan.layers[l];
        const uint32_t wv_t = (!ls.k_eq_v && lw.wv.ptr()) ? lw.wv.type : lw.wk.type;
        const uint32_t wgate_t = (ls.has_attn_gate && lw.wgate.ptr()) ? lw.wgate.type : lw.wq.type;
        const bool attn_h = (lw.wk.type == lw.wq.type) &&
                            (ls.k_eq_v || wv_t == lw.wq.type) &&
                            (!ls.has_attn_gate || wgate_t == lw.wq.type) &&
                            (lw.wo.type == lw.wq.type);
        const bool any_attn_vtq = is_vtq_type(lw.wq.type) || is_vtq_type(lw.wk.type) ||
                                  (!ls.k_eq_v && lw.wv.ptr() && is_vtq_type(lw.wv.type)) ||
                                  (ls.has_attn_gate && lw.wgate.ptr() && is_vtq_type(lw.wgate.type)) ||
                                  is_vtq_type(lw.wo.type);
        if (any_attn_vtq && (!attn_h || (ls.q_dim() % 128 != 0))) {
          allow_adapair_upload = false;
          break;
        }
        const bool ffn_hg = ls.has_ffn_gate && !ls.has_ffn_bias &&
                            (lw.ffn_gate.type == lw.ffn_up.type) &&
                            (lw.ffn_down.type == lw.ffn_gate.type);
        const bool any_ffn_vtq = (ls.has_ffn_gate && is_vtq_type(lw.ffn_gate.type)) ||
                                 is_vtq_type(lw.ffn_up.type) || is_vtq_type(lw.ffn_down.type);
        if (any_ffn_vtq && (!ffn_hg || (ls.n_ff % 128 != 0) || (lp.vram_neurons() != ls.n_ff))) {
          allow_adapair_upload = false;
          break;
        }
        if (ple_present && lw.ple_gate.ptr() && lw.ple_proj.ptr() &&
            is_vtq_type(lw.ple_proj.type) && (spec.ple_dim % 128 != 0)) {
          allow_adapair_upload = false;
          break;
        }
      }
    }
    allow_adapair_mode = allow_adapair_upload;
    auto note_xq_fp32_need = [&](uint32_t t, int nrows, bool is_sp) {
      if (vx::ggml_is_vxq2(t) || vx::ggml_is_atxq(t)) {
        if (!is_sp || (nrows & 7) != 0) need_xq_fp32_fallback = true;
      } else if (vx::ggml_is_txq(t)) {
        if (!is_sp || (nrows & 15) != 0) need_xq_fp32_fallback = true;
      }
    };
    if (stage.is_last) {
      d_output_norm = upload_fp32_vec(rw.output_norm);
      d_output_norm_bias = upload_fp32_vec(rw.output_norm_bias);
      head_type = rw.output_head.type;
      head_rb = rw.output_head.row_bytes();
      head_scale2 = rw.output_head.scale2;
      if (vx::ggml_is_xq_v22(head_type)) any_xq_v22 = true;
      else if (is_trellis128_type(head_type)) any_non_xq_trellis = true;
      d_output_head = upload_fitq_sp_matrix(
          head_type, rw.output_head.ptr(), spec.n_vocab, head_rb, spec.n_embd, head_is_sp, allow_adapair_upload);
      note_xq_fp32_need(head_type, spec.n_vocab, head_is_sp);
      if (vx::ggml_is_txq(head_type) && !rw.output_head.row_scales.empty()) {
        d_head_row_scales = upload_fp32_vec(rw.output_head.row_scales);
      }
    }

    has_ple = (spec.ple_dim > 0 && rw.ple_table.ptr() != nullptr && rw.ple_model_proj.ptr() != nullptr);
    if (has_ple) {
      ple_embd_type = rw.ple_table.type;
      ple_embd_rb = rw.ple_table.row_bytes();
      ple_embd_scale2 = rw.ple_table.scale2;
      const size_t ple_tot = static_cast<size_t>(spec.n_vocab) * ple_embd_rb;
      h_ple_table.resize(ple_tot);
      std::memcpy(h_ple_table.data(), rw.ple_table.ptr(), ple_tot);
      ple_model_proj_type = rw.ple_model_proj.type;
      ple_model_proj_rb = rw.ple_model_proj.row_bytes();
      ple_model_proj_scale2 = rw.ple_model_proj.scale2;
      d_ple_model_proj = upload_fitq_sp_matrix(
          ple_model_proj_type, rw.ple_model_proj.ptr(),
          spec.n_layer * spec.ple_dim, ple_model_proj_rb, spec.n_embd, ple_model_proj_is_sp, allow_adapair_upload);
      d_ple_proj_norm = upload_fp32_vec(rw.ple_proj_norm);
    }
    decode_split_S = spec::parse_decode_split_env();

    uniform_swa_win = 0;
    for (int l = stage.l_begin; l < stage.l_end; ++l) {
      if (spec.layers[l].is_sliding) {
        uniform_swa_win = std::max(uniform_swa_win, spec.layers[l].sliding_window);
      }
    }
    has_swa_layers = (uniform_swa_win > 0);
    uniform_swa_ring_cap = (uniform_swa_win > 0) ? (uniform_swa_win + max_batch) : 0;
    uniform_swa_slot_stride = (uniform_swa_ring_cap > 0) ? (uniform_swa_ring_cap + kMaxSpecWindow + 8) : 0;
    uniform_glob_slot_stride = cfg.max_context + kMaxSpecWindow + 8;
    if (use_paged_kv) {
      bt_stride = (cfg.max_context + kKvBlockSize - 1) / kKvBlockSize;
      const int req_glob = (cfg.paged_kv_pool_tokens > 0)
                               ? ((cfg.paged_kv_pool_tokens + kKvBlockSize - 1) / kKvBlockSize)
                               : plan.paged_kv_global_blocks;
      paged_glob_blocks = std::max(req_glob, max_slots * 2);
      paged_glob.init(paged_glob_blocks, max_slots);
      AXD_CU_CK(cudaMalloc(&d_block_tables_glob, static_cast<size_t>(max_slots) * bt_stride * sizeof(int32_t)));
      AXD_CU_CK(cudaMemset(d_block_tables_glob, 0xFF, static_cast<size_t>(max_slots) * bt_stride * sizeof(int32_t)));
      AXD_CU_CK(cudaMallocHost(&h_bt_glob_pin, static_cast<size_t>(max_slots) * bt_stride * sizeof(int32_t)));
      std::memset(h_bt_glob_pin, 0xFF, static_cast<size_t>(max_slots) * bt_stride * sizeof(int32_t));
      if (has_swa_layers) {
        const int req_swa = (plan.paged_kv_swa_blocks > 0)
                                ? plan.paged_kv_swa_blocks
                                : std::max(paged_glob_blocks,
                                           max_slots * ((uniform_swa_win + max_batch + kKvBlockSize - 1) / kKvBlockSize));
        paged_swa_blocks = std::max(req_swa, max_slots * 2);
        paged_swa.init(paged_swa_blocks, max_slots);
        AXD_CU_CK(cudaMalloc(&d_block_tables_swa, static_cast<size_t>(max_slots) * bt_stride * sizeof(int32_t)));
        AXD_CU_CK(cudaMemset(d_block_tables_swa, 0xFF, static_cast<size_t>(max_slots) * bt_stride * sizeof(int32_t)));
        AXD_CU_CK(cudaMallocHost(&h_bt_swa_pin, static_cast<size_t>(max_slots) * bt_stride * sizeof(int32_t)));
        std::memset(h_bt_swa_pin, 0xFF, static_cast<size_t>(max_slots) * bt_stride * sizeof(int32_t));
      }
      h_bt_stage.assign(static_cast<size_t>(bt_stride), -1);
    }

    layers.resize(spec.n_layer);

    // Scratch buffers if any layer enables VRAM-Gated GeGLU Sparse transposed W_down^T
    std::vector<float> down_f32_row;
    std::vector<float> down_T_f32;
    std::vector<uint8_t> down_T_fitq;
    const auto rp_live = vx::platform::ram_probe();
    const auto hm_live = vx::platform::memory_info();
    uint64_t avail_host_ram = (rp_live.avail > 0)
                                  ? rp_live.avail
                                  : ((plan.hw.host_ram_avail_bytes > 0) ? plan.hw.host_ram_avail_bytes : hm_live.available);
    if (hm_live.available > 0) avail_host_ram = std::min(avail_host_ram, hm_live.available);
    if (hm_live.commit_limit > 0) avail_host_ram = std::min(avail_host_ram, hm_live.commit_avail);
    // `hm_live` is queried AFTER `h_token_embd`, `h_ple_table`, and `d_output_head` are already allocated,
    // so only count REMAINING unallocated VRAM commit (`total_vram - head`) and host slabs + a safe commit cushion
    // (1.5 GiB on WDDM / 2 GiB on Linux), avoiding the double-counting that forced `i8_unpacked=0/60` on Gemma 4 31B!
    const uint64_t already_vram_bytes = stage.is_last ? plan.pinned_head_vram_bytes : 0ull;
    const uint64_t rem_vram_bytes = (plan.total_vram_used_bytes > already_vram_bytes)
                                        ? (plan.total_vram_used_bytes - already_vram_bytes)
                                        : 0ull;
    const uint64_t est_wddm_commit = plan.hw.is_wddm ? rem_vram_bytes : 0ull;
    const uint64_t host_guard_bytes = plan.hw.is_wddm ? (1536ull << 20) : (2048ull << 20);
    const uint64_t baseline_host_bytes = est_wddm_commit + plan.host_pinned_dma_bytes +
                                         total_pf_cpu_bytes + total_comp_stripe_bytes +
                                         host_guard_bytes;
    uint64_t unpack_i8_budget = (avail_host_ram > baseline_host_bytes)
                                    ? (avail_host_ram - baseline_host_bytes)
                                    : 0ull;
    bool any_unregistered_pf = false;

    for (int l = stage.l_begin; l < stage.l_end; ++l) {
      const auto& ls = spec.layers[l];
      const auto& lw = rw.layers[l];
      const auto& lp = plan.layers[l];
      auto& rt = layers[l];

      max_q_dim = std::max(max_q_dim, ls.q_dim());
      max_kv_dim = std::max(max_kv_dim, ls.kv_dim());
      max_n_ff = std::max(max_n_ff, ls.n_ff);

      rt.d_attn_norm = upload_fp32_vec(lw.attn_norm);
      rt.d_attn_norm_bias = upload_fp32_vec(lw.attn_norm_bias);
      rt.d_q_norm = upload_fp32_vec(lw.q_norm);
      rt.d_k_norm = upload_fp32_vec(lw.k_norm);
      rt.d_post_attn_norm = upload_fp32_vec(lw.post_attn_norm);
      rt.d_ffn_norm = upload_fp32_vec(lw.ffn_norm);
      rt.d_ffn_norm_bias = upload_fp32_vec(lw.ffn_norm_bias);
      rt.d_post_ffn_norm = upload_fp32_vec(lw.post_ffn_norm);
      if (lw.has_layer_scalar) {
        rt.d_layer_scalar = upload_fp32_vec({lw.layer_scalar});
      }
      rt.d_bq = upload_fp32_vec(lw.bq);
      rt.d_bk = upload_fp32_vec(lw.bk);
      rt.d_bv = upload_fp32_vec(lw.bv);
      rt.d_bo = upload_fp32_vec(lw.bo);
      rt.d_b_ffn_gate = upload_fp32_vec(lw.b_ffn_gate);
      rt.d_b_ffn_up = upload_fp32_vec(lw.b_ffn_up);
      rt.d_b_ffn_down = upload_fp32_vec(lw.b_ffn_down);
      rt.h_b_ffn_gate = lw.b_ffn_gate;
      rt.h_b_ffn_up = lw.b_ffn_up;

      const bool use_layer_rf = model::layer_uses_rope_freqs(spec, ls) && !rw.rope_freqs.empty();
      if ((ls.needs_custom_rope_table() || use_layer_rf) && ls.rope_dim > 0 && ls.rope_base > 0.0f) {
        const std::span<const float> rf_span =
            use_layer_rf ? std::span<const float>(rw.rope_freqs) : std::span<const float>{};
        std::vector<float> inv_s;
        model::compute_rope_inv_freq(ls, 1, inv_s, rt.rope_mscale_short, rf_span);
        rt.d_rope_inv_freq_short = upload_fp32_vec(inv_s);
        if (!use_layer_rf && ls.rope_scaling_kind == model::RopeScalingKind::LongRoPE && !ls.rope_long_factor.empty()) {
          std::vector<float> inv_l;
          model::compute_rope_inv_freq(ls, ls.rope_llama3_orig_ctx + 1, inv_l, rt.rope_mscale_long);
          rt.d_rope_inv_freq_long = upload_fp32_vec(inv_l);
          has_long_rope = true;
        } else {
          rt.rope_mscale_long = rt.rope_mscale_short;
        }
      }

      rt.wq_type = lw.wq.type;
      rt.wk_type = lw.wk.type;
      rt.wv_type = (!ls.k_eq_v && lw.wv.ptr()) ? lw.wv.type : lw.wk.type;
      rt.wgate_type = (ls.has_attn_gate && lw.wgate.ptr()) ? lw.wgate.type : lw.wq.type;
      rt.wo_type = lw.wo.type;
      rt.rb_wq = lw.wq.row_bytes();
      rt.rb_wk = lw.wk.row_bytes();
      rt.rb_wv = (!ls.k_eq_v && lw.wv.ptr()) ? lw.wv.row_bytes() : 0;
      rt.rb_wgate = (ls.has_attn_gate && lw.wgate.ptr()) ? lw.wgate.row_bytes() : 0;
      rt.rb_wo_in = lw.wo.row_bytes();
      // Decouple `wo_type` from `attn_homog`: `d_wo` is uploaded & dispatched independently, unlocking
      // 144-group engine-fused mixed precision (`{QKV}`, `{Wo}`, `{Gate+Up}`, `{Down}`) with 0 extra launches!
      rt.attn_homog = (rt.wq_type == rt.wk_type) &&
                      (ls.k_eq_v || rt.wv_type == rt.wq_type) &&
                      (!ls.has_attn_gate || rt.wgate_type == rt.wq_type);
      rt.wq_scale2 = lw.wq.scale2;
      rt.wk_scale2 = lw.wk.scale2;
      rt.wv_scale2 = (!ls.k_eq_v && lw.wv.ptr()) ? lw.wv.scale2 : 1.0f;
      rt.wgate_scale2 = (ls.has_attn_gate && lw.wgate.ptr()) ? lw.wgate.scale2 : 1.0f;
      rt.wo_scale2 = lw.wo.scale2;
      rt.attn_type = rt.wq_type;
      rt.rb_qkv_in = rt.rb_wq;
      if (vx::ggml_is_xq_v22(rt.wq_type) ||
          vx::ggml_is_xq_v22(rt.wk_type) ||
          vx::ggml_is_xq_v22(rt.wv_type) ||
          vx::ggml_is_xq_v22(rt.wgate_type) ||
          vx::ggml_is_xq_v22(rt.wo_type)) {
        any_xq_v22 = true;
      }
      if ((is_trellis128_type(rt.wq_type) && !vx::ggml_is_xq_v22(rt.wq_type)) ||
          (is_trellis128_type(rt.wk_type) && !vx::ggml_is_xq_v22(rt.wk_type)) ||
          (is_trellis128_type(rt.wv_type) && !vx::ggml_is_xq_v22(rt.wv_type)) ||
          (is_trellis128_type(rt.wgate_type) && !vx::ggml_is_xq_v22(rt.wgate_type)) ||
          (is_trellis128_type(rt.wo_type) && !vx::ggml_is_xq_v22(rt.wo_type))) {
        any_non_xq_trellis = true;
      }
      if (rt.attn_homog) {
        std::vector<std::pair<const uint8_t*, int>> qkvg_segs;
        std::vector<float> qkvg_rs;
        const bool is_txq_attn = vx::ggml_is_txq(rt.attn_type);
        int si_sc = 0;
        qkvg_segs.emplace_back(lw.wq.ptr(), ls.q_dim());
        rt.qkvg_scale2[si_sc++] = lw.wq.scale2;
        if (is_txq_attn) qkvg_rs.insert(qkvg_rs.end(), lw.wq.row_scales.begin(), lw.wq.row_scales.end());
        qkvg_segs.emplace_back(lw.wk.ptr(), ls.kv_dim());
        rt.qkvg_scale2[si_sc++] = lw.wk.scale2;
        if (is_txq_attn) qkvg_rs.insert(qkvg_rs.end(), lw.wk.row_scales.begin(), lw.wk.row_scales.end());
        if (!ls.k_eq_v) {
          qkvg_segs.emplace_back(lw.wv.ptr(), ls.kv_dim());
          rt.qkvg_scale2[si_sc++] = lw.wv.scale2;
          if (is_txq_attn) qkvg_rs.insert(qkvg_rs.end(), lw.wv.row_scales.begin(), lw.wv.row_scales.end());
        }
        if (ls.has_attn_gate && lw.wgate.ptr()) {
          qkvg_segs.emplace_back(lw.wgate.ptr(), ls.q_dim());
          rt.qkvg_scale2[si_sc++] = lw.wgate.scale2;
          if (is_txq_attn) qkvg_rs.insert(qkvg_rs.end(), lw.wgate.row_scales.begin(), lw.wgate.row_scales.end());
        }
        rt.qkvg_rows = 0;
        for (const auto& sg : qkvg_segs) rt.qkvg_rows += sg.second;
        rt.d_qkvg = upload_fitq_sp_concat(rt.attn_type, qkvg_segs, rt.rb_qkv_in, spec.n_embd, rt.qkvg_is_sp, allow_adapair_upload);
        note_xq_fp32_need(rt.attn_type, rt.qkvg_rows, rt.qkvg_is_sp);
        if (is_txq_attn && !qkvg_rs.empty()) rt.d_qkvg_row_scales = upload_fp32_vec(qkvg_rs);
      } else {
        rt.qkvg_rows = ls.q_dim() + ls.kv_dim() + (ls.k_eq_v ? 0 : ls.kv_dim()) + (ls.has_attn_gate ? ls.q_dim() : 0);
        rt.d_wq = upload_raw_rows(lw.wq.ptr(), static_cast<size_t>(ls.q_dim()) * rt.rb_wq);
        note_xq_fp32_need(rt.wq_type, ls.q_dim(), false);
        if (vx::ggml_is_txq(rt.wq_type)) rt.d_wq_row_scales = upload_fp32_vec(lw.wq.row_scales);
        rt.d_wk = upload_raw_rows(lw.wk.ptr(), static_cast<size_t>(ls.kv_dim()) * rt.rb_wk);
        note_xq_fp32_need(rt.wk_type, ls.kv_dim(), false);
        if (vx::ggml_is_txq(rt.wk_type)) rt.d_wk_row_scales = upload_fp32_vec(lw.wk.row_scales);
        if (!ls.k_eq_v && lw.wv.ptr()) {
          rt.d_wv = upload_raw_rows(lw.wv.ptr(), static_cast<size_t>(ls.kv_dim()) * rt.rb_wv);
          note_xq_fp32_need(rt.wv_type, ls.kv_dim(), false);
          if (vx::ggml_is_txq(rt.wv_type)) rt.d_wv_row_scales = upload_fp32_vec(lw.wv.row_scales);
        }
        if (ls.has_attn_gate && lw.wgate.ptr()) {
          rt.d_wgate = upload_raw_rows(lw.wgate.ptr(), static_cast<size_t>(ls.q_dim()) * rt.rb_wgate);
          note_xq_fp32_need(rt.wgate_type, ls.q_dim(), false);
          if (vx::ggml_is_txq(rt.wgate_type)) rt.d_wgate_row_scales = upload_fp32_vec(lw.wgate.row_scales);
        }
      }
      rt.d_wo = upload_fitq_sp_matrix(rt.wo_type, lw.wo.ptr(), spec.n_embd, rt.rb_wo_in, ls.q_dim(), rt.wo_is_sp, allow_adapair_upload);
      note_xq_fp32_need(rt.wo_type, spec.n_embd, rt.wo_is_sp);
      if (vx::ggml_is_txq(rt.wo_type) && !lw.wo.row_scales.empty()) {
        rt.d_wo_row_scales = upload_fp32_vec(lw.wo.row_scales);
      }

      // Allocate `max(sliding_window) + max_batch` slots in a unified SWA ring across all sliding layers
      // so prefill_slot, prefill_batch, evaluate_batch, and commit_batch_paths share identical per-slot KV layout
      // even on models with non-uniform SWA windows (each layer still masks attention to its own `ls.sliding_window`).
      rt.swa_ring_cap = ls.is_sliding ? uniform_swa_ring_cap : 0;
      rt.kv_cap_tokens = ls.is_sliding ? uniform_swa_slot_stride : uniform_glob_slot_stride;
      const size_t total_kv_rows =
          use_paged_kv
              ? (static_cast<size_t>(ls.is_sliding ? paged_swa_blocks : paged_glob_blocks) * kKvBlockSize +
                 static_cast<size_t>(max_slots) * kMaxSpecWindow)
              : (static_cast<size_t>(rt.kv_cap_tokens) * static_cast<size_t>(max_slots));
      if (kv_xq_bits > 0) {
        const size_t n_sub_kv = static_cast<size_t>(ls.n_head_kv) * static_cast<size_t>(ls.head_dim / 128);
        const size_t code_b = static_cast<size_t>(kern::gpu::xq_kv2_code_bytes_128(kv_xq_bits));
        const size_t kc_bytes = total_kv_rows * n_sub_kv * code_b;
        const size_t kq_bytes = total_kv_rows * n_sub_kv * 5ull * sizeof(uint32_t);
        const size_t vu_bytes = total_kv_rows * n_sub_kv * sizeof(uint16_t);
        const size_t mu_bytes =
            static_cast<size_t>(max_slots) * n_sub_kv * 128ull * sizeof(float);
        AXD_CU_CK(cudaMalloc(&rt.d_k_cache, kc_bytes));
        AXD_CU_CK(cudaMalloc(&rt.d_v_cache, kc_bytes));
        AXD_CU_CK(cudaMalloc(&rt.d_k_qjl5, kq_bytes));
        AXD_CU_CK(cudaMalloc(&rt.d_v_unit, vu_bytes));
        AXD_CU_CK(cudaMalloc(&rt.d_xq_kv_mu_k, mu_bytes));
        AXD_CU_CK(cudaMalloc(&rt.d_xq_kv_mu_v, mu_bytes));
        AXD_CU_CK(cudaMemset(rt.d_k_cache, 0, kc_bytes));
        AXD_CU_CK(cudaMemset(rt.d_v_cache, 0, kc_bytes));
        AXD_CU_CK(cudaMemset(rt.d_k_qjl5, 0, kq_bytes));
        AXD_CU_CK(cudaMemset(rt.d_v_unit, 0, vu_bytes));
        AXD_CU_CK(cudaMemset(rt.d_xq_kv_mu_k, 0, mu_bytes));
        AXD_CU_CK(cudaMemset(rt.d_xq_kv_mu_v, 0, mu_bytes));
      } else if (kv_fp4) {
        const size_t kv_bytes = total_kv_rows * static_cast<size_t>(ls.kv_dim() >> 1);
        const size_t sc_bytes = total_kv_rows * static_cast<size_t>(ls.kv_dim() >> 5) * sizeof(__half);
        AXD_CU_CK(cudaMalloc(&rt.d_k_cache, kv_bytes));
        AXD_CU_CK(cudaMalloc(&rt.d_v_cache, kv_bytes));
        AXD_CU_CK(cudaMalloc(&rt.d_k_scale, sc_bytes));
        AXD_CU_CK(cudaMalloc(&rt.d_v_scale, sc_bytes));
        AXD_CU_CK(cudaMemset(rt.d_k_cache, 0, kv_bytes));
        AXD_CU_CK(cudaMemset(rt.d_v_cache, 0, kv_bytes));
        AXD_CU_CK(cudaMemset(rt.d_k_scale, 0, sc_bytes));
        AXD_CU_CK(cudaMemset(rt.d_v_scale, 0, sc_bytes));
      } else if (kv_int8) {
        const size_t kv_bytes = total_kv_rows * ls.kv_dim() * sizeof(int8_t);
        const size_t sc_bytes = total_kv_rows * ls.n_head_kv * sizeof(__half);
        AXD_CU_CK(cudaMalloc(&rt.d_k_cache, kv_bytes));
        AXD_CU_CK(cudaMalloc(&rt.d_v_cache, kv_bytes));
        AXD_CU_CK(cudaMalloc(&rt.d_k_scale, sc_bytes));
        AXD_CU_CK(cudaMalloc(&rt.d_v_scale, sc_bytes));
        AXD_CU_CK(cudaMemset(rt.d_k_cache, 0, kv_bytes));
        AXD_CU_CK(cudaMemset(rt.d_v_cache, 0, kv_bytes));
        AXD_CU_CK(cudaMemset(rt.d_k_scale, 0, sc_bytes));
        AXD_CU_CK(cudaMemset(rt.d_v_scale, 0, sc_bytes));
      } else {
        const size_t kv_bytes = total_kv_rows * ls.kv_dim() * sizeof(__half);
        AXD_CU_CK(cudaMalloc(&rt.d_k_cache, kv_bytes));
        AXD_CU_CK(cudaMalloc(&rt.d_v_cache, kv_bytes));
        AXD_CU_CK(cudaMemset(rt.d_k_cache, 0, kv_bytes));
        AXD_CU_CK(cudaMemset(rt.d_v_cache, 0, kv_bytes));
      }

      if (has_ple && lw.ple_gate.ptr() && lw.ple_proj.ptr()) {
        rt.ple_gate_type = lw.ple_gate.type;
        rt.rb_ple_gate = lw.ple_gate.row_bytes();
        rt.ple_gate_scale2 = lw.ple_gate.scale2;
        rt.d_ple_gate = upload_fitq_sp_matrix(
            rt.ple_gate_type, lw.ple_gate.ptr(), spec.ple_dim, rt.rb_ple_gate, spec.n_embd, rt.ple_gate_is_sp, allow_adapair_upload);
        rt.ple_proj_type = lw.ple_proj.type;
        rt.rb_ple_proj = lw.ple_proj.row_bytes();
        rt.ple_proj_scale2 = lw.ple_proj.scale2;
        rt.d_ple_proj = upload_fitq_sp_matrix(
            rt.ple_proj_type, lw.ple_proj.ptr(), spec.n_embd, rt.rb_ple_proj, spec.ple_dim, rt.ple_proj_is_sp, allow_adapair_upload);
        rt.d_ple_post_norm = upload_fp32_vec(lw.ple_post_norm);
      }

      // 3-Way Contiguous Repacking of FFN (`[0, n_vram)`, `[n_vram, n_vram+n_dma)`, `[n_vram+n_dma, n_ff)`)
      rt.ffn_gate_type = ls.has_ffn_gate ? lw.ffn_gate.type : 0;
      rt.ffn_up_type = lw.ffn_up.type;
      rt.ffn_down_type = lw.ffn_down.type;
      rt.gate_scale2 = ls.has_ffn_gate ? lw.ffn_gate.scale2 : 1.0f;
      rt.up_scale2 = lw.ffn_up.scale2;
      rt.down_scale2 = lw.ffn_down.scale2;
      rt.ffn_type = ls.has_ffn_gate ? lw.ffn_gate.type : lw.ffn_up.type;
      if (vx::ggml_is_xq_v22(rt.ffn_gate_type) ||
          vx::ggml_is_xq_v22(rt.ffn_up_type) ||
          vx::ggml_is_xq_v22(rt.ffn_down_type)) {
        any_xq_v22 = true;
      }
      if ((is_trellis128_type(rt.ffn_gate_type) && !vx::ggml_is_xq_v22(rt.ffn_gate_type)) ||
          (is_trellis128_type(rt.ffn_up_type) && !vx::ggml_is_xq_v22(rt.ffn_up_type)) ||
          (is_trellis128_type(rt.ffn_down_type) && !vx::ggml_is_xq_v22(rt.ffn_down_type))) {
        any_non_xq_trellis = true;
      }
      // Decouple `ffn_down_type` from `ffn_homog_gated` on fully VRAM-resident layers (144-group engine-fused mixed precision!).
      rt.ffn_homog_gated = ls.has_ffn_gate &&
                           (rt.ffn_gate_type == rt.ffn_up_type) &&
                           ((rt.ffn_up_type == rt.ffn_down_type) || (lp.dma_neurons() == 0 && lp.cpu_neurons() == 0)) &&
                           !ls.has_ffn_bias;
      rt.n_vram = lp.vram_neurons();
      rt.n_dma = lp.dma_neurons();
      rt.n_cpu = lp.cpu_neurons();
      max_n_cpu = std::max(max_n_cpu, rt.n_cpu);
      if (rt.n_vram + rt.n_dma + rt.n_cpu != ls.n_ff) {
        vx::fail("HybridDenseEngine: layer {} FFN slice mismatch ({} + {} + {} != {})",
                 l, rt.n_vram, rt.n_dma, rt.n_cpu, ls.n_ff);
      }
      rt.rb_gate = ls.has_ffn_gate ? lw.ffn_gate.row_bytes() : 0;
      rt.rb_up = lw.ffn_up.row_bytes();
      rt.rb_gu = rt.rb_up;
      const size_t full_down_rb = lw.ffn_down.row_bytes();

      // 1) Static VRAM Slice (concatenated `[gate; up]` in FITQ-SP when homogeneous gated, else separate matrices)
      if (rt.n_vram > 0) {
        rt.rb_down_vram = vx::quant::row_bytes(rt.ffn_down_type, rt.n_vram);
        if (rt.ffn_homog_gated) {
          const std::pair<const uint8_t*, int> gu_segs[2] = {
              {lw.ffn_gate.ptr(), rt.n_vram},
              {lw.ffn_up.ptr(), rt.n_vram},
          };
          rt.d_gate_up_vram = upload_fitq_sp_concat(
              rt.ffn_type, std::span<const std::pair<const uint8_t*, int>>(gu_segs, 2),
              rt.rb_gu, spec.n_embd, rt.gu_vram_is_sp, allow_adapair_upload);
          note_xq_fp32_need(rt.ffn_type, 2 * rt.n_vram, rt.gu_vram_is_sp);
          if (vx::ggml_is_txq(rt.ffn_type) &&
              static_cast<int>(lw.ffn_gate.row_scales.size()) >= rt.n_vram &&
              static_cast<int>(lw.ffn_up.row_scales.size()) >= rt.n_vram) {
            std::vector<float> gu_rs;
            gu_rs.reserve(static_cast<size_t>(2 * rt.n_vram));
            gu_rs.insert(gu_rs.end(), lw.ffn_gate.row_scales.begin(), lw.ffn_gate.row_scales.begin() + rt.n_vram);
            gu_rs.insert(gu_rs.end(), lw.ffn_up.row_scales.begin(), lw.ffn_up.row_scales.begin() + rt.n_vram);
            rt.d_gu_vram_row_scales = upload_fp32_vec(gu_rs);
          }
        } else {
          if (ls.has_ffn_gate) {
            rt.d_gate_vram = upload_raw_rows(lw.ffn_gate.ptr(), static_cast<size_t>(rt.n_vram) * rt.rb_gate);
            note_xq_fp32_need(rt.ffn_gate_type, rt.n_vram, false);
            if (vx::ggml_is_txq(rt.ffn_gate_type) && static_cast<int>(lw.ffn_gate.row_scales.size()) >= rt.n_vram) {
              std::vector<float> grs(lw.ffn_gate.row_scales.begin(), lw.ffn_gate.row_scales.begin() + rt.n_vram);
              rt.d_gate_vram_row_scales = upload_fp32_vec(grs);
            }
          }
          rt.d_up_vram = upload_raw_rows(lw.ffn_up.ptr(), static_cast<size_t>(rt.n_vram) * rt.rb_up);
          note_xq_fp32_need(rt.ffn_up_type, rt.n_vram, false);
          if (vx::ggml_is_txq(rt.ffn_up_type) && static_cast<int>(lw.ffn_up.row_scales.size()) >= rt.n_vram) {
            std::vector<float> urs(lw.ffn_up.row_scales.begin(), lw.ffn_up.row_scales.begin() + rt.n_vram);
            rt.d_up_vram_row_scales = upload_fp32_vec(urs);
          }
          rt.gu_vram_is_sp = false;
        }
        std::vector<uint8_t> down_tmp(static_cast<size_t>(spec.n_embd) * rt.rb_down_vram);
        copy_col_slice(rt.ffn_down_type, lw.ffn_down.ptr(), full_down_rb, 0,
                       down_tmp.data(), rt.rb_down_vram, spec.n_embd);
        rt.d_down_vram = upload_fitq_sp_matrix(
            rt.ffn_down_type, down_tmp.data(), spec.n_embd, rt.rb_down_vram, rt.n_vram, rt.down_vram_is_sp, allow_adapair_upload);
        note_xq_fp32_need(rt.ffn_down_type, spec.n_embd, rt.down_vram_is_sp);
        if (vx::ggml_is_txq(rt.ffn_down_type) && !lw.ffn_down.row_scales.empty()) {
          rt.d_down_vram_row_scales = upload_fp32_vec(lw.ffn_down.row_scales);
        }
      }
      if (rt.n_dma > 0 || rt.n_cpu > 0) {
        any_offload_slice = true;
        any_non_sp_gpu_slice = true;
      } else if (!rt.attn_homog || !rt.ffn_homog_gated) {
        any_non_sp_gpu_slice = true;
      }

      // 2) Async PCIe DMA Slice (pinned contiguous slab)
      const size_t down_off_dma_col = (rt.n_vram > 0) ? vx::quant::row_bytes(rt.ffn_down_type, rt.n_vram) : 0;
      if (rt.n_dma > 0) {
        rt.rb_down_dma = vx::quant::row_bytes(rt.ffn_down_type, rt.n_dma);
        const size_t g_bytes = ls.has_ffn_gate ? (static_cast<size_t>(rt.n_dma) * rt.rb_gate) : 0;
        const size_t u_bytes = static_cast<size_t>(rt.n_dma) * rt.rb_up;
        const size_t dn_bytes = static_cast<size_t>(spec.n_embd) * rt.rb_down_dma;
        rt.dma_is_sp = rt.ffn_homog_gated &&
                       (vx::quant::fitq::is_fitq(static_cast<int>(rt.ffn_type)) ||
                        vx::ggml_is_vxq2(rt.ffn_type) ||
                        vx::ggml_is_atxq(rt.ffn_type) ||
                        vx::ggml_is_txq(rt.ffn_type)) &&
                       (spec.n_embd % 128 == 0) && (rt.n_dma % 128 == 0);
        if (rt.dma_is_sp) {
          rt.dma_gate_off = 0;
          rt.dma_up_off = 0;
          rt.dma_down_off = align64(g_bytes + u_bytes);
          rt.dma_total_bytes = align64(rt.dma_down_off + dn_bytes);
        } else {
          rt.dma_gate_off = 0;
          rt.dma_up_off = align64(g_bytes);
          rt.dma_down_off = align64(rt.dma_up_off + u_bytes);
          rt.dma_total_bytes = align64(rt.dma_down_off + dn_bytes);
        }
        rt.h_dma_alloc_bytes = rt.dma_total_bytes + 64;
        rt.h_dma_slab = kern::cpu::alloc_numa_bytes(rt.h_dma_alloc_bytes, gpu_numa_node);
        if (cudaHostRegister(rt.h_dma_slab, rt.h_dma_alloc_bytes, cudaHostRegisterDefault) == cudaSuccess) {
          rt.h_dma_registered = true;
        } else {
          (void)cudaGetLastError();
          kern::cpu::free_numa_bytes(rt.h_dma_slab, rt.h_dma_alloc_bytes);
          rt.h_dma_slab = nullptr;
          AXD_CU_CK(cudaMallocHost(&rt.h_dma_slab, rt.h_dma_alloc_bytes));
          std::memset(rt.h_dma_slab, 0, rt.h_dma_alloc_bytes);
          rt.h_dma_cuda_host = true;
        }
        if (rt.dma_is_sp) {
          const std::pair<const uint8_t*, int> gu_dma_segs[2] = {
              {lw.ffn_gate.ptr() + static_cast<size_t>(rt.n_vram) * rt.rb_gu, rt.n_dma},
              {lw.ffn_up.ptr() + static_cast<size_t>(rt.n_vram) * rt.rb_gu, rt.n_dma},
          };
          std::vector<uint8_t> down_dma_raw(dn_bytes);
          copy_col_slice(rt.ffn_down_type, lw.ffn_down.ptr(), full_down_rb, down_off_dma_col,
                         down_dma_raw.data(), rt.rb_down_dma, spec.n_embd);
          note_xq_fp32_need(rt.ffn_type, 2 * rt.n_dma, true);
          note_xq_fp32_need(rt.ffn_down_type, spec.n_embd, true);
          if (vx::ggml_is_txq(rt.ffn_type)) {
            std::memcpy(rt.h_dma_slab + rt.dma_gate_off, gu_dma_segs[0].first, g_bytes);
            std::memcpy(rt.h_dma_slab + rt.dma_gate_off + g_bytes, gu_dma_segs[1].first, u_bytes);
            std::memcpy(rt.h_dma_slab + rt.dma_down_off, down_dma_raw.data(), dn_bytes);
            if (static_cast<int>(lw.ffn_gate.row_scales.size()) >= rt.n_vram + rt.n_dma &&
                static_cast<int>(lw.ffn_up.row_scales.size()) >= rt.n_vram + rt.n_dma) {
              std::vector<float> grs;
              grs.reserve(static_cast<size_t>(2 * rt.n_dma));
              grs.insert(grs.end(), lw.ffn_gate.row_scales.begin() + rt.n_vram, lw.ffn_gate.row_scales.begin() + rt.n_vram + rt.n_dma);
              grs.insert(grs.end(), lw.ffn_up.row_scales.begin() + rt.n_vram, lw.ffn_up.row_scales.begin() + rt.n_vram + rt.n_dma);
              rt.d_gu_dma_row_scales = upload_fp32_vec(grs);
            }
            if (!rt.d_down_vram_row_scales && !lw.ffn_down.row_scales.empty()) {
              rt.d_down_vram_row_scales = upload_fp32_vec(lw.ffn_down.row_scales);
            }
          } else {
            const std::pair<const uint8_t*, int> dn_one{down_dma_raw.data(), spec.n_embd};
            if (vx::ggml_is_vxq2(rt.ffn_type)) {
              kern::xq_gpu::pack_vxq2_concat_qp(rt.ffn_type, std::span<const std::pair<const uint8_t*, int>>(gu_dma_segs, 2),
                                                rt.rb_gu, rt.h_dma_slab + rt.dma_gate_off, spec.n_embd / 128);
              kern::xq_gpu::pack_vxq2_concat_qp(rt.ffn_type, std::span<const std::pair<const uint8_t*, int>>(&dn_one, 1),
                                                rt.rb_down_dma, rt.h_dma_slab + rt.dma_down_off, rt.n_dma / 128);
            } else if (vx::ggml_is_atxq(rt.ffn_type)) {
              kern::xq_gpu::pack_atxq_concat_aligned(rt.ffn_type, std::span<const std::pair<const uint8_t*, int>>(gu_dma_segs, 2),
                                                     rt.rb_gu, rt.h_dma_slab + rt.dma_gate_off, spec.n_embd / 128);
              kern::xq_gpu::pack_atxq_concat_aligned(rt.ffn_type, std::span<const std::pair<const uint8_t*, int>>(&dn_one, 1),
                                                     rt.rb_down_dma, rt.h_dma_slab + rt.dma_down_off, rt.n_dma / 128);
            } else {
              kern::fitq_sp::pack_fitq_concat_sp(rt.ffn_type,
                                                 std::span<const std::pair<const uint8_t*, int>>(gu_dma_segs, 2),
                                                 rt.rb_gu, rt.h_dma_slab + rt.dma_gate_off, spec.n_embd / 128);
              kern::fitq_sp::pack_fitq_matrix_sp(rt.ffn_type, down_dma_raw.data(), rt.rb_down_dma,
                                                 rt.h_dma_slab + rt.dma_down_off, spec.n_embd, rt.n_dma / 128);
            }
          }
        } else {
          if (ls.has_ffn_gate && g_bytes > 0) {
            std::memcpy(rt.h_dma_slab + rt.dma_gate_off,
                        lw.ffn_gate.ptr() + static_cast<size_t>(rt.n_vram) * rt.rb_gate, g_bytes);
            note_xq_fp32_need(rt.ffn_gate_type, rt.n_dma, false);
            if (vx::ggml_is_txq(rt.ffn_gate_type) && static_cast<int>(lw.ffn_gate.row_scales.size()) >= rt.n_vram + rt.n_dma) {
              std::vector<float> grs(lw.ffn_gate.row_scales.begin() + rt.n_vram,
                                     lw.ffn_gate.row_scales.begin() + rt.n_vram + rt.n_dma);
              rt.d_gate_dma_row_scales = upload_fp32_vec(grs);
            }
          }
          std::memcpy(rt.h_dma_slab + rt.dma_up_off,
                      lw.ffn_up.ptr() + static_cast<size_t>(rt.n_vram) * rt.rb_up, u_bytes);
          note_xq_fp32_need(rt.ffn_up_type, rt.n_dma, false);
          if (vx::ggml_is_txq(rt.ffn_up_type) && static_cast<int>(lw.ffn_up.row_scales.size()) >= rt.n_vram + rt.n_dma) {
            std::vector<float> urs(lw.ffn_up.row_scales.begin() + rt.n_vram,
                                   lw.ffn_up.row_scales.begin() + rt.n_vram + rt.n_dma);
            rt.d_up_dma_row_scales = upload_fp32_vec(urs);
          }
          copy_col_slice(rt.ffn_down_type, lw.ffn_down.ptr(), full_down_rb, down_off_dma_col,
                         rt.h_dma_slab + rt.dma_down_off, rt.rb_down_dma, spec.n_embd);
          note_xq_fp32_need(rt.ffn_down_type, spec.n_embd, false);
          if (vx::ggml_is_txq(rt.ffn_down_type) && !rt.d_down_vram_row_scales && !lw.ffn_down.row_scales.empty()) {
            rt.d_down_vram_row_scales = upload_fp32_vec(lw.ffn_down.row_scales);
          }
        }
        max_dma_slab_bytes = std::max(max_dma_slab_bytes, rt.dma_total_bytes);
      }

      // 3) Dual-NUMA Memory-Controller Striped CPU Slice (+ Optional VRAM GeGLU Gate Router!)
      const size_t down_off_cpu_col = down_off_dma_col + ((rt.n_dma > 0) ? vx::quant::row_bytes(rt.ffn_down_type, rt.n_dma) : 0);
      if (rt.n_cpu > 0) {
        rt.rb_down_cpu = vx::quant::row_bytes(rt.ffn_down_type, rt.n_cpu);
        const size_t row_off_g = static_cast<size_t>(rt.n_vram + rt.n_dma) * rt.rb_gate;
        const size_t row_off_u = static_cast<size_t>(rt.n_vram + rt.n_dma) * rt.rb_up;
        const int r0_cpu_row = rt.n_vram + rt.n_dma;
        if (vx::ggml_is_txq(rt.ffn_gate_type) && static_cast<int>(lw.ffn_gate.row_scales.size()) >= r0_cpu_row + rt.n_cpu) {
          rt.h_gate_cpu_row_scales.assign(lw.ffn_gate.row_scales.begin() + r0_cpu_row,
                                          lw.ffn_gate.row_scales.begin() + r0_cpu_row + rt.n_cpu);
        }
        if (vx::ggml_is_txq(rt.ffn_up_type) && static_cast<int>(lw.ffn_up.row_scales.size()) >= r0_cpu_row + rt.n_cpu) {
          rt.h_up_cpu_row_scales.assign(lw.ffn_up.row_scales.begin() + r0_cpu_row,
                                        lw.ffn_up.row_scales.begin() + r0_cpu_row + rt.n_cpu);
        }
        if (vx::ggml_is_txq(rt.ffn_down_type) && !lw.ffn_down.row_scales.empty()) {
          rt.h_down_row_scales = lw.ffn_down.row_scales;
        }
        const bool txq_cpu_align16 = vx::ggml_is_txq(rt.ffn_gate_type) ||
                                     vx::ggml_is_txq(rt.ffn_up_type) ||
                                     vx::ggml_is_txq(rt.ffn_down_type);
        auto stripe_bounds = [&](int total_rows, int s_idx, int& r_beg, int& r_end) {
          if (txq_cpu_align16 && (total_rows % 16) == 0) {
            const int g = total_rows / 16;
            r_beg = ((g * s_idx) / num_stripes) * 16;
            r_end = ((g * (s_idx + 1)) / num_stripes) * 16;
          } else {
            r_beg = (total_rows * s_idx) / num_stripes;
            r_end = (total_rows * (s_idx + 1)) / num_stripes;
          }
        };

        rt.cpu_gate_in_vram = lp.cpu_gate_in_vram && rt.ffn_homog_gated &&
                              vx::quant::fitq::is_fitq(static_cast<int>(rt.ffn_type)) &&
                              (spec.n_embd % 128 == 0);
        const bool can_unpack_i8 = !cfg.exact_fp32_fitq && rt.ffn_homog_gated &&
                                   kern::cpu::host_has_avx2_fma() &&
                                   (vx::quant::fitq::is_fitq(static_cast<int>(rt.ffn_type)) ||
                                    vx::ggml_is_xq_v22(rt.ffn_type)) &&
                                   (spec.n_embd % 128 == 0) &&
                                   (rt.n_cpu % 128 == 0);
        uint64_t extra_unpack_bytes = 0;
        if (can_unpack_i8) {
          const int nb_embd_e = spec.n_embd / 128;
          const int nb_cpu_e = rt.n_cpu / 128;
          uint64_t layer_unpack_bytes = 0;
          uint64_t layer_comp_bytes = 0;
          for (int s = 0; s < num_stripes; ++s) {
            int p1_r0_e = 0, p1_r1_e = 0, p2_r0_e = 0, p2_r1_e = 0;
            stripe_bounds(rt.n_cpu, s, p1_r0_e, p1_r1_e);
            stripe_bounds(spec.n_embd, s, p2_r0_e, p2_r1_e);
            const int p1_len = p1_r1_e - p1_r0_e;
            const int p2_len = p2_r1_e - p2_r0_e;
            const size_t gate_q_b = rt.cpu_gate_in_vram ? 0 : (static_cast<size_t>(p1_len) * spec.n_embd);
            const size_t gate_d_b = rt.cpu_gate_in_vram ? 0 : (static_cast<size_t>(p1_len) * nb_embd_e * sizeof(float));
            const size_t up_q_b = static_cast<size_t>(p1_len) * spec.n_embd;
            const size_t up_d_b = static_cast<size_t>(p1_len) * nb_embd_e * sizeof(float);
            const size_t dn_q_b = static_cast<size_t>(p2_len) * rt.n_cpu;
            const size_t dn_d_b = static_cast<size_t>(p2_len) * nb_cpu_e * sizeof(float);
            const size_t dnT_q_b = rt.cpu_gate_in_vram ? (static_cast<size_t>(p1_len) * spec.n_embd) : 0;
            const size_t dnT_d_b = rt.cpu_gate_in_vram ? (static_cast<size_t>(p1_len) * nb_embd_e * sizeof(float)) : 0;
            const size_t off_gd = align64(gate_q_b);
            const size_t off_uq = align64(off_gd + gate_d_b);
            const size_t off_ud = align64(off_uq + up_q_b);
            const size_t off_dq = align64(off_ud + up_d_b);
            const size_t off_dd = align64(off_dq + dn_q_b);
            const size_t off_tq = align64(off_dd + dn_d_b);
            const size_t off_td = align64(off_tq + dnT_q_b);
            layer_unpack_bytes += static_cast<uint64_t>(align64(off_td + dnT_d_b) + 64);

            const size_t s_g = (!ls.has_ffn_gate || rt.cpu_gate_in_vram) ? 0 : (static_cast<size_t>(p1_len) * rt.rb_gate);
            const size_t s_u = static_cast<size_t>(p1_len) * rt.rb_up;
            const size_t s_d = static_cast<size_t>(p2_len) * rt.rb_down_cpu;
            const size_t s_dt = rt.cpu_gate_in_vram ? (static_cast<size_t>(p1_len) * rt.rb_up) : 0;
            const size_t off_u = align64(s_g);
            const size_t off_d = align64(off_u + s_u);
            const size_t off_dt = align64(off_d + s_d);
            layer_comp_bytes += static_cast<uint64_t>(align64(off_dt + s_dt) + 64);
          }
          extra_unpack_bytes = (layer_unpack_bytes > layer_comp_bytes) ? (layer_unpack_bytes - layer_comp_bytes) : 0ull;
        }
        bool unpack_cpu_i8 = can_unpack_i8 && (unpack_i8_budget >= extra_unpack_bytes);
        if (unpack_cpu_i8 && plan.hw.is_wddm) {
          const auto hm_step = vx::platform::memory_info();
          if (hm_step.commit_limit > 0 && hm_step.commit_avail < extra_unpack_bytes + (1024ull << 20)) {
            unpack_cpu_i8 = false;
          }
        }
        if (unpack_cpu_i8) unpack_i8_budget -= extra_unpack_bytes;

        if (rt.cpu_gate_in_vram) {
          // Upload `W_gate_cpu` (`[n_cpu, n_embd]`) directly to VRAM in FITQ-SP for GPU GeGLU gate routing!
          rt.d_gate_cpu_router = upload_fitq_sp_matrix(
              rt.ffn_type, lw.ffn_gate.ptr() + row_off_g, rt.n_cpu, rt.rb_gate, spec.n_embd, rt.router_is_sp, allow_adapair_upload);

          // Only Viterbi-re-encode `down_T_fitq` if NOT using direct rotated 8-bit `unpack_cpu_i8`!
          if (!unpack_cpu_i8) {
            down_T_fitq.resize(static_cast<size_t>(rt.n_cpu) * rt.rb_up);
            if (cfg.fast_bench_init) {
              std::memcpy(down_T_fitq.data(), lw.ffn_up.ptr() + row_off_u, down_T_fitq.size());
            } else {
              down_f32_row.resize(static_cast<size_t>(rt.n_cpu));
              down_T_f32.resize(static_cast<size_t>(rt.n_cpu) * spec.n_embd);
              for (int i = 0; i < spec.n_embd; ++i) {
                vx::quant::dequant_row_scaled(rt.ffn_down_type,
                                              lw.ffn_down.ptr() + static_cast<size_t>(i) * full_down_rb + down_off_cpu_col,
                                              rt.n_cpu, rt.down_scale2, down_f32_row.data());
                for (int j = 0; j < rt.n_cpu; ++j) {
                  down_T_f32[static_cast<size_t>(j) * spec.n_embd + i] = down_f32_row[static_cast<size_t>(j)];
                }
              }
              const int64_t n_blks = (static_cast<int64_t>(rt.n_cpu) * spec.n_embd) / 128;
              double sqnr = 0.0;
              const int rc = fitq128_encode_f32(cfg.device, static_cast<int>(rt.ffn_type),
                                                down_T_f32.data(), n_blks, down_T_fitq.data(), &sqnr);
              if (rc != 0) vx::fail("HybridDenseEngine: fitq128_encode_f32 failed transposing W_down_cpu on layer {}", l);
            }
          }
        }

        // Prefill contiguous slab, page-registered for zero-CPU-copy async PCIe H2D streaming during Prefill!
        const size_t g_full = ls.has_ffn_gate ? (static_cast<size_t>(rt.n_cpu) * rt.rb_gate) : 0;
        const size_t u_full = static_cast<size_t>(rt.n_cpu) * rt.rb_up;
        const size_t dn_full = static_cast<size_t>(spec.n_embd) * rt.rb_down_cpu;
        rt.pf_cpu_is_sp = rt.ffn_homog_gated && (!rt.cpu_gate_in_vram) &&
                          (vx::quant::fitq::is_fitq(static_cast<int>(rt.ffn_type)) ||
                           vx::ggml_is_vxq2(rt.ffn_type) ||
                           vx::ggml_is_atxq(rt.ffn_type) ||
                           vx::ggml_is_txq(rt.ffn_type)) &&
                          (spec.n_embd % 128 == 0) && (rt.n_cpu % 128 == 0);
        if (rt.pf_cpu_is_sp) {
          rt.pf_cpu_gate_off = 0;
          rt.pf_cpu_up_off = 0;
          rt.pf_cpu_down_off = align64(g_full + u_full);
          rt.pf_cpu_total_bytes = align64(rt.pf_cpu_down_off + dn_full);
        } else {
          rt.pf_cpu_gate_off = 0;
          rt.pf_cpu_up_off = (rt.cpu_gate_in_vram || !ls.has_ffn_gate) ? 0 : align64(g_full);
          rt.pf_cpu_down_off = align64(rt.pf_cpu_up_off + u_full);
          rt.pf_cpu_total_bytes = align64(rt.pf_cpu_down_off + dn_full);
        }
        max_cpu_slab_bytes = std::max(max_cpu_slab_bytes, rt.pf_cpu_total_bytes);

        rt.h_pf_alloc_bytes = rt.pf_cpu_total_bytes + 64;
        const int pf_node = (!plan.hw.active_numa_nodes.empty())
                                ? plan.hw.active_numa_nodes[static_cast<size_t>(l) % plan.hw.active_numa_nodes.size()]
                                : -1;
        rt.h_pf_fitq_slab = kern::cpu::alloc_numa_bytes(rt.h_pf_alloc_bytes, pf_node);
        if (cudaHostRegister(rt.h_pf_fitq_slab, rt.h_pf_alloc_bytes, cudaHostRegisterDefault) == cudaSuccess) {
          rt.h_pf_registered = true;
        } else {
          (void)cudaGetLastError();
          rt.h_pf_registered = false;
          any_unregistered_pf = true;
        }
        rt.h_pf_cuda_host = false;
        std::memset(rt.h_pf_fitq_slab, 0, rt.h_pf_alloc_bytes);

        std::vector<uint8_t> down_cpu_raw(dn_full);
        copy_col_slice(rt.ffn_down_type, lw.ffn_down.ptr(), full_down_rb, down_off_cpu_col,
                       down_cpu_raw.data(), rt.rb_down_cpu, spec.n_embd);
        const uint8_t* raw_gate_cpu = ls.has_ffn_gate ? (lw.ffn_gate.ptr() + row_off_g) : nullptr;
        const uint8_t* raw_up_cpu = lw.ffn_up.ptr() + row_off_u;

        if (rt.pf_cpu_is_sp) {
          note_xq_fp32_need(rt.ffn_type, 2 * rt.n_cpu, true);
          note_xq_fp32_need(rt.ffn_down_type, spec.n_embd, true);
          const std::pair<const uint8_t*, int> gu_pf_segs[2] = {
              {raw_gate_cpu, rt.n_cpu},
              {raw_up_cpu, rt.n_cpu},
          };
          const std::pair<const uint8_t*, int> dn_one{down_cpu_raw.data(), spec.n_embd};
          if (vx::ggml_is_txq(rt.ffn_type)) {
            std::memcpy(rt.h_pf_fitq_slab + rt.pf_cpu_gate_off, raw_gate_cpu, g_full);
            std::memcpy(rt.h_pf_fitq_slab + rt.pf_cpu_gate_off + g_full, raw_up_cpu, u_full);
            std::memcpy(rt.h_pf_fitq_slab + rt.pf_cpu_down_off, down_cpu_raw.data(), dn_full);
            const int r0_c = rt.n_vram + rt.n_dma;
            if (static_cast<int>(lw.ffn_gate.row_scales.size()) >= r0_c + rt.n_cpu &&
                static_cast<int>(lw.ffn_up.row_scales.size()) >= r0_c + rt.n_cpu) {
              std::vector<float> crs;
              crs.reserve(static_cast<size_t>(2 * rt.n_cpu));
              crs.insert(crs.end(), lw.ffn_gate.row_scales.begin() + r0_c, lw.ffn_gate.row_scales.begin() + r0_c + rt.n_cpu);
              crs.insert(crs.end(), lw.ffn_up.row_scales.begin() + r0_c, lw.ffn_up.row_scales.begin() + r0_c + rt.n_cpu);
              rt.d_gu_cpu_row_scales = upload_fp32_vec(crs);
            }
            if (!rt.d_down_vram_row_scales && !lw.ffn_down.row_scales.empty()) {
              rt.d_down_vram_row_scales = upload_fp32_vec(lw.ffn_down.row_scales);
            }
          } else if (vx::ggml_is_vxq2(rt.ffn_type)) {
            kern::xq_gpu::pack_vxq2_concat_qp(rt.ffn_type, std::span<const std::pair<const uint8_t*, int>>(gu_pf_segs, 2),
                                              rt.rb_gu, rt.h_pf_fitq_slab + rt.pf_cpu_gate_off, spec.n_embd / 128);
            kern::xq_gpu::pack_vxq2_concat_qp(rt.ffn_type, std::span<const std::pair<const uint8_t*, int>>(&dn_one, 1),
                                              rt.rb_down_cpu, rt.h_pf_fitq_slab + rt.pf_cpu_down_off, rt.n_cpu / 128);
          } else if (vx::ggml_is_atxq(rt.ffn_type)) {
            kern::xq_gpu::pack_atxq_concat_aligned(rt.ffn_type, std::span<const std::pair<const uint8_t*, int>>(gu_pf_segs, 2),
                                                   rt.rb_gu, rt.h_pf_fitq_slab + rt.pf_cpu_gate_off, spec.n_embd / 128);
            kern::xq_gpu::pack_atxq_concat_aligned(rt.ffn_type, std::span<const std::pair<const uint8_t*, int>>(&dn_one, 1),
                                                   rt.rb_down_cpu, rt.h_pf_fitq_slab + rt.pf_cpu_down_off, rt.n_cpu / 128);
          } else {
            kern::fitq_sp::pack_fitq_concat_sp(rt.ffn_type,
                                               std::span<const std::pair<const uint8_t*, int>>(gu_pf_segs, 2),
                                               rt.rb_gu, rt.h_pf_fitq_slab + rt.pf_cpu_gate_off, spec.n_embd / 128);
            kern::fitq_sp::pack_fitq_matrix_sp(rt.ffn_type, down_cpu_raw.data(), rt.rb_down_cpu,
                                               rt.h_pf_fitq_slab + rt.pf_cpu_down_off, spec.n_embd, rt.n_cpu / 128);
          }
        } else {
          if (ls.has_ffn_gate && !rt.cpu_gate_in_vram && g_full > 0) {
            std::memcpy(rt.h_pf_fitq_slab + rt.pf_cpu_gate_off, raw_gate_cpu, g_full);
            note_xq_fp32_need(rt.ffn_gate_type, rt.n_cpu, false);
            if (!rt.h_gate_cpu_row_scales.empty()) rt.d_gate_cpu_row_scales = upload_fp32_vec(rt.h_gate_cpu_row_scales);
          }
          std::memcpy(rt.h_pf_fitq_slab + rt.pf_cpu_up_off, raw_up_cpu, u_full);
          note_xq_fp32_need(rt.ffn_up_type, rt.n_cpu, false);
          if (!rt.h_up_cpu_row_scales.empty()) rt.d_up_cpu_row_scales = upload_fp32_vec(rt.h_up_cpu_row_scales);
          std::memcpy(rt.h_pf_fitq_slab + rt.pf_cpu_down_off, down_cpu_raw.data(), dn_full);
          note_xq_fp32_need(rt.ffn_down_type, spec.n_embd, false);
          if (!rt.d_down_vram_row_scales && !rt.h_down_row_scales.empty()) {
            rt.d_down_vram_row_scales = upload_fp32_vec(rt.h_down_row_scales);
          }
        }

        if (rt.h_pf_registered) ++stats.pf_pinned_layers;
        if (unpack_cpu_i8) ++stats.unpacked_i8_layers;
        if (unpack_cpu_i8 && rt.cpu_gate_in_vram && !cfg.fast_bench_init) {
          // Multi-threaded dequant of `W_down_cpu` (`[n_embd, n_cpu]`) once per layer (~3.5 ms) for L1-tiled 8-bit transpose!
          down_T_f32.resize(static_cast<size_t>(spec.n_embd) * rt.n_cpu);
          kern::cpu::dequant_fitq_matrix_mt(rt.ffn_type,
                                            down_cpu_raw.data(),
                                            rt.rb_down_cpu, spec.n_embd, rt.n_cpu,
                                            down_T_f32.data(), 12);
        }
        const int nb_embd = spec.n_embd / 128;
        const int nb_cpu = rt.n_cpu / 128;

        rt.numa_allocs.resize(static_cast<size_t>(num_stripes));
        rt.cpu_stripes.resize(static_cast<size_t>(num_stripes));

        for (int s = 0; s < num_stripes; ++s) {
          const int node = cpu_pool ? cpu_pool->stripe_numa_node(s) : -1;
          int p1_r0 = 0, p1_r1 = 0, p2_r0 = 0, p2_r1 = 0;
          stripe_bounds(rt.n_cpu, s, p1_r0, p1_r1);
          stripe_bounds(spec.n_embd, s, p2_r0, p2_r1);
          const int p1_len = p1_r1 - p1_r0;
          const int p2_len = p2_r1 - p2_r0;

          auto& cs = rt.cpu_stripes[static_cast<size_t>(s)];
          cs.numa_node = node;
          cs.p1_r0 = p1_r0;
          cs.p1_r1 = p1_r1;
          cs.p2_r0 = p2_r0;
          cs.p2_r1 = p2_r1;

          if (unpack_cpu_i8) {
            // Allocate pre-unpacked zero-decode INT8 (`w_u8`/`w_s8` + `float w_d`) directly in NUMA-local physical DRAM!
            const size_t gate_q_b = rt.cpu_gate_in_vram ? 0 : (static_cast<size_t>(p1_len) * spec.n_embd);
            const size_t gate_d_b = rt.cpu_gate_in_vram ? 0 : (static_cast<size_t>(p1_len) * nb_embd * sizeof(float));
            const size_t up_q_b = static_cast<size_t>(p1_len) * spec.n_embd;
            const size_t up_d_b = static_cast<size_t>(p1_len) * nb_embd * sizeof(float);
            const size_t dn_q_b = static_cast<size_t>(p2_len) * rt.n_cpu;
            const size_t dn_d_b = static_cast<size_t>(p2_len) * nb_cpu * sizeof(float);
            const size_t dnT_q_b = rt.cpu_gate_in_vram ? (static_cast<size_t>(p1_len) * spec.n_embd) : 0;
            const size_t dnT_d_b = rt.cpu_gate_in_vram ? (static_cast<size_t>(p1_len) * nb_embd * sizeof(float)) : 0;

            const size_t off_gq = 0;
            const size_t off_gd = align64(off_gq + gate_q_b);
            const size_t off_uq = align64(off_gd + gate_d_b);
            const size_t off_ud = align64(off_uq + up_q_b);
            const size_t off_dq = align64(off_ud + up_d_b);
            const size_t off_dd = align64(off_dq + dn_q_b);
            const size_t off_tq = align64(off_dd + dn_d_b);
            const size_t off_td = align64(off_tq + dnT_q_b);
            const size_t total_u_bytes = align64(off_td + dnT_d_b) + 64;

            uint8_t* slab = kern::cpu::alloc_numa_bytes(total_u_bytes, node);
            rt.numa_allocs[static_cast<size_t>(s)] = NumaSlabAllocation{slab, total_u_bytes, false};

            if (!rt.cpu_gate_in_vram && p1_len > 0) {
              int8_t* gq = reinterpret_cast<int8_t*>(slab + off_gq);
              float* gd = reinterpret_cast<float*>(slab + off_gd);
              const float* g_rs = rt.h_gate_cpu_row_scales.empty() ? nullptr : (rt.h_gate_cpu_row_scales.data() + p1_r0);
              kern::cpu::unpack_fitq_rows_to_i8(rt.ffn_type,
                                                raw_gate_cpu + static_cast<size_t>(p1_r0) * rt.rb_gu,
                                                rt.rb_gu, p1_len, spec.n_embd, gq, gd, g_rs);
              cs.gate_s8 = gq;
              cs.gate_d = gd;
            }
            if (p1_len > 0) {
              int8_t* uq = reinterpret_cast<int8_t*>(slab + off_uq);
              float* ud = reinterpret_cast<float*>(slab + off_ud);
              const float* u_rs = rt.h_up_cpu_row_scales.empty() ? nullptr : (rt.h_up_cpu_row_scales.data() + p1_r0);
              kern::cpu::unpack_fitq_rows_to_i8(rt.ffn_type,
                                                raw_up_cpu + static_cast<size_t>(p1_r0) * rt.rb_gu,
                                                rt.rb_gu, p1_len, spec.n_embd, uq, ud, u_rs);
              cs.up_s8 = uq;
              cs.up_d = ud;
            }
            if (p2_len > 0) {
              int8_t* dq = reinterpret_cast<int8_t*>(slab + off_dq);
              float* dd = reinterpret_cast<float*>(slab + off_dd);
              const float* d_rs = rt.h_down_row_scales.empty() ? nullptr : (rt.h_down_row_scales.data() + p2_r0);
              kern::cpu::unpack_fitq_rows_to_i8(rt.ffn_type,
                                                down_cpu_raw.data() + static_cast<size_t>(p2_r0) * rt.rb_down_cpu,
                                                rt.rb_down_cpu, p2_len, rt.n_cpu, dq, dd, d_rs);
              cs.down_s8 = dq;
              cs.down_d = dd;
            }
            if (rt.cpu_gate_in_vram && p1_len > 0) {
              int8_t* tq = reinterpret_cast<int8_t*>(slab + off_tq);
              float* td = reinterpret_cast<float*>(slab + off_td);
              if (cfg.fast_bench_init) {
                kern::cpu::unpack_fitq_rows_to_i8(rt.ffn_type,
                                                  raw_up_cpu + static_cast<size_t>(p1_r0) * rt.rb_gu,
                                                  rt.rb_gu, p1_len, spec.n_embd, tq, td);
              } else {
                kern::cpu::transpose_f32_to_rot_i8_mt(rt.ffn_type, down_T_f32.data(),
                                                      spec.n_embd, rt.n_cpu, p1_r0, p1_len,
                                                      tq, td, 8);
              }
              cs.down_T_s8 = tq;
              cs.down_T_d = td;
            }

            cs.gate = nullptr;
            cs.up = nullptr;
            cs.down = nullptr;
          } else {
            const size_t s_gate_b = (!ls.has_ffn_gate || rt.cpu_gate_in_vram) ? 0 : (static_cast<size_t>(p1_len) * rt.rb_gate);
            const size_t s_up_b = static_cast<size_t>(p1_len) * rt.rb_up;
            const size_t s_dn_b = static_cast<size_t>(p2_len) * rt.rb_down_cpu;
            const size_t s_dnT_b = rt.cpu_gate_in_vram ? (static_cast<size_t>(p1_len) * rt.rb_up) : 0;

            const size_t off_gate = 0;
            const size_t off_up = align64(off_gate + s_gate_b);
            const size_t off_dn = align64(off_up + s_up_b);
            const size_t off_dnT = align64(off_dn + s_dn_b);
            const size_t total_s_bytes = align64(off_dnT + s_dnT_b) + 64;

            uint8_t* slab = kern::cpu::alloc_numa_bytes(total_s_bytes, node);
            std::memset(slab, 0, total_s_bytes);

            if (ls.has_ffn_gate && !rt.cpu_gate_in_vram && s_gate_b > 0) {
              std::memcpy(slab + off_gate,
                          raw_gate_cpu + static_cast<size_t>(p1_r0) * rt.rb_gate,
                          s_gate_b);
            }
            if (s_up_b > 0) {
              std::memcpy(slab + off_up,
                          raw_up_cpu + static_cast<size_t>(p1_r0) * rt.rb_up,
                          s_up_b);
            }
            if (s_dn_b > 0) {
              std::memcpy(slab + off_dn,
                          down_cpu_raw.data() + static_cast<size_t>(p2_r0) * rt.rb_down_cpu,
                          s_dn_b);
            }
            if (rt.cpu_gate_in_vram && s_dnT_b > 0) {
              std::memcpy(slab + off_dnT,
                          down_T_fitq.data() + static_cast<size_t>(p1_r0) * rt.rb_up,
                          s_dnT_b);
            }

            rt.numa_allocs[static_cast<size_t>(s)] = NumaSlabAllocation{slab, total_s_bytes, false};
            cs.gate = (!ls.has_ffn_gate || rt.cpu_gate_in_vram) ? nullptr : (slab + off_gate);
            cs.up = slab + off_up;
            cs.down = slab + off_dn;
            cs.down_transposed = rt.cpu_gate_in_vram ? (slab + off_dnT) : nullptr;
          }
        }
      }
    }

    // Upload optional Runtime LoRA adapters for layers in this stage
    for (const auto& adapter : cfg.lora_adapters) {
      for (const auto& p : adapter.pairs) {
        if (p.layer < stage.l_begin || p.layer >= stage.l_end) continue;
        auto& rt = layers[static_cast<size_t>(p.layer)];
        DevGgufLoraPair dp;
        dp.d_A = upload_fp32_vec(p.a_f32);
        dp.d_B = upload_fp32_vec(p.b_f32);
        dp.rank = p.rank;
        dp.in_dim = p.in_dim;
        dp.out_dim = p.out_dim;
        dp.scale = p.scale;
        rt.lora[static_cast<size_t>(p.target)].push_back(dp);
        max_lora_rank = std::max(max_lora_rank, p.rank);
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

    // Upload optional Post-hoc Conditional Memory Engram Adapter weights for layers in this stage
    if (has_engram_adapter && engram_adapter) {
      for (int l = stage.l_begin; l < stage.l_end; ++l) {
        if (const auto* ew = engram_adapter->find_layer(l)) {
          auto& rt = layers[static_cast<size_t>(l)];
          const size_t wp_bytes = ew->w_proj_fp16.size() * sizeof(uint16_t);
          AXD_CU_CK(cudaMalloc(&rt.d_engram_wproj_f16, wp_bytes));
          AXD_CU_CK(cudaMemcpy(rt.d_engram_wproj_f16, ew->w_proj_fp16.data(), wp_bytes, cudaMemcpyHostToDevice));
          rt.d_engram_wm = upload_fp32_vec(ew->w_m_f32);
          rt.d_engram_wu = upload_fp32_vec(ew->w_u_f32);
          rt.has_engram_adapter = true;
        }
      }
    }

    if (max_dma_slab_bytes > 0) {
      for (int i = 0; i < 2; ++i) {
        d_dma_pingpong[i] = static_cast<uint8_t*>(cuda_alloc_padded(max_dma_slab_bytes));
      }
    }
    if (max_cpu_slab_bytes > 0) {
      h_pf_stage_alloc_bytes = max_cpu_slab_bytes + 64;
      for (int i = 0; i < 2; ++i) {
        d_pf_cpu_pingpong[i] = static_cast<uint8_t*>(cuda_alloc_padded(max_cpu_slab_bytes));
        if (any_unregistered_pf) {
          h_pf_cpu_stage[i] = kern::cpu::alloc_numa_bytes(h_pf_stage_alloc_bytes, gpu_numa_node);
          if (cudaHostRegister(h_pf_cpu_stage[i], h_pf_stage_alloc_bytes, cudaHostRegisterDefault) == cudaSuccess) {
            h_pf_stage_registered[i] = true;
          } else {
            (void)cudaGetLastError();
            kern::cpu::free_numa_bytes(h_pf_cpu_stage[i], h_pf_stage_alloc_bytes);
            h_pf_cpu_stage[i] = nullptr;
            AXD_CU_CK(cudaMallocHost(&h_pf_cpu_stage[i], h_pf_stage_alloc_bytes));
            h_pf_stage_cuda_host[i] = true;
          }
        }
      }
    }

    bool any_attn_gate = false;
    int max_ffn_slice = 0;
    int max_qkvg_rows = 0;
    for (int l = stage.l_begin; l < stage.l_end; ++l) {
      if (spec.layers[l].has_attn_gate) any_attn_gate = true;
      max_n_head = std::max(max_n_head, spec.layers[l].n_head);
      max_ffn_slice = std::max({max_ffn_slice, layers[l].n_vram, layers[l].n_dma, layers[l].n_cpu});
      max_qkvg_rows = std::max(max_qkvg_rows, layers[l].qkvg_rows);
    }
    const int max_ffn_buf = std::max(std::max(128, max_ffn_slice), (max_qkvg_rows + 1) / 2);
    const int max_k_dim = std::max({spec.n_embd, max_q_dim, max_ffn_buf, spec.ple_dim});
    const size_t mb = static_cast<size_t>(max_batch);
    AXD_CU_CK(cudaMalloc(&d_x, mb * spec.n_embd * sizeof(float)));
    AXD_CU_CK(cudaMalloc(&d_x_norm, mb * spec.n_embd * sizeof(float)));
    q_attn_slab_bytes = 2ull * mb * max_q_dim * sizeof(float);
    AXD_CU_CK(cudaMalloc(&d_q, q_attn_slab_bytes));
    d_attn_out = d_q + mb * max_q_dim;
    if (decode_split_S > 1 && max_n_head > 0 && max_q_dim > 0) {
      const size_t sm = static_cast<size_t>(kMaxSpecWindow);
      AXD_CU_CK(cudaMalloc(&d_split_val, static_cast<size_t>(decode_split_S) * sm * static_cast<size_t>(max_q_dim) * sizeof(float)));
      AXD_CU_CK(cudaMalloc(&d_split_meta, static_cast<size_t>(decode_split_S) * sm * static_cast<size_t>(max_n_head) * 2ull * sizeof(float)));
    }
    AXD_CU_CK(cudaMalloc(&d_k_raw, mb * max_kv_dim * sizeof(float)));
    AXD_CU_CK(cudaMalloc(&d_v_raw, mb * max_kv_dim * sizeof(float)));
    if (kv_fp4 || kv_xq_bits > 0) {
      AXD_CU_CK(cudaMalloc(&d_kv_f16_k_tmp, mb * max_kv_dim * sizeof(__half)));
      AXD_CU_CK(cudaMalloc(&d_kv_f16_v_tmp, mb * max_kv_dim * sizeof(__half)));
      std::vector<int32_t> lin(mb);
      for (size_t i = 0; i < mb; ++i) lin[i] = static_cast<int32_t>(i);
      AXD_CU_CK(cudaMalloc(&d_seq_linear_slots, mb * sizeof(int32_t)));
      AXD_CU_CK(cudaMemcpy(d_seq_linear_slots, lin.data(), mb * sizeof(int32_t), cudaMemcpyHostToDevice));
    }
    if (max_lora_rank > 0) {
      AXD_CU_CK(cudaMalloc(&d_lora_tmp, mb * static_cast<size_t>(max_lora_rank) * sizeof(float)));
    }
    if (has_engram_adapter && engram_concat_dim > 0) {
      AXD_CU_CK(cudaMalloc(&d_engram_c, mb * static_cast<size_t>(engram_concat_dim) * sizeof(float)));
      AXD_CU_CK(cudaMalloc(&d_engram_active, mb * sizeof(uint8_t)));
      h_engram_c_stage.resize(mb * static_cast<size_t>(engram_concat_dim));
      h_engram_active_stage.resize(mb);
    }
    if (has_ple) {
      const size_t ple_row = static_cast<size_t>(spec.n_layer) * static_cast<size_t>(spec.ple_dim);
      AXD_CU_CK(cudaMalloc(&d_ple_tok, mb * ple_row * sizeof(float)));
      AXD_CU_CK(cudaMalloc(&d_ple_all, mb * ple_row * sizeof(float)));
      AXD_CU_CK(cudaMalloc(&d_ple_gate_buf, mb * static_cast<size_t>(spec.ple_dim) * sizeof(float)));
      h_ple_tok_stage.resize(mb * ple_row);
    }
    AXD_CU_CK(cudaMalloc(&d_embd_pool, static_cast<size_t>(spec.n_embd) * sizeof(float)));
    if (any_attn_gate) {
      AXD_CU_CK(cudaMalloc(&d_attn_gate, mb * max_q_dim * sizeof(float)));
    }
    AXD_CU_CK(cudaMalloc(&d_proj_tmp, mb * spec.n_embd * sizeof(float)));
    gate_up_slab_bytes = 2ull * mb * max_ffn_buf * sizeof(float);
    AXD_CU_CK(cudaMalloc(&d_gate_buf, gate_up_slab_bytes));
    d_up_buf = d_gate_buf + mb * max_ffn_buf;
    d_h_buf = d_gate_buf;  // Alias in-place inside `k_glu_activate` (saves ~76 MiB VRAM at mb=512 on offload!)
    max_decode_m = (max_slots > 1) ? std::max(kMaxSpecWindow, std::min(kMaxBatchTokens, max_batch)) : kMaxSpecWindow;
    if (max_n_cpu > 0) {
      AXD_CU_CK(cudaMalloc(&d_gate_router_act, static_cast<size_t>(max_decode_m) * max_n_cpu * sizeof(float)));
      AXD_CU_CK(cudaHostAlloc(&h_gate_act_pin, static_cast<size_t>(max_decode_m) * max_n_cpu * sizeof(float),
                              cudaHostAllocMapped));
      AXD_CU_CK(cudaHostGetDevicePointer(&d_gate_act_mapped, h_gate_act_pin, 0));
    }
    AXD_CU_CK(cudaMalloc(&d_ffn_accum, mb * spec.n_embd * sizeof(float)));
    if (!cfg.exact_fp32_fitq) {
      kern::gpu::prealloc_fitq_sp_imma4_scratch(
          max_batch, std::max({spec.n_embd, max_q_dim, max_ffn_buf}), compute_stream,
          /*alloc_imma4=*/cfg.allow_imma, /*large_splitk=*/true);
    }
#if defined(CX_ARCH_PACK_HOPPER)
    vx::arch::hopper::prealloc_hopper_fa3_splitkv_scratch(cfg.device, compute_stream);
#endif
    logit_row_cap = kMaxSpecWindow;
    if (max_slots > 1) {
      size_t free_b = 0, total_b = 0;
      if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        const size_t post_res =
            std::max<uint64_t>(plan.drafter_vram_bytes + plan.opts.vision_vram_bytes, cfg.reserved_vram_after_engine) +
            (plan.hw.is_wddm ? (512ull << 20) : (320ull << 20));
        const int cands[3] = {kMaxBatchTokens, 64, kMaxSpecWindow};
        for (int c : cands) {
          const size_t need = static_cast<size_t>(c) * static_cast<size_t>(spec.n_vocab) * sizeof(float);
          if (free_b > need + post_res) {
            logit_row_cap = c;
            break;
          }
        }
      }
    }
    argmax_row_cap = std::max(logit_row_cap, max_decode_m);
    argmax_chunk_cap = std::max(kern::gpu::kFastArgmaxChunks, kern::gpu::kFitqLmArgmaxMaxChunks);
    if (stage.is_last) {
      AXD_CU_CK(cudaMalloc(&d_logits, static_cast<size_t>(logit_row_cap) * spec.n_vocab * sizeof(float)));
      AXD_CU_CK(cudaMalloc(&d_argmax, static_cast<size_t>(argmax_row_cap) * sizeof(int32_t)));
      AXD_CU_CK(cudaMalloc(&d_argmax_pval,
                           static_cast<size_t>(argmax_row_cap) * static_cast<size_t>(argmax_chunk_cap) * sizeof(float)));
      AXD_CU_CK(cudaMalloc(&d_argmax_pidx,
                           static_cast<size_t>(argmax_row_cap) * static_cast<size_t>(argmax_chunk_cap) * sizeof(int32_t)));
      AXD_CU_CK(cudaMalloc(&d_top20_s1_val,
                           static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20Chunks * kern::gpu::kTopK20 * sizeof(float)));
      AXD_CU_CK(cudaMalloc(&d_top20_s1_idx,
                           static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20Chunks * kern::gpu::kTopK20 * sizeof(int32_t)));
      AXD_CU_CK(cudaMalloc(&d_top20_val, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20 * sizeof(float)));
      AXD_CU_CK(cudaMalloc(&d_top20_idx, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20 * sizeof(int32_t)));
      AXD_CU_CK(cudaMallocHost(&h_top20_val_pin, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20 * sizeof(float)));
      AXD_CU_CK(cudaMallocHost(&h_top20_idx_pin, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20 * sizeof(int32_t)));
      AXD_CU_CK(gpu_sampler.init());
    }
    {
      const int n_st = stage.l_end - stage.l_begin;
      std::vector<LayerKvCommitDesc> h_kvd(static_cast<size_t>(n_st));
      for (int i = 0; i < n_st; ++i) {
        const int l = stage.l_begin + i;
        h_kvd[static_cast<size_t>(i)].d_k = layers[l].d_k_cache;
        h_kvd[static_cast<size_t>(i)].d_v = layers[l].d_v_cache;
        h_kvd[static_cast<size_t>(i)].d_ks = layers[l].d_k_scale;
        h_kvd[static_cast<size_t>(i)].d_vs = layers[l].d_v_scale;
        h_kvd[static_cast<size_t>(i)].d_k_qjl5 = layers[l].d_k_qjl5;
        h_kvd[static_cast<size_t>(i)].d_v_unit = layers[l].d_v_unit;
        h_kvd[static_cast<size_t>(i)].kv_dim = spec.layers[l].kv_dim();
        h_kvd[static_cast<size_t>(i)].n_head_kv =
            (kv_xq_bits > 0) ? (spec.layers[l].n_head_kv * (spec.layers[l].head_dim / 128))
                             : spec.layers[l].n_head_kv;
        h_kvd[static_cast<size_t>(i)].swa_ring_cap = layers[l].swa_ring_cap;
        h_kvd[static_cast<size_t>(i)].is_sliding = spec.layers[l].is_sliding ? 1 : 0;
        h_kvd[static_cast<size_t>(i)].xq_code_bytes =
            (kv_xq_bits > 0) ? kern::gpu::xq_kv2_code_bytes_128(kv_xq_bits) : 0;
      }
      AXD_CU_CK(cudaMalloc(&d_kv_commit_descs, h_kvd.size() * sizeof(LayerKvCommitDesc)));
      AXD_CU_CK(cudaMemcpy(d_kv_commit_descs, h_kvd.data(),
                           h_kvd.size() * sizeof(LayerKvCommitDesc), cudaMemcpyHostToDevice));
    }
    AXD_CU_CK(cudaMalloc(&d_positions, mb * sizeof(int32_t)));
    AXD_CU_CK(cudaMalloc(&d_slots_swa, mb * sizeof(int32_t)));
    AXD_CU_CK(cudaMalloc(&d_slots_glob, mb * sizeof(int32_t)));
    AXD_CU_CK(cudaMalloc(&d_tree_mask, static_cast<size_t>(max_decode_m) * sizeof(uint32_t)));
    if (spec.family == model::Family::Gemma4) {
      AXD_CU_CK(cudaMalloc(&d_vision_block_id, mb * sizeof(int32_t)));
      h_vision_block_id.resize(mb, -1);
    }
    // Always allocate lightweight batch-descriptor buffers so PipelineEngineBackend::decode_one /
    // evaluate_tree and single-slot evaluate_batch work safely even when max_slots == 1.
    {
      const size_t batch_tok_cap = static_cast<size_t>(std::max({kMaxSpecWindow, kMaxBatchTokens, max_batch}));
      AXD_CU_CK(cudaMalloc(&d_batch_seqs_swa, static_cast<size_t>(kMaxBatchSlots) * sizeof(kern::gpu::BatchSeqDesc)));
      AXD_CU_CK(cudaMalloc(&d_batch_seqs_glob, static_cast<size_t>(kMaxBatchSlots) * sizeof(kern::gpu::BatchSeqDesc)));
      AXD_CU_CK(cudaMalloc(&d_tok_seq_id, batch_tok_cap * sizeof(int32_t)));
      AXD_CU_CK(cudaMalloc(&d_batch_commit_src_swa, static_cast<size_t>(kMaxBatchTokens) * sizeof(int32_t)));
      AXD_CU_CK(cudaMalloc(&d_batch_commit_dst_swa, static_cast<size_t>(kMaxBatchTokens) * sizeof(int32_t)));
      AXD_CU_CK(cudaMalloc(&d_batch_commit_src_glob, static_cast<size_t>(kMaxBatchTokens) * sizeof(int32_t)));
      AXD_CU_CK(cudaMalloc(&d_batch_commit_dst_glob, static_cast<size_t>(kMaxBatchTokens) * sizeof(int32_t)));
      AXD_CU_CK(cudaMalloc(&d_gather_rows, static_cast<size_t>(kMaxBatchSlots) * sizeof(int32_t)));
      AXD_CU_CK(cudaMallocHost(&h_batch_seqs_swa_pin, static_cast<size_t>(kMaxBatchSlots) * sizeof(kern::gpu::BatchSeqDesc)));
      AXD_CU_CK(cudaMallocHost(&h_batch_seqs_glob_pin, static_cast<size_t>(kMaxBatchSlots) * sizeof(kern::gpu::BatchSeqDesc)));
      AXD_CU_CK(cudaMallocHost(&h_tok_seq_id_pin, batch_tok_cap * sizeof(int32_t)));
      AXD_CU_CK(cudaMallocHost(&h_batch_commit_src_swa_pin, static_cast<size_t>(kMaxBatchTokens) * sizeof(int32_t)));
      AXD_CU_CK(cudaMallocHost(&h_batch_commit_dst_swa_pin, static_cast<size_t>(kMaxBatchTokens) * sizeof(int32_t)));
      AXD_CU_CK(cudaMallocHost(&h_batch_commit_src_glob_pin, static_cast<size_t>(kMaxBatchTokens) * sizeof(int32_t)));
      AXD_CU_CK(cudaMallocHost(&h_batch_commit_dst_glob_pin, static_cast<size_t>(kMaxBatchTokens) * sizeof(int32_t)));
      AXD_CU_CK(cudaMallocHost(&h_gather_rows_pin, static_cast<size_t>(kMaxBatchSlots) * sizeof(int32_t)));
    }

    use_wmma_fp16 = (!cfg.exact_fp32_fitq) && cfg.allow_imma &&
                    (cfg.force_wmma_fp16 || kern::gpu::device_prefers_wmma_fp16());
    const int max_nb128 = (max_k_dim + 127) / 128;
    const int embd_nb128 = (spec.n_embd + 127) / 128;
    if (!skip_int8_xq_for_sp()) {
      AXD_CU_CK(cudaMalloc(&d_xq, mb * max_nb128 * sizeof(kern::gpu::FitqAct128)));
      if (any_non_sp_gpu_slice) {
        AXD_CU_CK(cudaMalloc(&d_xq_ffn_in, mb * embd_nb128 * sizeof(kern::gpu::FitqAct128)));
      }
    }
    if (cfg.exact_fp32_fitq || need_xq_fp32_fallback) {
      AXD_CU_CK(cudaMalloc(&d_x_rot, mb * max_nb128 * 128 * sizeof(float)));
      AXD_CU_CK(cudaMalloc(&d_x_sum, mb * max_nb128 * sizeof(float)));
    }
    bool has_non_trellis_layer_weights = false;
    bool has_vtq_layer_weights = false;
    bool has_raw_f16_act_weights = false;
    int max_raw_f16_k = 0;
    bool any_iq_weights = false;
    auto is_generic_tc_type = [](uint32_t t) -> bool {
      return !vx::quant::fitq::is_fitq(static_cast<int>(t)) &&
             !vx::quant::vtq::is_vtq(static_cast<int>(t)) &&
             t != static_cast<uint32_t>(vx::GgmlType::F32);
    };
    auto is_raw_f16_fp_type = [](uint32_t t) -> bool {
      return vx::quant::nvfp4::is_nvfp4(static_cast<int>(t)) ||
             t == static_cast<uint32_t>(vx::GgmlType::MXFP4) ||
             t == static_cast<uint32_t>(vx::GgmlType::MXFP8);
    };
    auto note_raw_f16 = [&](uint32_t t, int k_dim) {
      if (is_raw_f16_fp_type(t)) {
        has_raw_f16_act_weights = true;
        max_raw_f16_k = std::max(max_raw_f16_k, k_dim);
      }
    };
    auto note_weight_type = [&](uint32_t t) {
      if (is_generic_tc_type(t)) has_non_trellis_layer_weights = true;
      if (vx::quant::vtq::is_vtq(static_cast<int>(t))) has_vtq_layer_weights = true;
      if (kern::gpu::ggml_gpu::needs_iq_tables(t)) any_iq_weights = true;
    };
    note_weight_type(head_type);
    if (has_ple) note_weight_type(ple_model_proj_type);
    for (int l = stage.l_begin; l < stage.l_end; ++l) {
      const auto& ls = spec.layers[l];
      note_weight_type(ls.eff_wq_type());
      note_weight_type(ls.eff_wk_type());
      note_weight_type(ls.eff_wv_type());
      if (ls.has_attn_gate) note_weight_type(ls.eff_wgate_type());
      note_weight_type(ls.eff_wo_type());
      if (ls.has_ffn_gate) note_weight_type(ls.eff_ffn_gate_type());
      note_weight_type(ls.eff_ffn_up_type());
      note_weight_type(ls.eff_ffn_down_type());
      if (has_ple) {
        note_weight_type(layers[l].ple_gate_type);
        note_weight_type(layers[l].ple_proj_type);
      }
    }
    if (any_iq_weights) {
      if (!kern::gpu::ggml_gpu::ensure_ggml_tables_uploaded(cfg.device)) {
        vx::fail("HybridDenseEngine: failed to upload GGML IQ LUTs to GPU {}", cfg.device);
      }
    }
    for (const auto& ls : spec.layers) {
      if (false) {
      }
      note_raw_f16(ls.eff_wq_type(), spec.n_embd);
      note_raw_f16(ls.eff_wk_type(), spec.n_embd);
      note_raw_f16(ls.eff_wv_type(), spec.n_embd);
      note_raw_f16(ls.eff_wo_type(), ls.q_dim());
      if (ls.has_ffn_gate) note_raw_f16(ls.eff_ffn_gate_type(), spec.n_embd);
      note_raw_f16(ls.eff_ffn_up_type(), spec.n_embd);
      note_raw_f16(ls.eff_ffn_down_type(), ls.n_ff);
    }
    if (is_generic_tc_type(head_type)) has_non_trellis_layer_weights = true;
    note_raw_f16(head_type, spec.n_embd);
    const int raw_f16_k_need = std::max(max_raw_f16_k, has_non_trellis_layer_weights ? max_k_dim : 0);
    if (use_wmma_fp16) {
      AXD_CU_CK(cudaMalloc(&d_x_rot_f16, mb * max_nb128 * 128 * sizeof(__half)));
      act_f16_cap_elems = mb * static_cast<size_t>(max_nb128) * 128ull;
    } else if ((has_raw_f16_act_weights || has_non_trellis_layer_weights) &&
               raw_f16_k_need > 0 && !cfg.exact_fp32_fitq && cfg.allow_imma) {
      size_t free_b = 0, total_b = 0;
      if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        const size_t unpack_guard_b = has_raw_f16_act_weights ? (64ull << 20) : (128ull << 20);
        const size_t post_reserve =
            std::max<uint64_t>(plan.drafter_vram_bytes + plan.opts.vision_vram_bytes, cfg.reserved_vram_after_engine) +
            (plan.drafter_vram_bytes > 0 ? (96ull << 20) : 0ull) +
            (plan.hw.is_wddm ? (320ull << 20) : (96ull << 20)) + unpack_guard_b;
        const size_t full_elems = mb * static_cast<size_t>(raw_f16_k_need);
        const size_t dec_elems = static_cast<size_t>(max_decode_m) * static_cast<size_t>(raw_f16_k_need);
        size_t alloc_elems = 0;
        if (free_b > full_elems * sizeof(__half) + post_reserve) {
          alloc_elems = full_elems;
        } else if (has_raw_f16_act_weights && free_b > dec_elems * sizeof(__half) + (16ull << 20)) {
          alloc_elems = dec_elems;
        } else if (free_b > dec_elems * sizeof(__half) + post_reserve) {
          alloc_elems = dec_elems;
        }
        if (alloc_elems > 0 && cudaMalloc(&d_act_f16, alloc_elems * sizeof(__half)) == cudaSuccess) {
          act_f16_cap_elems = alloc_elems;
        } else {
          (void)cudaGetLastError();
          d_act_f16 = nullptr;
          act_f16_cap_elems = 0;
        }
      }
    }
    bool need_ada_vtq_fp8_scratch = false;
#if defined(CX_ARCH_PACK_ADA)
    if (has_vtq_layer_weights && !cfg.exact_fp32_fitq && cfg.allow_imma && !cfg.force_wmma_fp16 &&
        vx::arch::ada::device_uses_ada_fp8_gemm(cfg.device, compute_stream)) {
      need_ada_vtq_fp8_scratch = true;
    }
#endif
    const bool need_sm120_vtq_mxfp8_scratch =
        has_vtq_layer_weights && !cfg.exact_fp32_fitq && cfg.allow_imma && !cfg.force_wmma_fp16 &&
        kern::gpu::device_supports_sm120a_fp4(compute_stream) && kern::gpu::bxd_mxfp8_vtq_prefill();
    if ((use_wmma_fp16 || has_non_trellis_layer_weights || need_ada_vtq_fp8_scratch || need_sm120_vtq_mxfp8_scratch) && max_n_ff > 0) {
      size_t free_b = 0, total_b = 0;
      if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        const size_t full_b = static_cast<size_t>(max_n_ff) * spec.n_embd * sizeof(__half);
        const size_t post_reserve =
            std::max<uint64_t>(plan.drafter_vram_bytes + plan.opts.vision_vram_bytes, cfg.reserved_vram_after_engine) +
            (plan.drafter_vram_bytes > 0 ? (96ull << 20) : 0ull) +
            (plan.hw.is_wddm ? (320ull << 20) : (96ull << 20));
        size_t cap_b = use_wmma_fp16
                           ? ((max_batch >= 1024) ? full_b : std::min<size_t>(full_b, 160ull << 20))
                           : std::min<size_t>(std::max<size_t>(full_b, 32ull << 20), 64ull << 20);
        // When ample free VRAM exists (>= 512 MiB beyond post_reserve, or >= 256 MiB for sm_120a VTQ MXFP8)
        // on long-prefill configs, expand FP8/unpack scratch up to 128 MiB so 4K prefill activations
        // (M=4096, K=16384 = 66 MiB) + L2 weight strips fit in 1 single M-chunk without re-unpacking weights.
        if (!use_wmma_fp16) {
          const size_t want_big = (max_batch >= 1024)
                                      ? std::min<size_t>(std::max<size_t>(full_b, 96ull << 20), 128ull << 20)
                                      : std::min<size_t>(std::max<size_t>(full_b, 64ull << 20), 96ull << 20);
          const size_t big_margin = need_sm120_vtq_mxfp8_scratch ? (256ull << 20) : (512ull << 20);
          if (free_b > want_big + post_reserve + big_margin) {
            cap_b = want_big;
          }
        }
        size_t alloc_b = 0;
        if (free_b > cap_b + post_reserve) {
          alloc_b = cap_b;
        } else if (!use_wmma_fp16 && free_b > (32ull << 20) + post_reserve) {
          alloc_b = 32ull << 20;
        } else if (!use_wmma_fp16 && free_b > (16ull << 20) + post_reserve) {
          alloc_b = 16ull << 20;
        }
        if (alloc_b > 0) {
          if (cudaMalloc(&d_w_full_f16, alloc_b) == cudaSuccess) {
            w_full_f16_bytes = alloc_b;
          } else {
            (void)cudaGetLastError();
            d_w_full_f16 = nullptr;
            w_full_f16_bytes = 0;
          }
        }
      }
    }
    // Pre-warm cuBLAS handle and Q8_1 batched GEMV scratch during engine init so
    // first-request TTFT and CUDA Graph capture incur zero lazy init overhead.
    if (cfg.allow_imma && !cfg.exact_fp32_fitq) {
      (void)kern::gpu::dynamic_cublas().warmup(cfg.device);
      if (has_non_trellis_layer_weights) {
        (void)kern::gpu::ggml_gpu::get_q8_1_act_scratch(compute_stream);
      }
    }

    AXD_CU_CK(cudaHostAlloc(&h_x_pin, static_cast<size_t>(max_decode_m) * spec.n_embd * sizeof(float),
                            cudaHostAllocMapped));
    AXD_CU_CK(cudaHostGetDevicePointer(&d_x_pin_mapped, h_x_pin, 0));
    AXD_CU_CK(cudaHostAlloc(&h_xq_pin, static_cast<size_t>(max_decode_m) * embd_nb128 * sizeof(kern::gpu::FitqAct128),
                            cudaHostAllocMapped));
    AXD_CU_CK(cudaHostGetDevicePointer(&d_xq_pin_mapped, h_xq_pin, 0));
    {
      void* raw_flag = nullptr;
      AXD_CU_CK(cudaHostAlloc(&raw_flag, 64, cudaHostAllocMapped));
      std::memset(raw_flag, 0, 64);
      h_x_ready_flag = static_cast<volatile uint32_t*>(raw_flag);
      void* dev_flag = nullptr;
      AXD_CU_CK(cudaHostGetDevicePointer(&dev_flag, raw_flag, 0));
      d_x_ready_flag = static_cast<volatile uint32_t*>(dev_flag);
      AXD_CU_CK(cudaMalloc(&d_x_done_cnt, sizeof(uint32_t)));
      AXD_CU_CK(cudaMemset(d_x_done_cnt, 0, sizeof(uint32_t)));
    }
    AXD_CU_CK(cudaHostAlloc(&h_y_cpu_mapped, static_cast<size_t>(max_decode_m) * spec.n_embd * sizeof(float),
                            cudaHostAllocMapped));
    AXD_CU_CK(cudaHostGetDevicePointer(&d_y_cpu_mapped, h_y_cpu_mapped, 0));
    h_embd_stage.resize(mb * spec.n_embd);

    AXD_CU_CK(cudaMallocHost(&h_embd_stage_pin, static_cast<size_t>(max_decode_m) * spec.n_embd * sizeof(float)));
    AXD_CU_CK(cudaMallocHost(&h_argmax_pin, static_cast<size_t>(argmax_row_cap) * sizeof(int32_t)));
    AXD_CU_CK(cudaMallocHost(&h_step_meta_pin, sizeof(DecodeStepMeta)));
    AXD_CU_CK(cudaMalloc(&d_step_meta, sizeof(DecodeStepMeta)));
    h_positions_pin_cap = std::max({kMaxSpecWindow, max_decode_m, max_batch});
    AXD_CU_CK(cudaMallocHost(&h_positions_pin, static_cast<size_t>(h_positions_pin_cap) * sizeof(int32_t)));
    AXD_CU_CK(cudaMallocHost(&h_slots_swa_pin, static_cast<size_t>(h_positions_pin_cap) * sizeof(int32_t)));
    AXD_CU_CK(cudaMallocHost(&h_slots_glob_pin, static_cast<size_t>(h_positions_pin_cap) * sizeof(int32_t)));
    AXD_CU_CK(cudaMallocHost(&h_tree_mask_pin, static_cast<size_t>(max_decode_m) * sizeof(uint32_t)));
    if ((((is_vtq_type(embd_type) || vx::quant::fitq::is_fitq(static_cast<int>(embd_type))) &&
          (spec.n_embd % 128 == 0)) ||
         (vx::quant::nvfp4::is_nvfp4(static_cast<int>(embd_type)) && (spec.n_embd % 64 == 0))) &&
        embd_rb > 0) {
      const size_t raw_stage_b = mb * embd_rb;
      AXD_CU_CK(cudaMallocHost(&h_embd_raw_pin, raw_stage_b));
      AXD_CU_CK(cudaMalloc(&d_embd_raw_stage, raw_stage_b + 64));
    }
    if (d_token_embd_table != nullptr) {
      AXD_CU_CK(cudaMalloc(&d_prefill_tokens, mb * sizeof(int32_t)));
    }
    if (const char* dg = std::getenv("AXD_DISABLE_CUDA_GRAPH"); dg && dg[0] == '1') {
      cuda_graph_disabled = true;
    }
    if (const char* dg = std::getenv("VXD_DISABLE_CUDA_GRAPH"); dg && dg[0] == '1') {
      cuda_graph_disabled = true;
    }

    // Configure optional SM-Level Single-Launch Persistent Megakernel FFN Decode (`VX_PERSISTENT_DECODE`)
    persistent_decode_mode = 2;
    persistent_decode_det = cfg.deterministic || cfg.exact_fp32_fitq;
    if (const char* vm = std::getenv("VX_MODE"); vm && *vm) {
      std::string ms;
      for (const char* p = vm; *p; ++p) {
        if (!std::isspace(static_cast<unsigned char>(*p))) {
          ms.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
        }
      }
      if (ms == "reproducible" || ms == "exact") persistent_decode_det = true;
    }
    if (const char* pd = std::getenv("VX_PERSISTENT_DECODE"); pd && *pd) {
      std::string ps;
      for (const char* p = pd; *p; ++p) {
        if (!std::isspace(static_cast<unsigned char>(*p))) {
          ps.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
        }
      }
      if (ps == "0" || ps == "off" || ps == "false" || ps == "no") {
        persistent_decode_mode = 0;
      } else if (ps == "det" || ps == "deterministic") {
        persistent_decode_mode = 1;
        persistent_decode_det = true;
      } else if (ps == "1" || ps == "on" || ps == "true" || ps == "force") {
        persistent_decode_mode = 1;
      } else if (ps == "auto") {
        persistent_decode_mode = 2;
      }
    }
    layer_can_persistent_ffn.assign(static_cast<size_t>(spec.n_layer), 0u);
    if (persistent_decode_mode != 0 && !cfg.exact_fp32_fitq && cfg.allow_imma && !cfg.force_wmma_fp16 &&
        spec.norm_kind == model::NormKind::RMSNorm &&
        (spec.act == model::ActKind::SwiGLU || spec.act == model::ActKind::GeGLU) &&
        ((spec.n_embd & 127) == 0) && max_n_ff > 0 && ((max_n_ff & 127) == 0)) {
      const int cur_cc = kern::gpu::current_device_cc();
      std::vector<axd::kern::persistent::PersistentFfnLayerDesc> h_pdescs(static_cast<size_t>(spec.n_layer));
      bool any_persist = false;
      for (int l = stage.l_begin; l < stage.l_end; ++l) {
        const auto& ls = spec.layers[static_cast<size_t>(l)];
        const auto& rt = layers[static_cast<size_t>(l)];
        const bool is_atxq = vx::ggml_is_atxq(rt.ffn_type);
        const bool is_vxq = vx::ggml_is_vxq2(rt.ffn_type);
        if (!is_atxq && !is_vxq) continue;
        const int tier_idx = is_atxq ? ::xq::atxq::tier_index(static_cast<int>(rt.ffn_type))
                                     : ::xq::vxq::tier_index(static_cast<int>(rt.ffn_type));
        const bool tier_ok = (persistent_decode_mode == 1) ||
                             (persistent_decode_mode == 2 && cur_cc >= 80 && tier_idx >= 0 && tier_idx <= 5);
        if (!tier_ok) continue;
        if (!ls.has_post_ffn_norm && rt.d_layer_scalar == nullptr && rt.d_ffn_norm_bias == nullptr &&
            rt.ffn_homog_gated && (rt.ffn_type == rt.ffn_down_type) &&
            rt.n_vram == ls.n_ff && rt.n_vram > 0 && rt.n_dma == 0 && rt.n_cpu == 0 &&
            ((rt.n_vram & 127) == 0) &&
            rt.d_b_ffn_gate == nullptr && rt.d_b_ffn_up == nullptr && rt.d_b_ffn_down == nullptr &&
            rt.gu_vram_is_sp && rt.down_vram_is_sp &&
            rt.d_gu_vram_row_scales == nullptr && rt.d_down_vram_row_scales == nullptr &&
            rt.d_gate_up_vram != nullptr && rt.d_down_vram != nullptr) {
          axd::kern::persistent::PersistentFfnLayerDesc d{};
          d.norm_w = rt.d_ffn_norm;
          d.w_gate_up = rt.d_gate_up_vram;
          d.w_down = rt.d_down_vram;
          d.gate_scale2 = rt.gate_scale2;
          d.up_scale2 = rt.up_scale2;
          d.down_scale2 = rt.down_scale2;
          d.rms_eps = spec.rms_eps;
          h_pdescs[static_cast<size_t>(l)] = d;
          layer_can_persistent_ffn[static_cast<size_t>(l)] = 1u;
          any_persist = true;
        }
      }
      if (any_persist) {
        if (persistent_ws.allocate(spec.n_embd, max_n_ff, compute_stream, /*min_layer_slots=*/1) == cudaSuccess &&
            cudaMalloc(&d_persistent_ffn_descs,
                       h_pdescs.size() * sizeof(axd::kern::persistent::PersistentFfnLayerDesc)) == cudaSuccess) {
          AXD_CU_CK(cudaMemcpyAsync(
              d_persistent_ffn_descs, h_pdescs.data(),
              h_pdescs.size() * sizeof(axd::kern::persistent::PersistentFfnLayerDesc),
              cudaMemcpyHostToDevice, compute_stream));
        } else {
          (void)cudaGetLastError();
          persistent_ws.release();
          if (d_persistent_ffn_descs) {
            (void)cudaFree(d_persistent_ffn_descs);
            d_persistent_ffn_descs = nullptr;
          }
          std::fill(layer_can_persistent_ffn.begin(), layer_can_persistent_ffn.end(), 0u);
        }
      }
    }
  }

  void clear_decode_graphs() {
    for (auto& g : decode_graphs) {
      if (g.exec) (void)cudaGraphExecDestroy(g.exec);
    }
    decode_graphs.clear();
  }

  void cleanup() noexcept {
    (void)cudaSetDevice(cfg.device);
    if (compute_stream) (void)cudaStreamSynchronize(compute_stream);
    if (dma_stream) (void)cudaStreamSynchronize(dma_stream);
    kern::gpu::sync_prefill_overlap_stream(cfg.device);
    clear_decode_graphs();
    if (cpu_pool) {
      cpu_pool->wait();
      cpu_pool.reset();
    }
    auto cf = [](auto*& p) { if (p) { (void)cudaFree(p); p = nullptr; } };
    auto chf = [](auto*& p) { if (p) { (void)cudaFreeHost(p); p = nullptr; } };
    auto cev = [](cudaEvent_t& ev) { if (ev) { (void)cudaEventDestroy(ev); ev = nullptr; } };
    auto cst = [](cudaStream_t& st) { if (st) { (void)cudaStreamDestroy(st); st = nullptr; } };

    for (auto& rt : layers) {
      cf(rt.d_attn_norm); cf(rt.d_attn_norm_bias); cf(rt.d_q_norm); cf(rt.d_k_norm);
      cf(rt.d_post_attn_norm); cf(rt.d_ffn_norm); cf(rt.d_ffn_norm_bias); cf(rt.d_post_ffn_norm);
      cf(rt.d_layer_scalar); cf(rt.d_bq); cf(rt.d_bk); cf(rt.d_bv); cf(rt.d_bo);
      cf(rt.d_b_ffn_gate); cf(rt.d_b_ffn_up); cf(rt.d_b_ffn_down);
      cf(rt.d_rope_inv_freq_short); cf(rt.d_rope_inv_freq_long);
      cf(rt.d_qkvg); cf(rt.d_wq); cf(rt.d_wk); cf(rt.d_wv); cf(rt.d_wgate); cf(rt.d_wo);
      cf(rt.d_qkvg_row_scales); cf(rt.d_wq_row_scales); cf(rt.d_wk_row_scales);
      cf(rt.d_wv_row_scales); cf(rt.d_wgate_row_scales); cf(rt.d_wo_row_scales);
      cf(rt.d_k_cache); cf(rt.d_v_cache); cf(rt.d_k_scale); cf(rt.d_v_scale);
      cf(rt.d_k_qjl5); cf(rt.d_v_unit); cf(rt.d_xq_kv_mu_k); cf(rt.d_xq_kv_mu_v);
      cf(rt.d_gate_up_vram); cf(rt.d_gate_vram); cf(rt.d_up_vram); cf(rt.d_down_vram);
      cf(rt.d_gu_vram_row_scales); cf(rt.d_gate_vram_row_scales);
      cf(rt.d_up_vram_row_scales); cf(rt.d_down_vram_row_scales);
      cf(rt.d_gu_dma_row_scales); cf(rt.d_gate_dma_row_scales); cf(rt.d_up_dma_row_scales);
      cf(rt.d_gu_cpu_row_scales); cf(rt.d_gate_cpu_row_scales); cf(rt.d_up_cpu_row_scales);
      cf(rt.d_gate_cpu_router);
      if (rt.h_dma_cuda_host) {
        chf(rt.h_dma_slab);
      } else {
        if (rt.h_dma_registered && rt.h_dma_slab) (void)cudaHostUnregister(rt.h_dma_slab);
        if (rt.h_dma_slab) kern::cpu::free_numa_bytes(rt.h_dma_slab, rt.h_dma_alloc_bytes);
        rt.h_dma_slab = nullptr;
      }
      if (rt.h_pf_cuda_host) {
        chf(rt.h_pf_fitq_slab);
      } else {
        if (rt.h_pf_registered && rt.h_pf_fitq_slab) (void)cudaHostUnregister(rt.h_pf_fitq_slab);
        if (rt.h_pf_fitq_slab) kern::cpu::free_numa_bytes(rt.h_pf_fitq_slab, rt.h_pf_alloc_bytes);
        rt.h_pf_fitq_slab = nullptr;
      }
      for (auto& na : rt.numa_allocs) {
        if (na.cuda_registered && na.ptr) (void)cudaHostUnregister(na.ptr);
        if (na.ptr) kern::cpu::free_numa_bytes(na.ptr, na.bytes);
        na.ptr = nullptr;
      }
      rt.numa_allocs.clear();
      cf(rt.d_ple_gate); cf(rt.d_ple_proj); cf(rt.d_ple_post_norm);
      cf(rt.d_engram_wproj_f16); cf(rt.d_engram_wm); cf(rt.d_engram_wu);
      for (auto& vec : rt.lora) {
        for (auto& lp : vec) { cf(lp.d_A); cf(lp.d_B); }
        vec.clear();
      }
    }
    layers.clear();
    cf(d_output_norm); cf(d_output_norm_bias); cf(d_output_head); cf(d_head_row_scales);
    cf(d_ple_model_proj); cf(d_ple_proj_norm); cf(d_ple_tok); cf(d_ple_all); cf(d_ple_gate_buf);
    cf(d_split_val); cf(d_split_meta);
    cf(d_kv_f16_k_tmp); cf(d_kv_f16_v_tmp); cf(d_seq_linear_slots);
    cf(d_lora_tmp); cf(d_embd_pool);
    cf(d_engram_c); cf(d_engram_active);
    cf(d_block_tables_glob); cf(d_block_tables_swa);
    chf(h_bt_glob_pin); chf(h_bt_swa_pin);
    for (int i = 0; i < 2; ++i) {
      cf(d_dma_pingpong[i]);
      cf(d_pf_cpu_pingpong[i]);
      if (h_pf_stage_cuda_host[i]) {
        chf(h_pf_cpu_stage[i]);
      } else {
        if (h_pf_stage_registered[i] && h_pf_cpu_stage[i]) (void)cudaHostUnregister(h_pf_cpu_stage[i]);
        if (h_pf_cpu_stage[i]) kern::cpu::free_numa_bytes(h_pf_cpu_stage[i], h_pf_stage_alloc_bytes);
        h_pf_cpu_stage[i] = nullptr;
      }
      cev(ev_dma_ready[i]);
      cev(ev_dma_consumed[i]);
      cev(ev_pf_cpu_ready[i]);
      cev(ev_pf_cpu_consumed[i]);
    }
    cev(ev_x_ready);
    cev(ev_embd_raw_copied);
    embd_raw_pending = false;
    cf(d_x); cf(d_x_norm); cf(d_q); d_attn_out = nullptr;
    cf(d_k_raw); cf(d_v_raw); cf(d_attn_gate);
    cf(d_proj_tmp); cf(d_gate_buf); d_up_buf = nullptr; d_h_buf = nullptr;
    cf(d_gate_router_act); cf(d_ffn_accum); cf(d_logits); cf(d_argmax);
    cf(d_argmax_pval); cf(d_argmax_pidx);
    cf(d_top20_s1_val); cf(d_top20_s1_idx); cf(d_top20_val); cf(d_top20_idx);
    chf(h_top20_val_pin); chf(h_top20_idx_pin);
    gpu_sampler.free_all();
    cf(d_kv_commit_descs);
    cf(d_positions); cf(d_slots_swa); cf(d_slots_glob); cf(d_tree_mask);
    cf(d_vision_block_id); h_vision_block_id.clear();
    cf(d_batch_seqs_swa); cf(d_batch_seqs_glob); cf(d_tok_seq_id);
    cf(d_gather_rows); chf(h_gather_rows_pin);
    cf(d_batch_commit_src_swa); cf(d_batch_commit_dst_swa);
    cf(d_batch_commit_src_glob); cf(d_batch_commit_dst_glob);
    cf(d_gather_rows);
    chf(h_batch_seqs_swa_pin); chf(h_batch_seqs_glob_pin); chf(h_tok_seq_id_pin);
    chf(h_batch_commit_src_swa_pin); chf(h_batch_commit_dst_swa_pin);
    chf(h_batch_commit_src_glob_pin); chf(h_batch_commit_dst_glob_pin);
    chf(h_gather_rows_pin);
    cf(d_xq); cf(d_xq_ffn_in); cf(d_x_rot); cf(d_x_sum); cf(d_x_rot_f16); cf(d_act_f16); cf(d_w_full_f16);
    cf(d_x_done_cnt);
    cf(d_tap_bf16); d_tap_alloc_bytes = 0;
    cf(d_embd_raw_stage);
    cf(d_prefill_tokens);
    if (token_embd_device_alloc) {
      cf(d_token_embd_table);
      token_embd_device_alloc = false;
    } else {
      if (token_embd_host_registered && !h_token_embd.empty()) {
        (void)cudaHostUnregister(h_token_embd.data());
        token_embd_host_registered = false;
      }
      d_token_embd_table = nullptr;
    }
    cf(d_step_meta);
    chf(h_embd_raw_pin);
    chf(h_embd_stage_pin);
    chf(h_argmax_pin);
    chf(h_step_meta_pin);
    chf(h_positions_pin); h_positions_pin_cap = 0;
    chf(h_slots_swa_pin); chf(h_slots_glob_pin); chf(h_tree_mask_pin);
    chf(h_x_pin); d_x_pin_mapped = nullptr;
    chf(h_xq_pin); d_xq_pin_mapped = nullptr;
    if (h_x_ready_flag) {
      (void)cudaFreeHost(const_cast<uint32_t*>(h_x_ready_flag));
      h_x_ready_flag = nullptr;
      d_x_ready_flag = nullptr;
    }
    chf(h_gate_act_pin); d_gate_act_mapped = nullptr;
    chf(h_y_cpu_mapped); d_y_cpu_mapped = nullptr;
    cev(pf_ev0);
    cev(pf_ev1);
    if (compute_stream) {
      kern::gpu::release_volta_splitk_scratch(cfg.device, compute_stream);
      kern::gpu::release_fitq_sp_scratch(compute_stream);
#if defined(CX_ARCH_PACK_HOPPER)
      vx::arch::hopper::release_hopper_fa3_splitkv_scratch(cfg.device, compute_stream);
#endif
    }
    persistent_ws.release();
    cf(d_persistent_ffn_descs);
    layer_can_persistent_ffn.clear();
    if (green_ctx.initialized()) {
      green_ctx.destroy();
      compute_stream = nullptr;
      dma_stream = nullptr;
    } else {
      cst(compute_stream);
      cst(dma_stream);
    }
  }

  ~GgufEngineImpl() {
    if (compute_stream) (void)cudaStreamSynchronize(compute_stream);
    if (dec_prof_enabled && dec_prof_steps > 0) {
      const char* names[15] = {
          "Embed", "AttnNorm+Rot", "QKV+Gate_Lin", "QKVPrep+KVWr",
          "FlashAttn_SWA", "FlashAttn_Glob", "AttnGate+Rot", "Wo_Lin",
          "PostNorm+Res", "FFNNorm+Rot", "GateUp_Lin", "SwiGLU+Rot",
          "Down_Lin", "LMHead_Lin", "Argmax/Top20"};
      double sum_ms = 0.0;
      for (int i = 0; i < 15; ++i) sum_ms += dec_prof_ms[i];
      std::fprintf(stderr, "[DEC-PROF] steps=%d last_M=%d avg=%.3f ms/step (sum=%.1f ms):\n",
                   dec_prof_steps, dec_prof_last_m, sum_ms / dec_prof_steps, sum_ms);
      for (int i = 0; i < 15; ++i) {
        std::fprintf(stderr, "  %-15s %7.3f ms/step (%5.1f%%)\n", names[i],
                     dec_prof_ms[i] / dec_prof_steps,
                     sum_ms > 0.0 ? (100.0 * dec_prof_ms[i] / sum_ms) : 0.0);
      }
    }
    cleanup();
  }

  bool can_gpu_gather_nvfp4_embd() const {
    return d_token_embd_table != nullptr &&
           ((vx::quant::nvfp4::is_nvfp4(static_cast<int>(embd_type)) && (spec.n_embd % 64 == 0)) ||
            (embd_type == static_cast<uint32_t>(vx::GgmlType::Q8_0) && (spec.n_embd % 32 == 0) &&
             (embd_rb == static_cast<size_t>(spec.n_embd / 32) * 34u)));
  }

  bool can_gpu_dequant_vtq_embd() const {
    return (((is_vtq_type(embd_type) || vx::quant::fitq::is_fitq(static_cast<int>(embd_type))) &&
             (spec.n_embd % 128 == 0)) ||
            (vx::quant::nvfp4::is_nvfp4(static_cast<int>(embd_type)) && (spec.n_embd % 64 == 0))) &&
           h_embd_raw_pin != nullptr && d_embd_raw_stage != nullptr;
  }

  void stage_embeddings_h2d_only(const int32_t* tokens, int M, bool& out_gpu_vtq_deq,
                                 float* d_x_override = nullptr, bool use_step_meta_tokens = false) {
    if (embd_raw_pending && ev_embd_raw_copied) {
      host_spin_wait_event(ev_embd_raw_copied);
      embd_raw_pending = false;
    }
    if (can_gpu_gather_nvfp4_embd() &&
        (use_step_meta_tokens || (d_prefill_tokens != nullptr && M <= max_batch))) {
      for (int m = 0; m < M; ++m) {
        const int32_t tid = tokens[m];
        if (tid < 0 || tid >= spec.n_vocab) vx::fail("HybridDenseEngine: token_id {} out of range [0, {})", tid, spec.n_vocab);
      }
      if (!use_step_meta_tokens) {
        AXD_CU_CK(cudaMemcpyAsync(d_prefill_tokens, tokens, static_cast<size_t>(M) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, compute_stream));
      }
      out_gpu_vtq_deq = true;
      return;
    }
    out_gpu_vtq_deq = can_gpu_dequant_vtq_embd();
    if (out_gpu_vtq_deq) {
      for (int m = 0; m < M; ++m) {
        const int32_t tid = tokens[m];
        if (tid < 0 || tid >= spec.n_vocab) vx::fail("HybridDenseEngine: token_id {} out of range [0, {})", tid, spec.n_vocab);
        std::memcpy(h_embd_raw_pin + static_cast<size_t>(m) * embd_rb,
                    h_token_embd.data() + static_cast<size_t>(tid) * embd_rb,
                    embd_rb);
      }
      AXD_CU_CK(cudaMemcpyAsync(d_embd_raw_stage, h_embd_raw_pin,
                                static_cast<size_t>(M) * embd_rb,
                                cudaMemcpyHostToDevice, compute_stream));
      AXD_CU_CK(cudaEventRecord(ev_embd_raw_copied, compute_stream));
      embd_raw_pending = true;
      return;
    }
    const bool use_pinned = (M <= max_decode_m && h_embd_stage_pin != nullptr);
    float* dst_base = use_pinned ? h_embd_stage_pin : h_embd_stage.data();
    for (int m = 0; m < M; ++m) {
      const int32_t tid = tokens[m];
      if (tid < 0 || tid >= spec.n_vocab) vx::fail("HybridDenseEngine: token_id {} out of range [0, {})", tid, spec.n_vocab);
      float* dst = dst_base + static_cast<size_t>(m) * spec.n_embd;
      vx::quant::dequant_row_scaled(embd_type, h_token_embd.data() + static_cast<size_t>(tid) * embd_rb,
                                    spec.n_embd, embd_scale2, dst);
      if (!spec.has_embed_norm && spec.embd_scale != 1.0f) {
        for (int i = 0; i < spec.n_embd; ++i) dst[i] *= spec.embd_scale;
      }
    }
    AXD_CU_CK(cudaMemcpyAsync(d_x_override ? d_x_override : d_x, dst_base,
                              static_cast<size_t>(M) * spec.n_embd * sizeof(float),
                              cudaMemcpyHostToDevice, compute_stream));
    if (use_pinned) {
      AXD_CU_CK(cudaEventRecord(ev_embd_raw_copied, compute_stream));
      embd_raw_pending = true;
    }
  }

  void run_embedding_gpu_ops(int M, bool gpu_vtq_deq, float* d_x_override = nullptr,
                             const int32_t* d_gather_toks = nullptr) {
    float* x_dst = d_x_override ? d_x_override : d_x;
    if (gpu_vtq_deq && d_gather_toks != nullptr && can_gpu_gather_nvfp4_embd()) {
      if (vx::quant::nvfp4::is_nvfp4(static_cast<int>(embd_type))) {
        (void)kern::nvfp4_gpu::launch_gather_dequant_nvfp4_embd_f32(
            compute_stream, d_token_embd_table, spec.n_vocab, d_gather_toks, M, spec.n_embd,
            embd_scale2, spec.embd_scale, spec.has_embed_norm, spec.rms_eps, x_dst);
        return;
      }
      if (embd_type == static_cast<uint32_t>(vx::GgmlType::Q8_0)) {
        const float pre_sc = (spec.has_embed_norm ? 1.0f : spec.embd_scale) * embd_scale2;
        k_gather_dequant_q8_0_embd_f32<<<static_cast<unsigned>(M), 256, 0, compute_stream>>>(
            d_token_embd_table, spec.n_vocab, embd_rb, d_gather_toks, M, spec.n_embd, pre_sc, x_dst);
        if (!spec.has_embed_norm) return;
        gpu_vtq_deq = false;
      }
    }
    if (gpu_vtq_deq) {
      const float pre_sc = spec.has_embed_norm ? 1.0f : spec.embd_scale;
      if (vx::quant::nvfp4::is_nvfp4(static_cast<int>(embd_type))) {
        (void)kern::nvfp4_gpu::launch_dequant_nvfp4_rows_f32(
            compute_stream, d_embd_raw_stage, M, spec.n_embd, embd_scale2, pre_sc, x_dst);
      } else if (is_vtq_type(embd_type)) {
        (void)kern::vtq_gpu::launch_dequant_vtq_rows_f32(
            compute_stream, embd_type, d_embd_raw_stage, M, spec.n_embd, pre_sc, x_dst);
      } else {
        (void)kern::gpu::launch_dequant_fitq_rows_f32(
            compute_stream, embd_type, d_embd_raw_stage, embd_rb, M, spec.n_embd, pre_sc, x_dst);
      }
    }
    if (spec.has_embed_norm) {
      // MuseGlimmerTextNormedEmbedding: weightless RMSNorm on input embeddings (`eps = rms_eps`), then optional `embd_scale`.
      kern::gpu::k_rmsnorm_rows<<<M, 256, 0, compute_stream>>>(
          x_dst, spec.n_embd, nullptr, spec.n_embd, spec.rms_eps, /*add_unit_offset=*/false,
          x_dst, spec.n_embd);
      if (spec.embd_scale != 1.0f) {
        const int tot = M * spec.n_embd;
        k_scale_f32_inplace<<<(tot + 255) / 256, 256, 0, compute_stream>>>(x_dst, tot, spec.embd_scale);
      }
    }
  }

  bool need_wmma_f16_rot(int M, uint32_t wtype = 0u) const {
    if (!use_wmma_fp16) return false;
    static const int skip_dead_rot = []() {
      const char* s = std::getenv("VX_SKIP_DEAD_ROT");
      return (s && s[0]) ? std::atoi(s) : 1;
    }();
    static const int vxq_m1_dp4a = []() {
      const char* s = std::getenv("VX_VXQ_M1_DP4A");
      return (s && s[0]) ? std::atoi(s) : 1;
    }();
    if (skip_dead_rot != 0 && M == 1 && cfg.allow_imma && !cfg.exact_fp32_fitq && !need_xq_fp32_fallback &&
        !any_offload_slice && !any_non_sp_gpu_slice && !any_non_xq_trellis && any_xq_v22) {
      const bool is_cc7 = (kern::gpu::current_device_cc() / 10) == 7;
      if (vx::ggml_is_txq(wtype) || (is_cc7 && vx::ggml_is_vxq2(wtype) && vxq_m1_dp4a != 0)) {
        return false;
      }
    }
    return true;
  }

  float* opt_x_rot_fp32() const {
    static const int skip_dead_rot = []() {
      const char* s = std::getenv("VX_SKIP_DEAD_ROT");
      return (s && s[0]) ? std::atoi(s) : 1;
    }();
    if (skip_dead_rot != 0 && cfg.allow_imma && !cfg.exact_fp32_fitq && !need_xq_fp32_fallback &&
        !any_offload_slice && !any_non_sp_gpu_slice && !any_non_xq_trellis && any_xq_v22) return nullptr;
    return d_x_rot;
  }

  float* opt_x_sum_fp32() const {
    static const int skip_dead_rot = []() {
      const char* s = std::getenv("VX_SKIP_DEAD_ROT");
      return (s && s[0]) ? std::atoi(s) : 1;
    }();
    if (skip_dead_rot != 0 && cfg.allow_imma && !cfg.exact_fp32_fitq && !need_xq_fp32_fallback &&
        !any_offload_slice && !any_non_sp_gpu_slice && !any_non_xq_trellis && any_xq_v22) return nullptr;
    return d_x_sum;
  }

  bool skip_int8_xq_for_sp() const {
    return use_wmma_fp16 && !cfg.exact_fp32_fitq && !any_non_sp_gpu_slice && !any_xq_v22;
  }

  void quant_fitq_act(const float* d_in, int ld, int M, int K, bool force_need_xq = false, bool vtq_r64 = false,
                      kern::gpu::FitqAct128* d_xq_out = nullptr, uint32_t wtype = 0u) {
    const bool f16_rot = need_wmma_f16_rot(M, wtype);
    const bool skip_i8_act = (!force_need_xq && skip_int8_xq_for_sp()) ||
                             (!vtq_r64 && !any_xq_v22 && f16_rot && (M >= 64) && ((spec.n_embd & 15) == 0) &&
                              ((max_q_dim & 15) == 0) && ((max_kv_dim & 15) == 0) &&
                              ((max_n_ff & 15) == 0) && ((spec.n_vocab & 15) == 0));
    kern::gpu::FitqAct128* xq_dst = d_xq_out ? d_xq_out : d_xq;
    kern::gpu::launch_quantize_fitq_act(compute_stream, d_in, ld, M, K,
                                        skip_i8_act ? nullptr : xq_dst,
                                        opt_x_rot_fp32(),
                                        opt_x_sum_fp32(),
                                        f16_rot ? d_x_rot_f16 : nullptr,
                                        vtq_r64,
                                        allow_adapair_mode);
  }

  void resolve_unpack_scratch(bool in_ffn_phase, void*& scratch_ptr, size_t& scratch_b) const {
    scratch_ptr = nullptr;
    scratch_b = 0;
    if (!cfg.exact_fp32_fitq && cfg.allow_imma) {
      // In FFN phase, d_q (2 * max_batch * max_q_dim * 4B) is 100% phase-disjoint and dead; on non-Volta
      // (!use_wmma_fp16, no async strip0 overlap), prefer whichever of d_w_full_f16 or d_q is larger so
      // tight-VRAM 16 GiB long-context runs (where d_w_full_f16 falls back to 16-64 MiB) still get a full
      // 128 MiB FP8 scratch slab for Down_Lin without shrinking m_chunk. (In Attn phase, keep d_w_full_f16
      // whenever allocated because packed_qkvg writes QKV directly into d_gate_buf.)
      if (!use_wmma_fp16 && in_ffn_phase && d_q != nullptr && q_attn_slab_bytes > w_full_f16_bytes) {
        scratch_ptr = static_cast<void*>(d_q);
        scratch_b = q_attn_slab_bytes;
      } else if (d_w_full_f16 != nullptr && w_full_f16_bytes > 0) {
        scratch_ptr = d_w_full_f16;
        scratch_b = w_full_f16_bytes;
      } else {
        scratch_ptr = in_ffn_phase ? static_cast<void*>(d_q) : static_cast<void*>(d_gate_buf);
        scratch_b = in_ffn_phase ? q_attn_slab_bytes : gate_up_slab_bytes;
      }
    }
  }

  bool can_pre_quant_ada_fp8_act(uint32_t weight_type, int N_out, int K_in, int M,
                                 bool in_ffn_phase, int max_k_cap, void*& sp_out) const {
    sp_out = nullptr;
#if defined(CX_ARCH_PACK_ADA)
    if (cfg.exact_fp32_fitq || !cfg.allow_imma || cfg.force_wmma_fp16) return false;
    if (!vx::quant::nvfp4::is_nvfp4(static_cast<int>(weight_type))) return false;
    if ((K_in & 127) != 0 || (max_k_cap > 0 && K_in > max_k_cap)) return false;
    size_t sb = 0;
    resolve_unpack_scratch(in_ffn_phase, sp_out, sb);
    if (sp_out == nullptr || sb == 0) return false;
    return vx::arch::ada::can_ada_nvfp4_fp8_pre_quant_a(N_out, K_in, M, sb, -1, compute_stream);
#else
    (void)weight_type; (void)N_out; (void)K_in; (void)M; (void)in_ffn_phase; (void)max_k_cap;
    return false;
#endif
  }

  static bool is_raw_f16_act_type(uint32_t t) {
    return vx::quant::nvfp4::is_nvfp4(static_cast<int>(t)) ||
           t == static_cast<uint32_t>(vx::GgmlType::MXFP4) ||
           t == static_cast<uint32_t>(vx::GgmlType::MXFP8) ||
           t == static_cast<uint32_t>(vx::GgmlType::Q8_0);
  }

  __half* pre_cast_f16_buf_for(uint32_t type, int M, int K) const {
    if (cfg.exact_fp32_fitq || !cfg.allow_imma || !is_raw_f16_act_type(type)) return nullptr;
    const bool is_q8_0_t = (type == static_cast<uint32_t>(vx::GgmlType::Q8_0));
    if (is_q8_0_t) {
      const int cur_cc = kern::gpu::current_device_cc();
      const bool q8_fused_tc_arch =
          kern::gpu::ggml_gpu::q8_tc_fused_enabled() &&
          (cur_cc == 70 || (cur_cc >= 80 && cur_cc != 90 && kern::gpu::ggml_gpu::q8_dp4a_enabled() &&
                            K <= kern::gpu::ggml_gpu::Q8_1ActScratch::kMaxK));
      const int min_q8_f16_m = q8_fused_tc_arch ? 129 : 17;
      if (M < min_q8_f16_m) return nullptr;
    }
#if defined(CX_ARCH_PACK_HOPPER)
    const bool q8s_active = is_q8_0_t && vx::arch::hopper::hopper_q8s_enabled();
    const int hopper_min_m = q8s_active ? 1 : 32;
    if (!cfg.force_wmma_fp16 && M >= hopper_min_m && (K & 127) == 0 && kern::gpu::current_device_cc() == 90) {
      const size_t min_scratch_b =
          (d_w_full_f16 != nullptr && w_full_f16_bytes > 0)
              ? w_full_f16_bytes
              : ((d_q != nullptr && d_gate_buf != nullptr)
                     ? std::min(q_attn_slab_bytes, gate_up_slab_bytes)
                     : size_t(0));
      if ((q8s_active || min_scratch_b > 0) &&
          vx::arch::hopper::hopper_can_skip_f16_cast(
              type, M, K, min_scratch_b, /*is_sp_known_false=*/!q8s_active, compute_stream)) {
        return nullptr;
      }
    }
#endif
#if defined(CX_ARCH_PACK_ADA)
    const bool is_nvfp4_t = vx::quant::nvfp4::is_nvfp4(static_cast<int>(type));
    const bool is_mxfp8_t = (type == static_cast<uint32_t>(vx::GgmlType::MXFP8));
    if (!cfg.force_wmma_fp16 && (K & 127) == 0 &&
        (is_nvfp4_t
             ? vx::arch::ada::device_uses_ada_nvfp4_fp8_for_m(M, -1, compute_stream)
             : (is_mxfp8_t && M >= 16 && vx::arch::ada::device_uses_ada_fp8_gemm(-1, compute_stream)))) {
      return nullptr;
    }
#endif
    __half* raw_buf = use_wmma_fp16 ? d_x_rot_f16 : d_act_f16;
    if (raw_buf != nullptr && static_cast<size_t>(M) * static_cast<size_t>(K) <= act_f16_cap_elems) {
      return raw_buf;
    }
    return nullptr;
  }

  void linear_gpu_segs(uint32_t type, const uint8_t* d_w, size_t rb, int N, int K,
                       const float* d_in, int ld, int M, const kern::gpu::OutSeg4& out_segs,
                       bool accumulate, bool in_ffn_phase, bool fitq_sp,
                       const kern::gpu::FitqAct128* d_xq_override = nullptr,
                       const __half* pre_cast_f16 = nullptr,
                       bool pre_quant_ada_fp8 = false) {
    void* scratch_ptr = nullptr;
    size_t scratch_b = 0;
    resolve_unpack_scratch(in_ffn_phase, scratch_ptr, scratch_b);
    const __half* act_f16 = need_wmma_f16_rot(M, type) ? d_x_rot_f16 : nullptr;
    bool act_f16_unrotated = false;
    const bool is_nvfp4_t = vx::quant::nvfp4::is_nvfp4(static_cast<int>(type));
    const bool is_mxfp8_t = (type == static_cast<uint32_t>(vx::GgmlType::MXFP8));
    const bool needs_raw_f16 = is_nvfp4_t || is_mxfp8_t ||
                               (type == static_cast<uint32_t>(vx::GgmlType::MXFP4));
    if (needs_raw_f16) {
      act_f16 = nullptr;
      if (!cfg.exact_fp32_fitq && cfg.allow_imma) {
        bool direct_fp8_from_f32 = false;
#if defined(CX_ARCH_PACK_HOPPER)
        if (!cfg.force_wmma_fp16 && M >= 32 && (K & 127) == 0 &&
            scratch_ptr != nullptr && scratch_b > 0 &&
            kern::gpu::current_device_cc() == 90 &&
            vx::arch::hopper::hopper_can_skip_f16_cast(
                type, M, K, scratch_b, /*is_sp_known_false=*/!fitq_sp, compute_stream)) {
          direct_fp8_from_f32 = true;
        }
#endif
#if defined(CX_ARCH_PACK_ADA)
        if (!direct_fp8_from_f32 && !cfg.force_wmma_fp16 && (K & 127) == 0 &&
            scratch_ptr != nullptr && scratch_b > 0 &&
            (is_nvfp4_t
                 ? vx::arch::ada::device_uses_ada_nvfp4_fp8_for_m(M, -1, compute_stream)
                 : (is_mxfp8_t && M >= 16 && vx::arch::ada::device_uses_ada_fp8_gemm(-1, compute_stream)))) {
          direct_fp8_from_f32 = true;
        }
#endif
        if (!direct_fp8_from_f32) {
          if (pre_cast_f16 != nullptr) {
            act_f16 = pre_cast_f16;
            act_f16_unrotated = true;
          } else {
            __half* raw_buf = use_wmma_fp16 ? d_x_rot_f16 : d_act_f16;
            if (raw_buf != nullptr &&
                static_cast<size_t>(M) * static_cast<size_t>(K) <= act_f16_cap_elems) {
              kern::nvfp4_gpu::launch_cast_f32_to_f16_rows(compute_stream, d_in, ld, M, K, raw_buf);
              act_f16 = raw_buf;
              act_f16_unrotated = true;
            }
          }
        }
      }
    }
    const int imma4_mode = kern::gpu::fitq_sp_imma4_env_mode();
    const bool allow_imma4 =
        cur_prefill_imma4 && (M >= 65) && (imma4_mode > 0) &&
        (in_ffn_phase || (imma4_mode >= 3) || (imma4_mode >= 2 && N < 65536));
    static const int decode_1t_ffn_cfg = []() {
      if (const char* s = std::getenv("BXD_W4A4_DECODE_2T_FFN"); s && std::atoi(s) != 0) return 0;
      if (const char* s = std::getenv("BXD_W4A4_DECODE_1T_FFN"); s && *s) return (std::atoi(s) != 0) ? 2 : 0;
      if (const char* s = std::getenv("VXD_W4A4_DECODE_1T_FFN"); s && *s) return (std::atoi(s) != 0) ? 2 : 0;
      return 1;
    }();
    const bool use_1t_ffn = (decode_1t_ffn_cfg == 2) || (decode_1t_ffn_cfg == 1 && M > 64);
    const bool prefer_two_term = (!in_ffn_phase) || (!cur_prefill_imma4 && !use_1t_ffn);
    // Prefix hits may shrink prefill to one row. Use the same conversion
    // and K reduction for short tails and batched prompts.
    if (stable_q4k_batch && prompt_rows && d_w != d_output_head && cfg.allow_imma &&
        type == static_cast<uint32_t>(vx::GgmlType::Q4_K) &&
        kern::gpu::ggml_gpu::q4k_tc::supported(d_w, rb, N, K, d_in, ld, M)) {
      const auto sc = kern::gpu::get_volta_splitk_scratch(compute_stream);
      if (sc.d_ws && sc.d_cnt && sc.ws_elems >= kern::gpu::ggml_gpu::q4k_tc::ws_floats(K) &&
          kern::gpu::ggml_gpu::q4k_tc::launch(compute_stream, d_w, rb, N, K, d_in, ld, M,
                                              out_segs, accumulate, sc.d_ws, sc.d_cnt)) return;
    }
    // The staged Q4_K path rounds dequantized weights before the dot product.
    // Match single-token decode by accumulating code and offset terms separately.
    // Eight warps each cover four outputs, reusing weights across up to four tokens.
    if ((match_q4k_decode ||
         (stable_q4k_batch && !long_prompt && !axd::spec::dflash2::volta_q4k_tc(true))) &&
        type == static_cast<uint32_t>(vx::GgmlType::Q4_K) &&
        M >= 3 && N > 0 && K > 0 && K % 256 == 0 && ld % 4 == 0 && rb % 16 == 0 &&
        reinterpret_cast<uintptr_t>(d_in) % 16 == 0 && reinterpret_cast<uintptr_t>(d_w) % 16 == 0 &&
        !cfg.exact_fp32_fitq && kern::gpu::current_device_cc() == 70) {
      for (int row = 0; row < M; row += 4) {
        kern::gpu::ggml_gpu::k_q4k_fast_gemv_direct<4, 4, 2, kern::gpu::OutSeg4>
            <<<(N + 31) / 32, 256, 0, compute_stream>>>(
                d_w, rb, N, K, d_in + static_cast<size_t>(row) * ld, ld, std::min(4, M - row),
                row, out_segs, accumulate);
      }
      return;
    }
    const bool allow_volta_q4k_tc = !kv_fp4 && (kv_xq_bits == 0) && axd::spec::dflash2::volta_q4k_tc(kv_int8);
    const bool allow_volta_q4k_mmq = !kv_fp4 && (kv_xq_bits == 0) && axd::spec::dflash2::volta_q4k_mmq(kv_int8);
    if (!needs_raw_f16 && kern::gpu::ggml_gpu::is_standard_ggml_gpu_type(type)) {
      act_f16 = nullptr;
      const bool is_q8_0_t = (type == static_cast<uint32_t>(vx::GgmlType::Q8_0));
      const bool is_fast_kquant_t =
          (type == static_cast<uint32_t>(vx::GgmlType::Q4_K)) ||
          (type == static_cast<uint32_t>(vx::GgmlType::Q5_K)) ||
          (type == static_cast<uint32_t>(vx::GgmlType::Q6_K)) ||
          (type == static_cast<uint32_t>(vx::GgmlType::IQ4_XS)) ||
          (type == static_cast<uint32_t>(vx::GgmlType::IQ4_NL));
      const int cur_cc = kern::gpu::current_device_cc();
      const bool q8_fused_tc_arch =
          kern::gpu::ggml_gpu::q8_tc_fused_enabled() &&
          (cur_cc == 70 || (cur_cc >= 80 && cur_cc != 90 && kern::gpu::ggml_gpu::q8_dp4a_enabled() &&
                            K <= kern::gpu::ggml_gpu::Q8_1ActScratch::kMaxK));
      const int ggml_tc_min_m = is_q8_0_t ? (q8_fused_tc_arch ? 129 : 17) : (is_fast_kquant_t ? 33 : 16);
      const bool skip_for_volta_q4k =
          (type == static_cast<uint32_t>(vx::GgmlType::Q4_K)) &&
          (allow_volta_q4k_tc || allow_volta_q4k_mmq) &&
          cur_cc == 70;
      if (!cfg.exact_fp32_fitq && cfg.allow_imma && M >= ggml_tc_min_m &&
          !skip_for_volta_q4k && scratch_ptr != nullptr && scratch_b > 0) {
        bool direct_fp8_from_f32 = false;
#if defined(CX_ARCH_PACK_HOPPER)
        const int hopper_q8_min_m = fitq_sp ? 1 : 32;
        if (is_q8_0_t && !cfg.force_wmma_fp16 && M >= hopper_q8_min_m && (K & 127) == 0 &&
            out_segs.row_scales == nullptr &&
            cur_cc == 90 &&
            vx::arch::hopper::hopper_can_skip_f16_cast(
                type, M, K, scratch_b, /*is_sp_known_false=*/!fitq_sp, compute_stream)) {
          direct_fp8_from_f32 = true;
        }
#endif
        if (!direct_fp8_from_f32) {
          if (pre_cast_f16 != nullptr) {
            act_f16 = pre_cast_f16;
            act_f16_unrotated = true;
          } else {
            __half* raw_buf = use_wmma_fp16 ? d_x_rot_f16 : d_act_f16;
            const size_t cast_elems = static_cast<size_t>(M) * static_cast<size_t>(K);
            if (raw_buf != nullptr && cast_elems <= act_f16_cap_elems) {
              const auto raw_lo = reinterpret_cast<uintptr_t>(raw_buf);
              const auto raw_hi = raw_lo + cast_elems * sizeof(__half);
              const auto scr_lo = reinterpret_cast<uintptr_t>(scratch_ptr);
              const auto scr_hi = scr_lo + scratch_b;
              if (raw_hi <= scr_lo || scr_hi <= raw_lo) {
                kern::nvfp4_gpu::launch_cast_f32_to_f16_rows(compute_stream, d_in, ld, M, K, raw_buf);
                act_f16 = raw_buf;
                act_f16_unrotated = true;
              }
            }
          }
        }
      }
    }
    kern::gpu::launch_dense_linear_segs_cuda(
        compute_stream, type, d_w, rb, N, K,
        d_in, ld, d_xq_override ? d_xq_override : d_xq, opt_x_rot_fp32(), opt_x_sum_fp32(), M, out_segs,
        accumulate, cfg.exact_fp32_fitq, cfg.allow_imma,
        act_f16,
        cfg.force_wmma_fp16, scratch_ptr, scratch_b, fitq_sp,
        prefer_two_term, false, allow_adapair_mode, allow_imma4, pre_quant_ada_fp8,
        allow_volta_q4k_tc, allow_volta_q4k_mmq, act_f16_unrotated);
  }

  void linear_gpu(uint32_t type, const uint8_t* d_w, size_t rb, int N, int K,
                  const float* d_in, int ld, int M, float* d_out, int ldy, bool accumulate,
                  bool in_ffn_phase = false, bool fitq_sp = false,
                  const kern::gpu::FitqAct128* d_xq_override = nullptr,
                  float out_scale = 1.0f,
                  const __half* pre_cast_f16 = nullptr,
                  bool pre_quant_ada_fp8 = false,
                  const float* row_scales = nullptr) {
    linear_gpu_segs(type, d_w, rb, N, K, d_in, ld, M, kern::gpu::OutSeg4::single(d_out, N, ldy, out_scale, row_scales),
                    accumulate, in_ffn_phase, fitq_sp, d_xq_override, pre_cast_f16, pre_quant_ada_fp8);
  }

  void maybe_prefetch_vtq_strip0(uint32_t type, const uint8_t* d_w, int N_total, int K,
                                 int first_seg_rows, bool is_qp, bool is_prefill_chunk, int M) {
    if (!is_prefill_chunk || !use_wmma_fp16 || cfg.exact_fp32_fitq || !cfg.allow_imma) return;
    if (d_w_full_f16 == nullptr || w_full_f16_bytes == 0) return;
    if (is_vtq_type(type)) {
      if (M < kern::gpu::vtq_unpack_min_m_for_device(is_qp)) return;
      kern::gpu::prefetch_vtq_strip0_cuda(compute_stream, type, d_w, N_total, K, first_seg_rows,
                                          d_w_full_f16, w_full_f16_bytes, is_qp);
    } else if (vx::quant::nvfp4::is_nvfp4(static_cast<int>(type))) {
      if (M < 32) return;
      kern::gpu::prefetch_nvfp4_strip0_cuda(compute_stream, d_w, N_total, K, first_seg_rows,
                                            d_w_full_f16, w_full_f16_bytes, is_qp);
    }
  }

  void apply_norm_rows(const float* d_in, const float* d_w, const float* d_b, int M,
                       float* d_out, float* d_mapped = nullptr, __half* d_out_f16 = nullptr) {
    if (spec.norm_kind == model::NormKind::LayerNorm) {
      kern::gpu::k_layernorm_rows<<<M, 256, 0, compute_stream>>>(
          d_in, spec.n_embd, d_w, d_b, spec.n_embd, spec.rms_eps, d_out, spec.n_embd,
          d_mapped, d_mapped ? spec.n_embd : 0);
    } else {
      kern::gpu::launch_rmsnorm_rows(
          compute_stream, d_in, spec.n_embd, d_w, spec.n_embd, M,
          spec.rms_eps, spec.norm_add_unit_offset, d_out, spec.n_embd,
          d_mapped, d_mapped ? spec.n_embd : 0, d_out_f16);
    }
  }

  void add_bias_rows(float* d_y, int ldy, const float* d_bias, int M, int cols) {
    if (!d_bias || M <= 0 || cols <= 0) return;
    const int tot = M * cols;
    kern::gpu::k_add_bias_rows<<<(tot + 255) / 256, 256, 0, compute_stream>>>(d_y, ldy, d_bias, M, cols);
  }

  void apply_lora_target(const LayerRuntime& rt, model::LoraTarget tgt,
                         const float* d_in, int ldin, int M, float* d_out, int ldout,
                         int col_off = 0, int col_len = 0, int row_off = 0, int row_len = 0) {
    const auto& vec = rt.lora[static_cast<size_t>(tgt)];
    if (vec.empty() || !d_lora_tmp) return;
    for (const auto& lp : vec) {
      const int eff_in = (col_len > 0) ? col_len : lp.in_dim;
      const int eff_out = (row_len > 0) ? row_len : lp.out_dim;
      const float* d_a = lp.d_A + col_off;
      const float* d_b = lp.d_B + static_cast<size_t>(row_off) * lp.rank;
      kern::gpu::launch_lora_add(compute_stream, d_in, ldin, d_a, d_b, d_lora_tmp,
                                 M, lp.rank, eff_in, eff_out, lp.scale, d_out, ldout, lp.in_dim);
    }
  }

  void run_gpu_ffn_vram_slice(const model::LayerSpec& ls, const LayerRuntime& rt, int M, bool pre_rotated,
                              bool is_prefill_chunk = false,
                              float* d_down_out_override = nullptr, bool down_accumulate = false,
                              kern::gpu::FitqAct128* d_xq_in = nullptr,
                              const __half* gu_pre_f16 = nullptr,
                              bool gu_pre_ada_fp8 = false) {
    if (!rt.ffn_homog_gated) {
      run_gpu_ffn_hetero_slice(ls, rt, rt.d_gate_vram, rt.d_up_vram, rt.d_down_vram,
                               rt.rb_down_vram, 0, rt.n_vram, M, down_accumulate,
                               /*gate_is_sp=*/false, /*down_is_sp=*/rt.down_vram_is_sp, d_down_out_override,
                               rt.d_gate_vram_row_scales, rt.d_up_vram_row_scales, rt.d_down_vram_row_scales);
      return;
    }
    const bool is_fq = is_trellis128_type(rt.ffn_type);
    const bool is_vtq = is_vtq_type(rt.ffn_type);
    if (is_fq && !pre_rotated) {
      quant_fitq_act(d_x_norm, spec.n_embd, M, spec.n_embd,
                     /*force_need_xq=*/(d_xq_in != nullptr && d_xq_in != d_xq), is_vtq, d_xq_in);
    }
    kern::gpu::OutSeg4 gu_segs;
    gu_segs.y[0] = d_gate_buf;
    gu_segs.end_row[0] = rt.n_vram;
    gu_segs.ldy[0] = rt.n_vram;
    gu_segs.scale[0] = rt.gate_scale2;
    gu_segs.y[1] = d_up_buf;
    gu_segs.end_row[1] = 2 * rt.n_vram;
    gu_segs.ldy[1] = rt.n_vram;
    gu_segs.scale[1] = rt.up_scale2;
    gu_segs.row_scales = rt.d_gu_vram_row_scales;
    gu_segs.nseg = 2;
    linear_gpu_segs(rt.ffn_type, rt.d_gate_up_vram, rt.rb_gu, 2 * rt.n_vram, spec.n_embd,
                    d_x_norm, spec.n_embd, M, gu_segs, false, true, rt.gu_vram_is_sp, d_xq_in, gu_pre_f16, gu_pre_ada_fp8);
    if (rt.has_ffn_in_lora) {
      apply_lora_target(rt, model::LoraTarget::FfnGate, d_x_norm, spec.n_embd, M, d_gate_buf, rt.n_vram, 0, 0, 0, rt.n_vram);
      apply_lora_target(rt, model::LoraTarget::FfnUp, d_x_norm, spec.n_embd, M, d_up_buf, rt.n_vram, 0, 0, 0, rt.n_vram);
    }

    const bool is_fq_down = is_trellis128_type(rt.ffn_down_type);
    const bool is_vtq_down = is_vtq_type(rt.ffn_down_type);
    maybe_prefetch_vtq_strip0(rt.ffn_down_type, rt.d_down_vram, spec.n_embd, rt.n_vram,
                              spec.n_embd, rt.down_vram_is_sp, is_prefill_chunk, M);

    __half* h_f16 = nullptr;
    bool pre_quant_ada_fp8 = false;
    if (is_fq_down && (rt.n_vram % 128 == 0)) {
#if defined(CX_ARCH_PACK_ADA)
      if (is_vtq_down && rt.down_vram_is_sp && allow_adapair_mode && !rt.has_ffn_dn_lora &&
          !cfg.exact_fp32_fitq && cfg.allow_imma && !cfg.force_wmma_fp16 && ((spec.n_embd & 7) == 0)) {
        void* sp = nullptr;
        size_t sb = 0;
        resolve_unpack_scratch(/*in_ffn_phase=*/true, sp, sb);
        if (sp != nullptr &&
            vx::arch::ada::can_ada_vtq_fp8_pre_quant_a(spec.n_embd, rt.n_vram, M, sb, -1, compute_stream)) {
          kern::gpu::drain_prefill_overlap_if_pending(compute_stream, sp);
          vx::arch::ada::launch_ada_glu_rot128_quantize_adapair_e4m3_128_sm89(
              compute_stream, d_gate_buf, d_up_buf, M, rt.n_vram, spec.act == model::ActKind::GeGLU, sp);
          pre_quant_ada_fp8 = true;
        }
      }
#endif
      if (!pre_quant_ada_fp8) {
        const bool need_xq = !skip_int8_xq_for_sp();
        kern::gpu::launch_glu_and_fitq_act(
            compute_stream, d_gate_buf, d_up_buf, M, rt.n_vram, spec.act == model::ActKind::GeGLU,
            rt.has_ffn_dn_lora ? d_h_buf : nullptr, need_xq ? d_xq : nullptr,
            opt_x_rot_fp32(),
            opt_x_sum_fp32(),
            need_wmma_f16_rot(M, rt.ffn_down_type) ? d_x_rot_f16 : nullptr,
            is_vtq_down, allow_adapair_mode);
      }
    } else {
#if defined(CX_ARCH_PACK_ADA)
      if (!is_fq_down && !rt.has_ffn_dn_lora && !cfg.exact_fp32_fitq && cfg.allow_imma && !cfg.force_wmma_fp16 &&
          vx::quant::nvfp4::is_nvfp4(static_cast<int>(rt.ffn_down_type)) && ((rt.n_vram & 127) == 0)) {
        void* sp = nullptr;
        size_t sb = 0;
        resolve_unpack_scratch(/*in_ffn_phase=*/true, sp, sb);
        if (sp != nullptr &&
            vx::arch::ada::can_ada_nvfp4_fp8_pre_quant_a(spec.n_embd, rt.n_vram, M, sb, -1, compute_stream)) {
          kern::gpu::drain_prefill_overlap_if_pending(compute_stream, sp);
          vx::arch::ada::launch_ada_glu_quantize_act_e4m3_128_sm89(
              compute_stream, d_gate_buf, d_up_buf, M, rt.n_vram, spec.act == model::ActKind::GeGLU, sp);
          pre_quant_ada_fp8 = true;
        }
      }
#endif
      if (!pre_quant_ada_fp8) {
        const int tot = M * rt.n_vram;
        h_f16 = (!is_fq_down) ? pre_cast_f16_buf_for(rt.ffn_down_type, M, rt.n_vram) : nullptr;
        const bool need_h_f32 = is_fq_down || (h_f16 == nullptr) || rt.has_ffn_dn_lora ||
                                (rt.ffn_down_type == static_cast<uint32_t>(vx::GgmlType::Q8_0)) ||
                                cfg.exact_fp32_fitq || !cfg.allow_imma || ((rt.n_vram & 63) != 0);
        kern::gpu::launch_glu_activate(
            compute_stream, d_gate_buf, d_up_buf, tot, spec.act == model::ActKind::GeGLU,
            need_h_f32 ? d_h_buf : nullptr, h_f16);
        if (is_fq_down) quant_fitq_act(d_h_buf, rt.n_vram, M, rt.n_vram, /*force_need_xq=*/false, is_vtq_down, nullptr, rt.ffn_down_type);
      }
    }
    float* dn_dst = d_down_out_override ? d_down_out_override : d_ffn_accum;
    linear_gpu(rt.ffn_down_type, rt.d_down_vram, rt.rb_down_vram, spec.n_embd, rt.n_vram,
               d_h_buf, rt.n_vram, M, dn_dst, spec.n_embd, down_accumulate, true, rt.down_vram_is_sp,
               nullptr, rt.down_scale2, h_f16, pre_quant_ada_fp8, rt.d_down_vram_row_scales);
    if (rt.has_ffn_dn_lora) {
      apply_lora_target(rt, model::LoraTarget::FfnDown, d_h_buf, rt.n_vram, M, dn_dst, spec.n_embd, 0, rt.n_vram, 0, 0);
    }
  }

  void run_hetero_attn_qkvg(const model::LayerSpec& ls, const LayerRuntime& rt, int M) {
    enum class PrepKind : uint8_t { None = 0, Fitq = 1, Vtq = 2 };
    PrepKind prep = PrepKind::None;
    auto is_raw_f16_t = [](uint32_t t) -> bool {
      return vx::quant::nvfp4::is_nvfp4(static_cast<int>(t)) ||
             t == static_cast<uint32_t>(vx::GgmlType::MXFP4) ||
             t == static_cast<uint32_t>(vx::GgmlType::MXFP8);
    };
    auto run_proj = [&](uint32_t wt, const uint8_t* dw, size_t rb, int n_out, float* y_out, float sc2, const float* rsc = nullptr) {
      if (is_trellis128_type(wt) && (spec.n_embd % 128 == 0)) {
        const PrepKind want = is_vtq_type(wt) ? PrepKind::Vtq : PrepKind::Fitq;
        if (prep != want) {
          quant_fitq_act(d_x_norm, spec.n_embd, M, spec.n_embd, /*force_need_xq=*/true, want == PrepKind::Vtq);
          prep = want;
        }
      }
      linear_gpu(wt, dw, rb, n_out, spec.n_embd, d_x_norm, spec.n_embd, M, y_out, n_out, false, false, false, nullptr, sc2, nullptr, false, rsc);
      if ((is_raw_f16_t(wt) || kern::gpu::ggml_gpu::is_standard_ggml_gpu_type(wt)) && use_wmma_fp16) {
        // Raw FP16 cast inside linear_gpu_segs overwrites d_x_rot_f16 when use_wmma_fp16 is active.
        prep = PrepKind::None;
      }
    };
    run_proj(rt.wq_type, rt.d_wq, rt.rb_wq, ls.q_dim(), d_q, rt.wq_scale2, rt.d_wq_row_scales);
    run_proj(rt.wk_type, rt.d_wk, rt.rb_wk, ls.kv_dim(), d_k_raw, rt.wk_scale2, rt.d_wk_row_scales);
    if (!ls.k_eq_v) {
      run_proj(rt.wv_type, rt.d_wv, rt.rb_wv, ls.kv_dim(), d_v_raw, rt.wv_scale2, rt.d_wv_row_scales);
    }
    if (ls.has_attn_gate && rt.d_wgate) {
      run_proj(rt.wgate_type, rt.d_wgate, rt.rb_wgate, ls.q_dim(), d_attn_gate, rt.wgate_scale2, rt.d_wgate_row_scales);
    }
  }

  void run_gpu_ffn_hetero_slice(const model::LayerSpec& ls, const LayerRuntime& rt,
                                const uint8_t* d_gate, const uint8_t* d_up, const uint8_t* d_down,
                                size_t rb_down, int r0_slice, int n_slice, int M, bool accumulate,
                                bool gate_is_sp = false, bool down_is_sp = false, float* d_out_override = nullptr,
                                const float* gate_rs = nullptr, const float* up_rs = nullptr, const float* down_rs = nullptr) {
    if (ls.has_ffn_gate) {
      if (is_trellis128_type(rt.ffn_gate_type) && (spec.n_embd % 128 == 0)) {
        quant_fitq_act(d_x_norm, spec.n_embd, M, spec.n_embd, /*force_need_xq=*/true, is_vtq_type(rt.ffn_gate_type));
      }
      linear_gpu(rt.ffn_gate_type, d_gate, rt.rb_gate, n_slice, spec.n_embd,
                 d_x_norm, spec.n_embd, M, d_gate_buf, n_slice, false, true, gate_is_sp, nullptr, rt.gate_scale2,
                 nullptr, false, gate_rs);
      if (rt.d_b_ffn_gate) add_bias_rows(d_gate_buf, n_slice, rt.d_b_ffn_gate + r0_slice, M, n_slice);
      if (rt.has_ffn_in_lora) {
        apply_lora_target(rt, model::LoraTarget::FfnGate, d_x_norm, spec.n_embd, M, d_gate_buf, n_slice, 0, 0, r0_slice, n_slice);
      }
    }
    if (is_trellis128_type(rt.ffn_up_type) && (spec.n_embd % 128 == 0)) {
      quant_fitq_act(d_x_norm, spec.n_embd, M, spec.n_embd, /*force_need_xq=*/true, is_vtq_type(rt.ffn_up_type));
    }
    linear_gpu(rt.ffn_up_type, d_up, rt.rb_up, n_slice, spec.n_embd,
               d_x_norm, spec.n_embd, M, d_up_buf, n_slice, false, true, false, nullptr, rt.up_scale2,
               nullptr, false, up_rs);
    if (rt.d_b_ffn_up) add_bias_rows(d_up_buf, n_slice, rt.d_b_ffn_up + r0_slice, M, n_slice);
    if (rt.has_ffn_in_lora) {
      apply_lora_target(rt, model::LoraTarget::FfnUp, d_x_norm, spec.n_embd, M, d_up_buf, n_slice, 0, 0, r0_slice, n_slice);
    }

    const int tot = M * n_slice;
    if (ls.has_ffn_gate) {
      kern::gpu::launch_glu_activate(compute_stream,
          d_gate_buf, d_up_buf, tot, spec.act == model::ActKind::GeGLU, d_h_buf);
    } else {
      const int act_mode = (spec.act == model::ActKind::GELU || spec.act == model::ActKind::GeGLU)
                               ? 0
                               : ((spec.act == model::ActKind::ReLU) ? 2 : 1);
      kern::gpu::k_mlp_activate_nongated<<<(tot + 255) / 256, 256, 0, compute_stream>>>(
          d_up_buf, tot, act_mode, d_h_buf);
    }
    if (is_trellis128_type(rt.ffn_down_type) && (n_slice % 128 == 0)) {
      quant_fitq_act(d_h_buf, n_slice, M, n_slice, /*force_need_xq=*/true, is_vtq_type(rt.ffn_down_type));
    }
    float* dn_dst = d_out_override ? d_out_override : d_ffn_accum;
    linear_gpu(rt.ffn_down_type, d_down, rb_down, spec.n_embd, n_slice, d_h_buf, n_slice, M,
               dn_dst, spec.n_embd, accumulate, true, down_is_sp, nullptr, rt.down_scale2, nullptr, false,
               down_rs ? down_rs : rt.d_down_vram_row_scales);
    if (rt.has_ffn_dn_lora) {
      apply_lora_target(rt, model::LoraTarget::FfnDown, d_h_buf, n_slice, M, dn_dst, spec.n_embd, r0_slice, n_slice, 0, 0);
    }
  }

  void run_gpu_ffn_sp_slice(uint32_t type, const uint8_t* d_gu_sp, const uint8_t* d_down_sp,
                            size_t rb_gu, size_t rb_down, int n_slice, int M,
                            const kern::gpu::FitqAct128* d_xq_in, bool accumulate,
                            float* d_out_override = nullptr,
                            float gate_scale2 = 1.0f, float up_scale2 = 1.0f, float down_scale2 = 1.0f,
                            const float* gu_row_scales = nullptr, const float* down_row_scales = nullptr) {
    const bool is_fq = is_trellis128_type(type);
    const bool is_vtq = is_vtq_type(type);
    const bool reuse_xq_in = (d_xq_in != nullptr) && !cfg.exact_fp32_fitq && !need_xq_fp32_fallback && !use_wmma_fp16;
    if (is_fq && !reuse_xq_in && (spec.n_embd % 128 == 0)) {
      quant_fitq_act(d_x_norm, spec.n_embd, M, spec.n_embd, /*force_need_xq=*/true, is_vtq);
    }
    kern::gpu::OutSeg4 gu_segs;
    gu_segs.y[0] = d_gate_buf;
    gu_segs.end_row[0] = n_slice;
    gu_segs.ldy[0] = n_slice;
    gu_segs.scale[0] = gate_scale2;
    gu_segs.y[1] = d_up_buf;
    gu_segs.end_row[1] = 2 * n_slice;
    gu_segs.ldy[1] = n_slice;
    gu_segs.scale[1] = up_scale2;
    gu_segs.row_scales = gu_row_scales;
    gu_segs.nseg = 2;
    linear_gpu_segs(type, d_gu_sp, rb_gu, 2 * n_slice, spec.n_embd,
                    d_x_norm, spec.n_embd, M, gu_segs, false, true, /*fitq_sp=*/true,
                    reuse_xq_in ? d_xq_in : nullptr);

    if (is_fq && (n_slice % 128 == 0)) {
      kern::gpu::launch_glu_and_fitq_act(
          compute_stream, d_gate_buf, d_up_buf, M, n_slice, spec.act == model::ActKind::GeGLU,
          nullptr, d_xq,
          d_x_rot,
          d_x_sum,
          need_wmma_f16_rot(M) ? d_x_rot_f16 : nullptr,
          is_vtq, allow_adapair_mode);
    } else {
      const int tot = M * n_slice;
      kern::gpu::launch_glu_activate(compute_stream,
          d_gate_buf, d_up_buf, tot, spec.act == model::ActKind::GeGLU, d_h_buf);
      if (is_fq) quant_fitq_act(d_h_buf, n_slice, M, n_slice, /*force_need_xq=*/true, is_vtq);
    }
    linear_gpu(type, d_down_sp, rb_down, spec.n_embd, n_slice,
               d_h_buf, n_slice, M, d_out_override ? d_out_override : d_ffn_accum,
               spec.n_embd, accumulate, true, /*fitq_sp=*/true, nullptr, down_scale2, nullptr, false, down_row_scales);
  }

  void run_gpu_ffn_slice(uint32_t type, const uint8_t* d_gate, const uint8_t* d_up, const uint8_t* d_down,
                         size_t rb_gu, size_t rb_down, int n_slice, int M, bool accumulate,
                         bool gate_is_sp = false, float* d_out_override = nullptr,
                         float gate_scale2 = 1.0f, float up_scale2 = 1.0f, float down_scale2 = 1.0f,
                         const float* gate_rs = nullptr, const float* up_rs = nullptr, const float* down_rs = nullptr) {
    const bool is_fq = is_trellis128_type(type);
    const bool is_vtq = is_vtq_type(type);
    if (is_fq && (spec.n_embd % 128 == 0)) {
      quant_fitq_act(d_x_norm, spec.n_embd, M, spec.n_embd, /*force_need_xq=*/true, is_vtq);
    }
    linear_gpu(type, d_gate, rb_gu, n_slice, spec.n_embd, d_x_norm, spec.n_embd, M, d_gate_buf, n_slice, false, true, gate_is_sp, nullptr, gate_scale2, nullptr, false, gate_rs);
    linear_gpu(type, d_up, rb_gu, n_slice, spec.n_embd, d_x_norm, spec.n_embd, M, d_up_buf, n_slice, false, true, false, nullptr, up_scale2, nullptr, false, up_rs);

    const int tot = M * n_slice;
    kern::gpu::launch_glu_activate(compute_stream,
        d_gate_buf, d_up_buf, tot, spec.act == model::ActKind::GeGLU, d_h_buf);

    if (is_fq && (n_slice % 128 == 0)) {
      quant_fitq_act(d_h_buf, n_slice, M, n_slice, /*force_need_xq=*/true, is_vtq);
    }
    linear_gpu(type, d_down, rb_down, spec.n_embd, n_slice, d_h_buf, n_slice, M,
               d_out_override ? d_out_override : d_ffn_accum, spec.n_embd, accumulate, true, false, nullptr, down_scale2, nullptr, false, down_rs);
  }

  void stage_cpu_stripes_for_prefill(const LayerRuntime& rt, int pp) {
    uint8_t* dst = h_pf_cpu_stage[pp];
    for (const auto& cs : rt.cpu_stripes) {
      const int p1_len = cs.p1_r1 - cs.p1_r0;
      const int p2_len = cs.p2_r1 - cs.p2_r0;
      if (!rt.cpu_gate_in_vram && cs.gate && p1_len > 0) {
        std::memcpy(dst + rt.pf_cpu_gate_off + static_cast<size_t>(cs.p1_r0) * rt.rb_gate,
                    cs.gate, static_cast<size_t>(p1_len) * rt.rb_gate);
      }
      if (cs.up && p1_len > 0) {
        std::memcpy(dst + rt.pf_cpu_up_off + static_cast<size_t>(cs.p1_r0) * rt.rb_up,
                    cs.up, static_cast<size_t>(p1_len) * rt.rb_up);
      }
      if (cs.down && p2_len > 0) {
        std::memcpy(dst + rt.pf_cpu_down_off + static_cast<size_t>(cs.p2_r0) * rt.rb_down_cpu,
                    cs.down, static_cast<size_t>(p2_len) * rt.rb_down_cpu);
      }
    }
  }

  void kv_layer_ptrs_for_slot(const LayerRuntime& rt, const model::LayerSpec& ls, int slot_id,
                              void*& k_out, void*& v_out, __half*& ks_out, __half*& vs_out) const {
    if (use_paged_kv || slot_id <= 0) {
      k_out = rt.d_k_cache;
      v_out = rt.d_v_cache;
      ks_out = rt.d_k_scale;
      vs_out = rt.d_v_scale;
      return;
    }
    const size_t row_off = static_cast<size_t>(slot_id) * static_cast<size_t>(rt.kv_cap_tokens);
    if (kv_xq_bits > 0) {
      const size_t n_sub_kv = static_cast<size_t>(ls.n_head_kv) * static_cast<size_t>(ls.head_dim / 128);
      const size_t code_row =
          n_sub_kv * static_cast<size_t>(kern::gpu::xq_kv2_code_bytes_128(kv_xq_bits));
      k_out = static_cast<uint8_t*>(rt.d_k_cache) + row_off * code_row;
      v_out = static_cast<uint8_t*>(rt.d_v_cache) + row_off * code_row;
      ks_out = nullptr;
      vs_out = nullptr;
    } else if (kv_fp4) {
      k_out = static_cast<uint8_t*>(rt.d_k_cache) + row_off * static_cast<size_t>(ls.kv_dim() >> 1);
      v_out = static_cast<uint8_t*>(rt.d_v_cache) + row_off * static_cast<size_t>(ls.kv_dim() >> 1);
      ks_out = rt.d_k_scale + row_off * static_cast<size_t>(ls.kv_dim() >> 5);
      vs_out = rt.d_v_scale + row_off * static_cast<size_t>(ls.kv_dim() >> 5);
    } else if (kv_int8) {
      k_out = static_cast<int8_t*>(rt.d_k_cache) + row_off * static_cast<size_t>(ls.kv_dim());
      v_out = static_cast<int8_t*>(rt.d_v_cache) + row_off * static_cast<size_t>(ls.kv_dim());
      ks_out = rt.d_k_scale + row_off * static_cast<size_t>(ls.n_head_kv);
      vs_out = rt.d_v_scale + row_off * static_cast<size_t>(ls.n_head_kv);
    } else {
      k_out = static_cast<__half*>(rt.d_k_cache) + row_off * static_cast<size_t>(ls.kv_dim());
      v_out = static_cast<__half*>(rt.d_v_cache) + row_off * static_cast<size_t>(ls.kv_dim());
      ks_out = nullptr;
      vs_out = nullptr;
    }
  }

  void upload_slot_block_table(int slot_id) {
    if (!use_paged_kv) return;
    AXD_CU_CK(cudaSetDevice(cfg.device));
    auto sync_bt = [&](const std::vector<int32_t>& bt, int32_t* h_pin_base, int32_t* d_base) {
      if (!h_pin_base) {
        std::fill(h_bt_stage.begin(), h_bt_stage.end(), -1);
        const size_t n = std::min(bt.size(), h_bt_stage.size());
        if (n > 0) std::memcpy(h_bt_stage.data(), bt.data(), n * sizeof(int32_t));
        AXD_CU_CK(cudaMemcpyAsync(d_base + static_cast<size_t>(slot_id) * bt_stride,
                                  h_bt_stage.data(), static_cast<size_t>(bt_stride) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, compute_stream));
        return;
      }
      int32_t* h_dst = h_pin_base + static_cast<size_t>(slot_id) * bt_stride;
      const size_t n = std::min(bt.size(), static_cast<size_t>(bt_stride));
      bool changed = false;
      if (n > 0 && std::memcmp(h_dst, bt.data(), n * sizeof(int32_t)) != 0) changed = true;
      if (!changed) {
        for (size_t i = n; i < static_cast<size_t>(bt_stride); ++i) {
          if (h_dst[i] != -1) { changed = true; break; }
        }
      }
      if (!changed) return;
      if (embd_raw_pending && ev_embd_raw_copied) {
        host_spin_wait_event(ev_embd_raw_copied);
        embd_raw_pending = false;
      }
      if (n > 0) std::memcpy(h_dst, bt.data(), n * sizeof(int32_t));
      if (n < static_cast<size_t>(bt_stride)) {
        std::memset(h_dst + n, 0xFF, (static_cast<size_t>(bt_stride) - n) * sizeof(int32_t));
      }
      AXD_CU_CK(cudaMemcpyAsync(d_base + static_cast<size_t>(slot_id) * bt_stride,
                                h_dst, static_cast<size_t>(bt_stride) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, compute_stream));
    };
    sync_bt(paged_glob.slot_block_table(slot_id), h_bt_glob_pin, d_block_tables_glob);
    paged_glob.clear_dirty_slot(slot_id);
    if (has_swa_layers) {
      sync_bt(paged_swa.slot_block_table(slot_id), h_bt_swa_pin, d_block_tables_swa);
      paged_swa.clear_dirty_slot(slot_id);
    }
  }

  void exec_paged_cow_copies(const std::vector<std::pair<int32_t, int32_t>>& swa_copies,
                             const std::vector<std::pair<int32_t, int32_t>>& glob_copies) {
    if (swa_copies.empty() && glob_copies.empty()) return;
    AXD_CU_CK(cudaSetDevice(cfg.device));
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
    const int max_kv_blocks = (max_kv_dim + 255) / 256;
    const dim3 grid(static_cast<unsigned>(std::max(1, max_kv_blocks)),
                    static_cast<unsigned>(stage.l_end - stage.l_begin));
    for (size_t off = 0; off < max_rows; off += static_cast<size_t>(kMaxBatchTokens)) {
      const int n_swa = (off < src_swa.size())
                            ? static_cast<int>(std::min<size_t>(kMaxBatchTokens, src_swa.size() - off))
                            : 0;
      const int n_glob = (off < src_glob.size())
                             ? static_cast<int>(std::min<size_t>(kMaxBatchTokens, src_glob.size() - off))
                             : 0;
      if (n_swa == 0 && n_glob == 0) break;
      if (embd_raw_pending && ev_embd_raw_copied) {
        host_spin_wait_event(ev_embd_raw_copied);
        embd_raw_pending = false;
      }
      if (n_swa > 0) {
        std::memcpy(h_batch_commit_src_swa_pin, src_swa.data() + off, static_cast<size_t>(n_swa) * sizeof(int32_t));
        std::memcpy(h_batch_commit_dst_swa_pin, dst_swa.data() + off, static_cast<size_t>(n_swa) * sizeof(int32_t));
        AXD_CU_CK(cudaMemcpyAsync(d_batch_commit_src_swa, h_batch_commit_src_swa_pin,
                                  static_cast<size_t>(n_swa) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, compute_stream));
        AXD_CU_CK(cudaMemcpyAsync(d_batch_commit_dst_swa, h_batch_commit_dst_swa_pin,
                                  static_cast<size_t>(n_swa) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, compute_stream));
      }
      if (n_glob > 0) {
        std::memcpy(h_batch_commit_src_glob_pin, src_glob.data() + off, static_cast<size_t>(n_glob) * sizeof(int32_t));
        std::memcpy(h_batch_commit_dst_glob_pin, dst_glob.data() + off, static_cast<size_t>(n_glob) * sizeof(int32_t));
        AXD_CU_CK(cudaMemcpyAsync(d_batch_commit_src_glob, h_batch_commit_src_glob_pin,
                                  static_cast<size_t>(n_glob) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, compute_stream));
        AXD_CU_CK(cudaMemcpyAsync(d_batch_commit_dst_glob, h_batch_commit_dst_glob_pin,
                                  static_cast<size_t>(n_glob) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, compute_stream));
      }
      if (ev_embd_raw_copied) {
        AXD_CU_CK(cudaEventRecord(ev_embd_raw_copied, compute_stream));
        embd_raw_pending = true;
      }
      if (kv_xq_bits > 0) {
        k_commit_kv_batch_all_layers<3><<<grid, 256, 0, compute_stream>>>(
            d_kv_commit_descs, d_batch_commit_src_swa, d_batch_commit_dst_swa, n_swa,
            d_batch_commit_src_glob, d_batch_commit_dst_glob, n_glob);
      } else if (kv_fp4) {
        k_commit_kv_batch_all_layers<2><<<grid, 256, 0, compute_stream>>>(
            d_kv_commit_descs, d_batch_commit_src_swa, d_batch_commit_dst_swa, n_swa,
            d_batch_commit_src_glob, d_batch_commit_dst_glob, n_glob);
      } else if (kv_int8) {
        k_commit_kv_batch_all_layers<1><<<grid, 256, 0, compute_stream>>>(
            d_kv_commit_descs, d_batch_commit_src_swa, d_batch_commit_dst_swa, n_swa,
            d_batch_commit_src_glob, d_batch_commit_dst_glob, n_glob);
      } else {
        k_commit_kv_batch_all_layers<0><<<grid, 256, 0, compute_stream>>>(
            d_kv_commit_descs, d_batch_commit_src_swa, d_batch_commit_dst_swa, n_swa,
            d_batch_commit_src_glob, d_batch_commit_dst_glob, n_glob);
      }
    }
  }

  bool can_use_fused_fitq_lm_argmax(int logit_rows, bool need_host_logits, bool want_top20,
                                    bool keep_device_logits) const {
    return (!keep_device_logits) && (!need_host_logits) && (!want_top20) &&
           head_is_sp && (!cfg.exact_fp32_fitq) && (!use_wmma_fp16) && cfg.allow_imma &&
           vx::quant::fitq::is_fitq(static_cast<int>(head_type)) &&
           (spec.output_multiplier > 0.0f) && ((spec.n_embd % 128) == 0) &&
           (spec.n_vocab >= 64) && ((spec.n_vocab & 7) == 0) &&
           (logit_rows >= 1) && (logit_rows <= argmax_row_cap) &&
           (d_argmax_pval != nullptr && d_argmax_pidx != nullptr && d_argmax != nullptr) &&
           (kern::gpu::current_device_cc_major() >= 8);
  }

  template <typename Pt0Fn, typename Pt1Fn>
  void run_lm_head_rows(const float* d_final_base, int logit_rows,
                        bool final_pre_rotated, bool need_host_logits,
                        bool want_top20, bool keep_device_logits,
                        Pt0Fn&& pt0, Pt1Fn&& pt1,
                        bool final_pre_normed = false,
                        const __half* final_pre_f16 = nullptr) {
    const bool head_fq = is_trellis128_type(head_type);
    const bool head_vtq = is_vtq_type(head_type);
    if (can_use_fused_fitq_lm_argmax(logit_rows, need_host_logits, want_top20, keep_device_logits)) {
      if (!final_pre_rotated) {
        if (spec.norm_kind == model::NormKind::RMSNorm && (spec.n_embd % 128 == 0)) {
          kern::gpu::launch_rmsnorm_and_fitq_act(
              compute_stream, d_final_base, spec.n_embd, d_output_norm, spec.n_embd, logit_rows,
              spec.rms_eps, spec.norm_add_unit_offset,
              nullptr, spec.n_embd, nullptr, 0,
              d_xq, nullptr, nullptr, nullptr, false);
        } else {
          apply_norm_rows(d_final_base, d_output_norm, d_output_norm_bias, logit_rows, d_x_norm);
          quant_fitq_act(d_x_norm, spec.n_embd, logit_rows, spec.n_embd, /*force_need_xq=*/true, false);
        }
      }
      if (kern::gpu::launch_fitq_sp8_lm_argmax_sm86(
              compute_stream, head_type, d_output_head, spec.n_vocab, spec.n_embd,
              d_xq, logit_rows, argmax_chunk_cap, d_argmax_pval, d_argmax_pidx, d_argmax)) {
        pt1(13);
        return;
      }
    }
    for (int l_off = 0; l_off < logit_rows; l_off += logit_row_cap) {
      const int cur_rows = std::min(logit_row_cap, logit_rows - l_off);
      const float* d_final_in = d_final_base + static_cast<size_t>(l_off) * spec.n_embd;
      const __half* head_pre_f16 = nullptr;
      if (!(final_pre_rotated && l_off == 0 && cur_rows == logit_rows)) {
        if (spec.norm_kind == model::NormKind::RMSNorm && head_fq && (spec.n_embd % 128 == 0)) {
          const bool need_xq = !skip_int8_xq_for_sp();
          kern::gpu::launch_rmsnorm_and_fitq_act(
              compute_stream, d_final_in, spec.n_embd, d_output_norm, spec.n_embd, cur_rows,
              spec.rms_eps, spec.norm_add_unit_offset,
              nullptr, spec.n_embd, nullptr, 0,
              need_xq ? d_xq : nullptr,
              opt_x_rot_fp32(),
              opt_x_sum_fp32(),
              need_wmma_f16_rot(cur_rows, head_type) ? d_x_rot_f16 : nullptr,
              head_vtq, nullptr, nullptr, nullptr, 0, allow_adapair_mode);
        } else {
          __half* fin_f16 = (spec.norm_kind == model::NormKind::RMSNorm && !head_fq)
                                ? pre_cast_f16_buf_for(head_type, cur_rows, spec.n_embd)
                                : nullptr;
          apply_norm_rows(d_final_in, d_output_norm, d_output_norm_bias, cur_rows, d_x_norm, nullptr, fin_f16);
          head_pre_f16 = fin_f16;
          if (head_fq) quant_fitq_act(d_x_norm, spec.n_embd, cur_rows, spec.n_embd, /*force_need_xq=*/false, head_vtq);
        }
      } else if (final_pre_normed) {
        head_pre_f16 = final_pre_f16;
      }
      linear_gpu(head_type, d_output_head, head_rb, spec.n_vocab, spec.n_embd,
                 d_x_norm, spec.n_embd, cur_rows, d_logits, spec.n_vocab, false, false, head_is_sp,
                 nullptr, head_scale2, head_pre_f16, false, d_head_row_scales);
      pt1(13);  // FinalNorm+LMHead_Lin
      pt0();
      if (want_top20) {
        kern::gpu::launch_logit_softcap_and_topk20(
            compute_stream, d_logits, cur_rows, spec.n_vocab,
            spec.final_logit_softcap, spec.output_multiplier,
            need_host_logits, d_top20_s1_val, d_top20_s1_idx,
            d_top20_val, d_top20_idx, d_argmax + l_off);
      } else {
        kern::gpu::launch_logit_softcap_and_argmax(
            compute_stream, d_logits, cur_rows, spec.n_vocab,
            spec.final_logit_softcap, d_argmax + l_off, spec.output_multiplier,
            need_host_logits, d_argmax_pval, d_argmax_pidx);
      }
      pt1(14);  // Argmax/Top20
    }
  }

  void upload_engram_staged(int M, int n_active) {
    engram_step_active = (n_active > 0);
    if (!engram_step_active) return;
    AXD_CU_CK(cudaMemcpyAsync(d_engram_c, h_engram_c_stage.data(),
                              static_cast<size_t>(M) * static_cast<size_t>(engram_concat_dim) * sizeof(float),
                              cudaMemcpyHostToDevice, compute_stream));
    AXD_CU_CK(cudaMemcpyAsync(d_engram_active, h_engram_active_stage.data(),
                              static_cast<size_t>(M) * sizeof(uint8_t),
                              cudaMemcpyHostToDevice, compute_stream));
  }

  void stage_engram_linear(int slot_id, const int32_t* tokens, int M) {
    if (!has_engram_adapter || !engram_adapter || tokens == nullptr || M <= 0) {
      engram_step_active = false;
      return;
    }
    const auto& hist = slot_tok_history[static_cast<size_t>(slot_id)];
    const int n_active = engram_adapter->gather_linear(
        hist, tokens, M, h_engram_c_stage.data(), h_engram_active_stage.data());
    upload_engram_staged(M, n_active);
  }

  void stage_engram_tree(int slot_id, const int32_t* tokens, const int32_t* parent, int M) {
    if (!has_engram_adapter || !engram_adapter || tokens == nullptr || M <= 0) {
      engram_step_active = false;
      return;
    }
    const auto& hist = slot_tok_history[static_cast<size_t>(slot_id)];
    const int n_active = engram_adapter->gather_tree(
        hist, tokens, parent, M, h_engram_c_stage.data(), h_engram_active_stage.data());
    upload_engram_staged(M, n_active);
  }

  // Core 3-Way + GeGLU-Sparse Overlapped Forward Window (`M` tokens), with automatic Full-VRAM CUDA Graph capture!
  void forward_body(const int32_t* tokens, int M, int prefix_before,
                    const int32_t* h_positions,
                    const int32_t* h_slots_swa,
                    const int32_t* h_slots_glob,
                    const uint32_t* h_tree_mask,
                    bool is_prefill_chunk,
                    bool last_token_logits_only,
                    bool need_host_logits = true,
                    bool want_top20 = false,
                    bool skip_lm_head = false,
                    std::span<const MultimodalEmbedSpan> chunk_mm_spans = {},
                    const BatchRunArgs* batch_args = nullptr,
                    const int32_t* single_bt_swa = nullptr,
                    const int32_t* single_bt_glob = nullptr,
                    const float* h_in_hidden_override = nullptr,
                    float* h_out_hidden_override = nullptr,
                    bool keep_device_logits = false) {
    struct ScopedFlag {
      bool& ref;
      bool prev;
      ScopedFlag(bool& r, bool v) : ref(r), prev(r) { ref = v; }
      ~ScopedFlag() { ref = prev; }
    } imma4_scope(cur_prefill_imma4, is_prefill_chunk);
    const bool prompt_pass = !h_tree_mask && (last_token_logits_only || skip_lm_head);
    const bool short_prompt = axd::spec::dflash2::volta_q4k_prompt_tc(M);
    ScopedFlag prompt_scope(prompt_rows, prompt_pass && short_prompt);
    ScopedFlag long_scope(long_prompt, prompt_pass && !short_prompt);
    ScopedFlag verify_scope(match_q4k_decode,
                            kv_int8 && !is_prefill_chunk && h_tree_mask &&
                            (batch_args ? batch_args->max_seq_toks : M) > 1 &&
                            !axd::spec::dflash2::volta_q4k_tc(true));
    const bool single_graph_ok =
        (batch_args == nullptr) && (active_prefill_slot == 0) &&
        (!use_paged_kv || single_bt_glob != nullptr) &&
        can_use_full_vram_decode_graph(is_prefill_chunk, skip_lm_head, any_non_sp_gpu_slice,
                                       !chunk_mm_spans.empty(), M,
                                       (h_step_meta_pin != nullptr && d_step_meta != nullptr));
    const bool batch_graph_ok =
        (batch_args != nullptr) && (!is_prefill_chunk) && (!skip_lm_head) &&
        (!any_non_sp_gpu_slice) && chunk_mm_spans.empty() &&
        (M >= 1 && M <= max_decode_m) &&
        (batch_args->max_seq_toks >= 1 && batch_args->max_seq_toks <= kMaxSpecWindow) &&
        (h_positions_pin != nullptr && M <= h_positions_pin_cap);
    const bool init_mu_this_step =
        (kv_xq_bits > 0) && (batch_args == nullptr) && (prefix_before == 0) &&
        (active_prefill_slot >= 0) && (active_prefill_slot < max_slots) &&
        (slot_mu_frozen[static_cast<size_t>(active_prefill_slot)] == 0u);
    const bool init_mu_batch =
        (kv_xq_bits > 0) && (batch_args != nullptr) && batch_args->xq_init_mu;
    const bool full_vram_decode =
        (single_graph_ok || batch_graph_ok) && (!init_mu_this_step) && (!init_mu_batch) && (!any_offload_slice) && (!pf_prof_enabled) && (!dec_prof_enabled) && (!has_ple) && (max_lora_rank == 0) &&
        (!engram_step_active) &&
        (stage.l_begin == 0 && stage.l_end == spec.n_layer) &&
        (h_in_hidden_override == nullptr && h_out_hidden_override == nullptr);
    const bool use_step_meta_tokens =
        single_graph_ok && full_vram_decode && (M <= kMaxSpecWindow) &&
        (h_in_hidden_override == nullptr) && (tokens != nullptr) && can_gpu_gather_nvfp4_embd();
    const int32_t* eff_d_gather_toks =
        use_step_meta_tokens
            ? d_step_meta->tokens
            : ((can_gpu_gather_nvfp4_embd() && d_prefill_tokens != nullptr && M <= max_batch)
                   ? d_prefill_tokens
                   : nullptr);

    bool gpu_vtq_deq = false;
    if (!skip_lm_head) last_logits_scaled = need_host_logits;
    const bool need_embd_for_ple = (has_ple && h_in_hidden_override != nullptr && tokens != nullptr);
    if (h_in_hidden_override != nullptr && !need_embd_for_ple) {
      if (embd_raw_pending && ev_embd_raw_copied) {
        host_spin_wait_event(ev_embd_raw_copied);
        embd_raw_pending = false;
      }
      AXD_CU_CK(cudaMemcpyAsync(d_x, h_in_hidden_override,
                                static_cast<size_t>(M) * spec.n_embd * sizeof(float),
                                cudaMemcpyHostToDevice, compute_stream));
    } else {
      stage_embeddings_h2d_only(tokens, M, gpu_vtq_deq, nullptr, use_step_meta_tokens);
    }
    if (has_ple && tokens != nullptr && M > 0) {
      const int tot_ple = spec.n_layer * spec.ple_dim;
      const size_t row_bytes_out = static_cast<size_t>(tot_ple) * sizeof(float);
      // B3: Direct inline gather into h_ple_tok_stage (no zero-overlap submit+wait mutex/condvar
      // wake-up or per-step std::vector heap allocations).
      const bool raw_f32_copy =
          (ple_embd_type == static_cast<uint32_t>(vx::GgmlType::F32)) &&
          (ple_embd_scale2 == 1.0f) &&
          (ple_embd_rb == row_bytes_out);
      for (int m = 0; m < M; ++m) {
        const int32_t tid = tokens[m];
        if (tid < 0 || tid >= spec.n_vocab) {
          vx::fail("hybrid_engine: PLE token id {} out of range [0, {})", tid, spec.n_vocab);
        }
        const uint8_t* src_row = h_ple_table.data() + static_cast<size_t>(tid) * ple_embd_rb;
        float* dst_row = h_ple_tok_stage.data() + static_cast<size_t>(m) * static_cast<size_t>(tot_ple);
        if (raw_f32_copy) {
          std::memcpy(dst_row, src_row, row_bytes_out);
        } else {
          vx::quant::dequant_row_scaled(ple_embd_type, src_row, tot_ple, ple_embd_scale2, dst_row);
        }
      }
      const size_t active_bytes = spec::ple_active_copy_bytes(
          h_ple_tok_stage.size() * sizeof(float), 0u, /*ple_layer=*/0, /*has_vram_ple=*/false,
          sizeof(int32_t), row_bytes_out, M);
      AXD_CU_CK(cudaMemcpyAsync(d_ple_tok, h_ple_tok_stage.data(), active_bytes,
                                cudaMemcpyHostToDevice, compute_stream));
    }

    const int32_t* eff_d_positions = d_positions;
    const int32_t* eff_d_slots_swa = h_slots_swa ? d_slots_swa : nullptr;
    const int32_t* eff_d_slots_glob = h_slots_glob ? d_slots_glob : nullptr;
    const uint32_t* eff_d_tree_mask = h_tree_mask ? d_tree_mask : nullptr;
    const int32_t* eff_d_prefix_ptr = nullptr;

    if (single_graph_ok && full_vram_decode) {
      h_step_meta_pin->prefix_before = prefix_before;
      if (use_step_meta_tokens) {
        std::memcpy(h_step_meta_pin->tokens, tokens, static_cast<size_t>(M) * sizeof(int32_t));
      }
      std::memcpy(h_step_meta_pin->positions, h_positions, static_cast<size_t>(M) * sizeof(int32_t));
      if (h_slots_swa) std::memcpy(h_step_meta_pin->slots_swa, h_slots_swa, static_cast<size_t>(M) * sizeof(int32_t));
      if (h_slots_glob) std::memcpy(h_step_meta_pin->slots_glob, h_slots_glob, static_cast<size_t>(M) * sizeof(int32_t));
      if (h_tree_mask) std::memcpy(h_step_meta_pin->tree_mask, h_tree_mask, static_cast<size_t>(M) * sizeof(uint32_t));
      AXD_CU_CK(cudaMemcpyAsync(d_step_meta, h_step_meta_pin, sizeof(DecodeStepMeta),
                                cudaMemcpyHostToDevice, compute_stream));
      if (ev_embd_raw_copied) {
        AXD_CU_CK(cudaEventRecord(ev_embd_raw_copied, compute_stream));
        embd_raw_pending = true;
      }
      eff_d_positions = d_step_meta->positions;
      eff_d_slots_swa = h_slots_swa ? d_step_meta->slots_swa : nullptr;
      eff_d_slots_glob = h_slots_glob ? d_step_meta->slots_glob : nullptr;
      eff_d_tree_mask = h_tree_mask ? d_step_meta->tree_mask : nullptr;
      eff_d_prefix_ptr = &d_step_meta->prefix_before;
    } else if (h_positions_pin != nullptr && M <= h_positions_pin_cap) {
      std::memcpy(h_positions_pin, h_positions, static_cast<size_t>(M) * sizeof(int32_t));
      AXD_CU_CK(cudaMemcpyAsync(d_positions, h_positions_pin, static_cast<size_t>(M) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, compute_stream));
      if (h_slots_swa) {
        std::memcpy(h_slots_swa_pin, h_slots_swa, static_cast<size_t>(M) * sizeof(int32_t));
        AXD_CU_CK(cudaMemcpyAsync(d_slots_swa, h_slots_swa_pin, static_cast<size_t>(M) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, compute_stream));
      }
      if (h_slots_glob) {
        std::memcpy(h_slots_glob_pin, h_slots_glob, static_cast<size_t>(M) * sizeof(int32_t));
        AXD_CU_CK(cudaMemcpyAsync(d_slots_glob, h_slots_glob_pin, static_cast<size_t>(M) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, compute_stream));
      }
      if (h_tree_mask) {
        if (h_tree_mask_pin && M <= max_decode_m) {
          std::memcpy(h_tree_mask_pin, h_tree_mask, static_cast<size_t>(M) * sizeof(uint32_t));
          AXD_CU_CK(cudaMemcpyAsync(d_tree_mask, h_tree_mask_pin, static_cast<size_t>(M) * sizeof(uint32_t),
                                    cudaMemcpyHostToDevice, compute_stream));
        } else {
          AXD_CU_CK(cudaMemcpyAsync(d_tree_mask, h_tree_mask, static_cast<size_t>(M) * sizeof(uint32_t),
                                    cudaMemcpyHostToDevice, compute_stream));
        }
      }
      if (ev_embd_raw_copied) {
        AXD_CU_CK(cudaEventRecord(ev_embd_raw_copied, compute_stream));
        embd_raw_pending = true;
      }
    } else {
      AXD_CU_CK(cudaMemcpyAsync(d_positions, h_positions, static_cast<size_t>(M) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, compute_stream));
      if (h_slots_swa) {
        AXD_CU_CK(cudaMemcpyAsync(d_slots_swa, h_slots_swa, static_cast<size_t>(M) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, compute_stream));
      }
      if (h_slots_glob) {
        AXD_CU_CK(cudaMemcpyAsync(d_slots_glob, h_slots_glob, static_cast<size_t>(M) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, compute_stream));
      }
      if (h_tree_mask) {
        AXD_CU_CK(cudaMemcpyAsync(d_tree_mask, h_tree_mask, static_cast<size_t>(M) * sizeof(uint32_t),
                                  cudaMemcpyHostToDevice, compute_stream));
      }
    }

    const int32_t* eff_d_vision_block_id = nullptr;
    if (M >= 1 && spec.family == model::Family::Gemma4 && !chunk_mm_spans.empty() &&
        d_vision_block_id != nullptr && M <= static_cast<int>(h_vision_block_id.size())) {
      std::fill_n(h_vision_block_id.data(), M, -1);
      int next_bid = 0;
      for (const auto& sp : chunk_mm_spans) {
        if (sp.num_tokens > 0 && sp.embeds_f32 != nullptr &&
            sp.token_offset >= 0 && sp.token_offset + sp.num_tokens <= M) {
          std::fill_n(h_vision_block_id.data() + sp.token_offset, sp.num_tokens, next_bid++);
        }
      }
      if (next_bid > 0) {
        AXD_CU_CK(cudaMemcpyAsync(d_vision_block_id, h_vision_block_id.data(),
                                  static_cast<size_t>(M) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, compute_stream));
        eff_d_vision_block_id = d_vision_block_id;
      }
    }

    auto emit_gpu_forward = [&]() {
      const bool prof_now = (pf_prof_enabled && is_prefill_chunk) || (dec_prof_enabled && !is_prefill_chunk);
      auto pt0 = [&]() {
        if (prof_now) AXD_CU_CK(cudaEventRecord(pf_ev0, compute_stream));
      };
      auto pt1 = [&](int bucket) {
        if (prof_now) {
          AXD_CU_CK(cudaEventRecord(pf_ev1, compute_stream));
          AXD_CU_CK(cudaEventSynchronize(pf_ev1));
          float dt = 0.0f;
          (void)cudaEventElapsedTime(&dt, pf_ev0, pf_ev1);
          if (is_prefill_chunk) pf_prof_ms[bucket] += static_cast<double>(dt);
          else dec_prof_ms[bucket] += static_cast<double>(dt);
        }
      };

      pt0();
      if (h_in_hidden_override == nullptr || need_embd_for_ple) {
        run_embedding_gpu_ops(M, gpu_vtq_deq, nullptr, eff_d_gather_toks);
        for (const auto& sp : chunk_mm_spans) {
          if (sp.num_tokens > 0 && sp.embeds_f32 != nullptr &&
              sp.token_offset >= 0 && sp.token_offset + sp.num_tokens <= M) {
            AXD_CU_CK(cudaMemcpyAsync(
                d_x + static_cast<size_t>(sp.token_offset) * spec.n_embd,
                sp.embeds_f32,
                static_cast<size_t>(sp.num_tokens) * spec.n_embd * sizeof(float),
                cudaMemcpyHostToDevice, compute_stream));
          }
        }
      }
      if (has_ple) {
        if (is_trellis128_type(ple_model_proj_type) && (spec.n_embd % 128 == 0)) {
          quant_fitq_act(d_x, spec.n_embd, M, spec.n_embd, false, is_vtq_type(ple_model_proj_type));
        }
        const int tot_ple = spec.n_layer * spec.ple_dim;
        linear_gpu(ple_model_proj_type, d_ple_model_proj, ple_model_proj_rb, tot_ple, spec.n_embd,
                   d_x, spec.n_embd, M, d_ple_all, tot_ple, false, false, ple_model_proj_is_sp,
                   nullptr, ple_model_proj_scale2);
        const float proj_sc = 1.0f / std::sqrt(static_cast<float>(spec.n_embd));
        const float tok_sc = std::sqrt(static_cast<float>(spec.ple_dim));
        kern::gpu::k_ple_combine_layers<<<static_cast<unsigned>(M * spec.n_layer), 256, 0, compute_stream>>>(
            d_ple_all, d_ple_tok, d_ple_proj_norm, M, spec.n_layer, spec.ple_dim,
            proj_sc, tok_sc, spec.rms_eps, spec.norm_add_unit_offset, d_ple_all);
      }
      if (need_embd_for_ple) {
        AXD_CU_CK(cudaMemcpyAsync(d_x, h_in_hidden_override,
                                  static_cast<size_t>(M) * spec.n_embd * sizeof(float),
                                  cudaMemcpyHostToDevice, compute_stream));
      }
      pt1(0);  // Embed + RMSNorm + Multimodal scatter + PLE

      int next_dma_l = stage.l_begin;
      int next_pf_l = stage.l_begin;

      auto enqueue_dma_l = [&](int l) {
        if (l < stage.l_begin || l >= stage.l_end || l < next_dma_l) return;
        next_dma_l = l + 1;
        const auto& rt = layers[l];
        if (rt.n_dma <= 0) return;
        const int pp = l & 1;
        if (l == 0 && layer0_dma_prefetched) {
          layer0_dma_prefetched = false;
          dma_pp_in_use[pp] = true;
          return;
        }
        if (dma_pp_in_use[pp]) {
          AXD_CU_CK(cudaStreamWaitEvent(dma_stream, ev_dma_consumed[pp], 0));
        }
        AXD_CU_CK(cudaMemcpyAsync(d_dma_pingpong[pp], rt.h_dma_slab, rt.dma_total_bytes,
                                  cudaMemcpyHostToDevice, dma_stream));
        AXD_CU_CK(cudaEventRecord(ev_dma_ready[pp], dma_stream));
        dma_pp_in_use[pp] = true;
      };

      auto enqueue_pf_l = [&](int l) {
        if (!is_prefill_chunk || l < stage.l_begin || l >= stage.l_end || l < next_pf_l) return;
        next_pf_l = l + 1;
        const auto& rt = layers[l];
        if (rt.n_cpu <= 0 || !rt.h_pf_fitq_slab) return;
        const int pp = l & 1;
        if (pf_cpu_pp_in_use[pp]) {
          if (rt.h_pf_registered) {
            AXD_CU_CK(cudaStreamWaitEvent(dma_stream, ev_pf_cpu_consumed[pp], 0));
          } else {
            host_spin_wait_event(ev_pf_cpu_consumed[pp]);
          }
        }
        if (rt.h_pf_registered) {
          AXD_CU_CK(cudaMemcpyAsync(d_pf_cpu_pingpong[pp], rt.h_pf_fitq_slab, rt.pf_cpu_total_bytes,
                                    cudaMemcpyHostToDevice, dma_stream));
        } else {
          std::memcpy(h_pf_cpu_stage[pp], rt.h_pf_fitq_slab, rt.pf_cpu_total_bytes);
          AXD_CU_CK(cudaMemcpyAsync(d_pf_cpu_pingpong[pp], h_pf_cpu_stage[pp], rt.pf_cpu_total_bytes,
                                    cudaMemcpyHostToDevice, dma_stream));
        }
        AXD_CU_CK(cudaEventRecord(ev_pf_cpu_ready[pp], dma_stream));
        pf_cpu_pp_in_use[pp] = true;
      };

      enqueue_dma_l(stage.l_begin);
      enqueue_dma_l(stage.l_begin + 1);
      enqueue_pf_l(stage.l_begin);
      if (is_prefill_chunk && stage.l_begin + 1 < stage.l_end && layers[stage.l_begin + 1].h_pf_registered) {
        enqueue_pf_l(stage.l_begin + 1);
      }
      if (any_offload_slice) (void)cudaStreamQuery(dma_stream);

      double step_cpu_ms = 0.0;
      double step_xw_ms = 0.0;
      bool next_attn_pre_rotated = false;
      bool final_pre_rotated = false;
      bool next_attn_pre_normed = false;
      const __half* next_attn_pre_f16 = nullptr;
      bool next_attn_pre_ada_fp8 = false;
      bool final_pre_normed = false;
      const __half* final_pre_f16 = nullptr;

      for (int l = stage.l_begin; l < stage.l_end; ++l) {
        const auto& ls = spec.layers[l];
        const auto& rt = layers[l];
        const int pp = l & 1;

        enqueue_dma_l(l + 1);
        enqueue_pf_l(l + 1);

        // ---- 0. Post-Hoc Conditional Memory Engram Adapter (`arXiv:2608.29327`, pre-layer residual) ----
        if (engram_step_active && rt.has_engram_adapter) {
          kern::gpu::launch_engram_adapter_inject(
              compute_stream, d_x, spec.n_embd,
              d_engram_c, d_engram_active,
              rt.d_engram_wproj_f16, rt.d_engram_wm, rt.d_engram_wu,
              d_proj_tmp, M, spec.n_embd, engram_concat_dim, engram_alpha);
        }

        // ---- 1. Attention Sub-Layer ----
        // Contiguous packed QKV+Gate single cuBLAS GEMM during prefill (avoids 4 separate calls incl. tiny N=256 K/V!).
        const bool is_rmsnorm = (spec.norm_kind == model::NormKind::RMSNorm);
        const bool packed_qkvg_d128 =
            !ls.k_eq_v && ls.head_dim == 128 && (ls.rope_dim == 0 || ls.rope_dim == 128) &&
            !ls.rope_proportional && !ls.has_v_norm;
        const bool packed_qkvg_gemma4 =
            (ls.rope_llama3_factor == 1.0f) &&
            ((!ls.k_eq_v && ls.head_dim == 256 && ls.rope_dim == 256 && !ls.rope_proportional) ||
             (ls.k_eq_v && ls.head_dim == 512 && ls.rope_dim == 128 && ls.rope_proportional));
        const bool packed_qkvg = !rt.has_qkv_lora && rt.attn_homog && (!is_trellis128_type(rt.attn_type) || use_wmma_fp16) &&
                                 is_prefill_chunk && (M >= 32) && (d_w_full_f16 != nullptr) &&
                                 (d_gate_buf != nullptr) && (rt.qkvg_rows <= 2 * max_n_ff) &&
                                 (packed_qkvg_d128 || packed_qkvg_gemma4) &&
                                 spec.rope_neox && !ls.needs_custom_rope_table() &&
                                 !rt.d_bq && !rt.d_bk && !rt.d_bv &&
                                 (!ls.has_attn_gate || (is_trellis128_type(rt.attn_type) && is_trellis128_type(rt.wo_type) && (ls.q_dim() % 128 == 0)));
        if (l == 0 && rt.attn_homog) {
          maybe_prefetch_vtq_strip0(rt.attn_type, rt.d_qkvg, rt.qkvg_rows, spec.n_embd,
                                    packed_qkvg ? rt.qkvg_rows : ls.q_dim(),
                                    rt.qkvg_is_sp, is_prefill_chunk, M);
        }
        const bool attn_fq = rt.attn_homog && is_trellis128_type(rt.attn_type);
        const bool attn_vtq = rt.attn_homog && is_vtq_type(rt.attn_type);
        const __half* attn_pre_f16 = nullptr;
        bool attn_pre_ada_fp8 = false;
        if ((!next_attn_pre_rotated && !next_attn_pre_normed) || rt.has_qkv_lora) {
          pt0();
          if (is_rmsnorm && attn_fq && (spec.n_embd % 128 == 0)) {
            const bool need_xq = !skip_int8_xq_for_sp();
            kern::gpu::launch_rmsnorm_and_fitq_act(
                compute_stream, d_x, spec.n_embd, rt.d_attn_norm, spec.n_embd, M,
                spec.rms_eps, spec.norm_add_unit_offset,
                rt.has_qkv_lora ? d_x_norm : nullptr, spec.n_embd, nullptr, 0,
                need_xq ? d_xq : nullptr,
                opt_x_rot_fp32(),
                opt_x_sum_fp32(),
                need_wmma_f16_rot(M, rt.attn_type) ? d_x_rot_f16 : nullptr,
                attn_vtq, nullptr, nullptr, nullptr, 0, allow_adapair_mode);
          } else {
            void* ada_sp = nullptr;
            if (is_rmsnorm && rt.attn_homog && !attn_fq && !rt.has_qkv_lora &&
                can_pre_quant_ada_fp8_act(rt.attn_type, rt.qkvg_rows, spec.n_embd, M, /*in_ffn_phase=*/false, 8192, ada_sp)) {
#if defined(CX_ARCH_PACK_ADA)
              kern::gpu::drain_prefill_overlap_if_pending(compute_stream, ada_sp);
              vx::arch::ada::launch_ada_rmsnorm_quantize_act_e4m3_128_sm89(
                  compute_stream, d_x, spec.n_embd, rt.d_attn_norm, M, spec.n_embd,
                  spec.rms_eps, spec.norm_add_unit_offset, ada_sp);
              attn_pre_ada_fp8 = true;
#endif
            } else {
              __half* f16_dst = (is_rmsnorm && rt.attn_homog && !attn_fq)
                                    ? pre_cast_f16_buf_for(rt.attn_type, M, spec.n_embd)
                                    : nullptr;
              apply_norm_rows(d_x, rt.d_attn_norm, rt.d_attn_norm_bias, M, d_x_norm, nullptr, f16_dst);
              attn_pre_f16 = f16_dst;
              if (attn_fq) quant_fitq_act(d_x_norm, spec.n_embd, M, spec.n_embd, /*force_need_xq=*/false, attn_vtq);
            }
          }
          pt1(1);  // AttnNorm+Rot
        } else if (next_attn_pre_normed) {
          attn_pre_f16 = next_attn_pre_f16;
          attn_pre_ada_fp8 = next_attn_pre_ada_fp8;
        }
        next_attn_pre_rotated = false;
        next_attn_pre_normed = false;
        next_attn_pre_f16 = nullptr;
        next_attn_pre_ada_fp8 = false;

        pt0();
        if (!rt.attn_homog) {
          run_hetero_attn_qkvg(ls, rt, M);
        } else if (packed_qkvg) {
          kern::gpu::OutSeg4 pk_segs;
          int cur_end = 0;
          int si = 0;
          pk_segs.y[si] = d_gate_buf; pk_segs.scale[si] = rt.qkvg_scale2[si];
          cur_end += ls.q_dim(); pk_segs.end_row[si] = cur_end; pk_segs.ldy[si] = rt.qkvg_rows; ++si;
          pk_segs.y[si] = d_gate_buf + cur_end; pk_segs.scale[si] = rt.qkvg_scale2[si];
          cur_end += ls.kv_dim(); pk_segs.end_row[si] = cur_end; pk_segs.ldy[si] = rt.qkvg_rows; ++si;
          if (!ls.k_eq_v) {
            pk_segs.y[si] = d_gate_buf + cur_end; pk_segs.scale[si] = rt.qkvg_scale2[si];
            cur_end += ls.kv_dim(); pk_segs.end_row[si] = cur_end; pk_segs.ldy[si] = rt.qkvg_rows; ++si;
          }
          if (ls.has_attn_gate) {
            pk_segs.y[si] = d_gate_buf + cur_end; pk_segs.scale[si] = rt.qkvg_scale2[si];
            cur_end += ls.q_dim(); pk_segs.end_row[si] = cur_end; pk_segs.ldy[si] = rt.qkvg_rows; ++si;
          }
          pk_segs.row_scales = rt.d_qkvg_row_scales;
          pk_segs.nseg = si;
          linear_gpu_segs(rt.attn_type, rt.d_qkvg, rt.rb_qkv_in, rt.qkvg_rows, spec.n_embd,
                          d_x_norm, spec.n_embd, M, pk_segs, false, false, rt.qkvg_is_sp, nullptr, attn_pre_f16, attn_pre_ada_fp8);
        } else {
          kern::gpu::OutSeg4 qkvg_segs;
          int cur_end = 0;
          int si = 0;
          qkvg_segs.y[si] = d_q;
          qkvg_segs.scale[si] = rt.qkvg_scale2[si];
          cur_end += ls.q_dim();
          qkvg_segs.end_row[si] = cur_end;
          qkvg_segs.ldy[si] = ls.q_dim();
          ++si;

          qkvg_segs.y[si] = d_k_raw;
          qkvg_segs.scale[si] = rt.qkvg_scale2[si];
          cur_end += ls.kv_dim();
          qkvg_segs.end_row[si] = cur_end;
          qkvg_segs.ldy[si] = ls.kv_dim();
          ++si;

          if (!ls.k_eq_v) {
            qkvg_segs.y[si] = d_v_raw;
            qkvg_segs.scale[si] = rt.qkvg_scale2[si];
            cur_end += ls.kv_dim();
            qkvg_segs.end_row[si] = cur_end;
            qkvg_segs.ldy[si] = ls.kv_dim();
            ++si;
          }
          if (ls.has_attn_gate) {
            qkvg_segs.y[si] = d_attn_gate;
            qkvg_segs.scale[si] = rt.qkvg_scale2[si];
            cur_end += ls.q_dim();
            qkvg_segs.end_row[si] = cur_end;
            qkvg_segs.ldy[si] = ls.q_dim();
            ++si;
          }
          qkvg_segs.row_scales = rt.d_qkvg_row_scales;
          qkvg_segs.nseg = si;
          linear_gpu_segs(rt.attn_type, rt.d_qkvg, rt.rb_qkv_in, rt.qkvg_rows, spec.n_embd,
                          d_x_norm, spec.n_embd, M, qkvg_segs, false, false, rt.qkvg_is_sp, nullptr, attn_pre_f16, attn_pre_ada_fp8);
        }
        pt1(2);  // QKV+Gate Linear
        if (rt.has_qkv_lora) {
          apply_lora_target(rt, model::LoraTarget::AttnQ, d_x_norm, spec.n_embd, M, d_q, ls.q_dim());
          apply_lora_target(rt, model::LoraTarget::AttnK, d_x_norm, spec.n_embd, M, d_k_raw, ls.kv_dim());
          if (!ls.k_eq_v) {
            apply_lora_target(rt, model::LoraTarget::AttnV, d_x_norm, spec.n_embd, M, d_v_raw, ls.kv_dim());
          }
        }

        // Prefetch Wo on unpack_stream behind QKVPrep + FlashAttn + AttnGate+Rot (0.0 ms exposed Wo unpack!).
        maybe_prefetch_vtq_strip0(rt.wo_type, rt.d_wo, spec.n_embd, ls.q_dim(),
                                  spec.n_embd, rt.wo_is_sp, is_prefill_chunk, M);

        const float* q_prep_in = packed_qkvg ? d_gate_buf : nullptr;
        const float* k_prep_in = packed_qkvg ? (d_gate_buf + ls.q_dim()) : d_k_raw;
        const float* v_prep_in = ls.k_eq_v ? nullptr
                                           : (packed_qkvg ? (d_gate_buf + ls.q_dim() + ls.kv_dim()) : d_v_raw);
        const int ld_qkv_in = packed_qkvg ? rt.qkvg_rows : 0;

        const bool use_long_rope = (rt.d_rope_inv_freq_long != nullptr) &&
                                   ((prefix_before + M) > ls.rope_llama3_orig_ctx);
        const float* d_rope_tbl = use_long_rope ? rt.d_rope_inv_freq_long : rt.d_rope_inv_freq_short;
        const float rope_mscale = use_long_rope ? rt.rope_mscale_long : rt.rope_mscale_short;

        const int32_t* d_layer_slots = ls.is_sliding ? eff_d_slots_swa : eff_d_slots_glob;
        const int32_t* d_layer_bt_single = ls.is_sliding ? single_bt_swa : single_bt_glob;
        const int32_t* d_layer_bt_batch = batch_args ? (ls.is_sliding ? batch_args->d_bt_swa : batch_args->d_bt_glob) : nullptr;
        const int bt_stride_batch = batch_args ? batch_args->bt_stride : 0;
        const int32_t* d_attn_slots = (batch_args == nullptr && d_layer_bt_single != nullptr && eff_d_tree_mask == nullptr)
                                          ? nullptr
                                          : d_layer_slots;
        const int ring_or_cap = ls.is_sliding ? rt.swa_ring_cap : rt.kv_cap_tokens;
        const int prep_items = M * (ls.n_head + ls.n_head_kv);
        const int prep_grid = std::min(1024, (prep_items + 7) / 8);
        void* layer_k_cache = rt.d_k_cache;
        void* layer_v_cache = rt.d_v_cache;
        __half* layer_k_scale = rt.d_k_scale;
        __half* layer_v_scale = rt.d_v_scale;
        if (!use_paged_kv && batch_args == nullptr && active_prefill_slot > 0) {
          kv_layer_ptrs_for_slot(rt, ls, active_prefill_slot, layer_k_cache, layer_v_cache, layer_k_scale, layer_v_scale);
        }
        const bool wo_fq = is_trellis128_type(rt.wo_type);
        const bool wo_vtq = is_vtq_type(rt.wo_type);
        const bool can_fuse_comb_wo = (!kv_fp4) && (kv_xq_bits == 0) && wo_fq && !rt.has_o_lora &&
                                      (ls.head_dim == 128 || ls.head_dim == 256 || ls.head_dim == 512) &&
                                      ((ls.q_dim() % 128) == 0);
        static const int fuse_fa_rot_m1_env = []() {
          const char* s = std::getenv("VX_FUSE_FA_ROT_M1");
          return (s && s[0]) ? std::atoi(s) : 1;
        }();
        const bool can_fuse_fa_rot_m1 = (fuse_fa_rot_m1_env != 0) && (!kv_fp4) && (kv_xq_bits == 0) && (M == 1) && (batch_args == nullptr) &&
                                        (!stable_q4k_batch) && (eff_d_vision_block_id == nullptr) &&
                                        (ls.head_dim == 128) && (!ls.has_attn_gate) && wo_fq && ((ls.q_dim() % 128) == 0);
        const bool can_xq_m1_32w = (fuse_fa_rot_m1_env != 0) && (kv_xq_bits > 0) && (M == 1) && (batch_args == nullptr) &&
                                   (!stable_q4k_batch) && (eff_d_vision_block_id == nullptr) &&
                                   (ls.head_dim == 128);
        const bool can_fuse_xq_fa_rot_m1 = can_xq_m1_32w && (!ls.has_attn_gate) && wo_fq && ((ls.q_dim() % 128) == 0);
        bool fa_rot_fused = false;
        kern::gpu::FlashSpecDeferCombine defer_comb{};
        if (kv_xq_bits > 0) {
          pt0();
          kern::gpu::launch_qkv_prep_and_cache_write<false>(
              compute_stream, prep_grid, d_q, k_prep_in, v_prep_in,
              rt.d_bq, rt.d_bk, rt.d_bv, rt.d_q_norm, rt.d_k_norm,
              M, ls.n_head, ls.n_head_kv, ls.head_dim, ls.rope_dim,
              ls.rope_base, spec.rope_neox, ls.rope_proportional, spec.rms_eps, spec.norm_add_unit_offset,
              ls.k_eq_v, ls.has_v_norm, false, max_batch,
              eff_d_positions, d_seq_linear_slots, d_kv_f16_k_tmp, d_kv_f16_v_tmp,
              nullptr, nullptr, q_prep_in, ld_qkv_in, ld_qkv_in,
              ls.rope_llama3_factor, ls.rope_llama3_low_freq, ls.rope_llama3_high_freq, ls.rope_llama3_orig_ctx,
              d_rope_tbl, rope_mscale);
          const int xq_n_sub = ls.n_head_kv * (ls.head_dim / 128);
          const size_t xq_mu_slot_off =
              (batch_args == nullptr && active_prefill_slot > 0)
                  ? (static_cast<size_t>(active_prefill_slot) * static_cast<size_t>(xq_n_sub) * 128ull)
                  : 0ull;
          float* layer_mu_k = rt.d_xq_kv_mu_k + xq_mu_slot_off;
          float* layer_mu_v = rt.d_xq_kv_mu_v + xq_mu_slot_off;
          uint32_t* layer_k_qjl5 = rt.d_k_qjl5;
          uint16_t* layer_v_unit = rt.d_v_unit;
          if (!use_paged_kv && batch_args == nullptr && active_prefill_slot > 0) {
            const size_t row_off =
                static_cast<size_t>(active_prefill_slot) * static_cast<size_t>(rt.kv_cap_tokens);
            layer_k_qjl5 += row_off * static_cast<size_t>(xq_n_sub) * 5ull;
            layer_v_unit += row_off * static_cast<size_t>(xq_n_sub);
          }
          if (init_mu_this_step) {
            kern::gpu::launch_xq_kv2_compute_head_means(
                compute_stream, d_kv_f16_k_tmp, d_kv_f16_v_tmp, M, xq_n_sub, layer_mu_k, layer_mu_v);
          } else if (init_mu_batch) {
            const kern::gpu::BatchSeqDesc* d_mu_seqs = ls.is_sliding ? batch_args->d_seqs_swa : batch_args->d_seqs_glob;
            const int mu_slot_stride = ls.is_sliding ? uniform_swa_slot_stride : uniform_glob_slot_stride;
            kern::gpu::launch_xq_kv2_compute_head_means_batch(
                compute_stream, d_kv_f16_k_tmp, d_kv_f16_v_tmp, d_mu_seqs, batch_args->n_seqs, xq_n_sub,
                mu_slot_stride, use_paged_kv, rt.d_xq_kv_mu_k, rt.d_xq_kv_mu_v);
          }
          const kern::gpu::BatchSeqDesc* d_xq_seqs =
              batch_args ? (ls.is_sliding ? batch_args->d_seqs_swa : batch_args->d_seqs_glob) : nullptr;
          const int32_t* d_xq_tok_seq = batch_args ? batch_args->d_tok_seq_id : nullptr;
          const int xq_slot_stride = ls.is_sliding ? uniform_swa_slot_stride : uniform_glob_slot_stride;
          kern::gpu::launch_xq_kv2_quantize_write(
              compute_stream, kv_xq_bits,
              d_kv_f16_k_tmp, d_kv_f16_v_tmp,
              batch_args ? rt.d_xq_kv_mu_k : layer_mu_k,
              batch_args ? rt.d_xq_kv_mu_v : layer_mu_v,
              M, ls.n_head_kv, ls.is_sliding, ring_or_cap,
              eff_d_positions, d_layer_slots,
              static_cast<uint8_t*>(batch_args ? rt.d_k_cache : layer_k_cache),
              batch_args ? rt.d_k_qjl5 : layer_k_qjl5,
              static_cast<uint8_t*>(batch_args ? rt.d_v_cache : layer_v_cache),
              batch_args ? rt.d_v_unit : layer_v_unit,
              d_xq_seqs, d_xq_tok_seq, xq_slot_stride, use_paged_kv, ls.head_dim);
          pt1(3);
          pt0();
          void* xq_scratch = nullptr;
          size_t xq_scratch_bytes = 0;
          if (d_gate_buf != nullptr && gate_up_slab_bytes > 0) {
            const size_t gate_used_b =
                (packed_qkvg && ls.has_attn_gate)
                    ? (((static_cast<size_t>(M) * static_cast<size_t>(rt.qkvg_rows) * sizeof(float)) + 255ull) & ~size_t(255))
                    : 0ull;
            if (gate_up_slab_bytes > gate_used_b) {
              xq_scratch = reinterpret_cast<uint8_t*>(d_gate_buf) + gate_used_b;
              xq_scratch_bytes = gate_up_slab_bytes - gate_used_b;
            }
          }
          if (batch_args != nullptr) {
            kern::gpu::launch_flash_attention_xq_kv2(
                compute_stream, kv_xq_bits, d_q,
                static_cast<const uint8_t*>(rt.d_k_cache), rt.d_k_qjl5,
                static_cast<const uint8_t*>(rt.d_v_cache), rt.d_v_unit,
                rt.d_xq_kv_mu_k, rt.d_xq_kv_mu_v,
                d_xq_seqs, d_xq_tok_seq,
                M, batch_args->max_prefix_len,
                ls.n_head, ls.n_head_kv,
                ls.attn_scale, ls.attn_softcap, ls.is_sliding, ls.sliding_window, ring_or_cap,
                eff_d_positions, d_layer_slots, eff_d_tree_mask, d_attn_out,
                d_layer_bt_batch, bt_stride_batch, nullptr, nullptr, xq_slot_stride,
                /*force_scalar=*/false, ls.head_dim, xq_scratch, xq_scratch_bytes,
                /*d_batch_slot_ids=*/nullptr, /*single_slot_id=*/0,
                ls.is_sliding ? batch_args->h_seqs_swa : batch_args->h_seqs_glob,
                batch_args->n_seqs, batch_args->max_seq_toks);
          } else if (can_xq_m1_32w) {
            const bool need_xq = can_fuse_xq_fa_rot_m1 && !skip_int8_xq_for_sp();
            kern::gpu::launch_flash_attention_xq_kv2_rot128_m1(
                compute_stream, kv_xq_bits, d_q,
                static_cast<const uint8_t*>(layer_k_cache), layer_k_qjl5,
                static_cast<const uint8_t*>(layer_v_cache), layer_v_unit,
                layer_mu_k, layer_mu_v,
                prefix_before, ls.n_head, ls.n_head_kv,
                ls.attn_scale, ls.attn_softcap, ls.is_sliding, ls.sliding_window, ring_or_cap,
                eff_d_positions, d_attn_slots, eff_d_tree_mask,
                (!can_fuse_xq_fa_rot_m1 || rt.has_o_lora || cfg.exact_fp32_fitq) ? d_attn_out : nullptr,
                d_layer_bt_single, eff_d_prefix_ptr,
                need_xq ? d_xq : nullptr,
                can_fuse_xq_fa_rot_m1 ? opt_x_rot_fp32() : nullptr,
                can_fuse_xq_fa_rot_m1 ? opt_x_sum_fp32() : nullptr,
                (can_fuse_xq_fa_rot_m1 && need_wmma_f16_rot(1, rt.wo_type)) ? d_x_rot_f16 : nullptr,
                wo_vtq, allow_adapair_mode, xq_scratch, xq_scratch_bytes);
            fa_rot_fused = can_fuse_xq_fa_rot_m1;
          } else {
            kern::gpu::launch_flash_attention_xq_kv2(
                compute_stream, kv_xq_bits, d_q,
                static_cast<const uint8_t*>(layer_k_cache), layer_k_qjl5,
                static_cast<const uint8_t*>(layer_v_cache), layer_v_unit,
                layer_mu_k, layer_mu_v,
                nullptr, nullptr,
                M, prefix_before,
                ls.n_head, ls.n_head_kv,
                ls.attn_scale, ls.attn_softcap, ls.is_sliding, ls.sliding_window, ring_or_cap,
                eff_d_positions, d_attn_slots, eff_d_tree_mask, d_attn_out,
                d_layer_bt_single, d_layer_bt_single ? 1 : 0, eff_d_prefix_ptr,
                ls.is_sliding ? eff_d_vision_block_id : nullptr, 0,
                /*force_scalar=*/false, ls.head_dim, xq_scratch, xq_scratch_bytes);
          }
          pt1(ls.is_sliding ? 4 : 5);
        } else if (kv_fp4) {
          pt0();
          kern::gpu::launch_qkv_prep_and_cache_write<false>(
              compute_stream, prep_grid, d_q, k_prep_in, v_prep_in,
              rt.d_bq, rt.d_bk, rt.d_bv, rt.d_q_norm, rt.d_k_norm,
              M, ls.n_head, ls.n_head_kv, ls.head_dim, ls.rope_dim,
              ls.rope_base, spec.rope_neox, ls.rope_proportional, spec.rms_eps, spec.norm_add_unit_offset,
              ls.k_eq_v, ls.has_v_norm, false, max_batch,
              eff_d_positions, d_seq_linear_slots, d_kv_f16_k_tmp, d_kv_f16_v_tmp,
              nullptr, nullptr, q_prep_in, ld_qkv_in, ld_qkv_in,
              ls.rope_llama3_factor, ls.rope_llama3_low_freq, ls.rope_llama3_high_freq, ls.rope_llama3_orig_ctx,
              d_rope_tbl, rope_mscale);
          const int fp4_grid = std::min(1024, (M * (ls.n_head + ls.n_head_kv) + 7) / 8);
          kern::gpu::k_quantize_kv_fp4_fwht32_and_rot_q<<<fp4_grid, 256, 0, compute_stream>>>(
              d_q, d_kv_f16_k_tmp, d_kv_f16_v_tmp,
              M, ls.n_head, ls.n_head_kv, ls.head_dim, ls.is_sliding, ring_or_cap,
              eff_d_positions, d_layer_slots,
              static_cast<uint8_t*>(layer_k_cache), static_cast<uint8_t*>(layer_v_cache),
              layer_k_scale, layer_v_scale);
          pt1(3);
          pt0();
          if (batch_args != nullptr) {
            kern::gpu::launch_flash_attention_fp4(
                compute_stream, d_q,
                static_cast<const uint8_t*>(rt.d_k_cache), static_cast<const uint8_t*>(rt.d_v_cache),
                rt.d_k_scale, rt.d_v_scale,
                ls.is_sliding ? batch_args->d_seqs_swa : batch_args->d_seqs_glob,
                batch_args->d_tok_seq_id, batch_args->n_seqs, batch_args->max_seq_toks,
                M, batch_args->max_prefix_len,
                ls.n_head, ls.n_head_kv, ls.head_dim,
                ls.attn_scale, ls.attn_softcap, ls.is_sliding, ls.sliding_window, ring_or_cap,
                eff_d_positions, d_layer_slots, eff_d_tree_mask, d_attn_out,
                d_layer_bt_batch, bt_stride_batch, nullptr, nullptr);
          } else {
            kern::gpu::launch_flash_attention_fp4(
                compute_stream, d_q,
                static_cast<const uint8_t*>(layer_k_cache), static_cast<const uint8_t*>(layer_v_cache),
                layer_k_scale, layer_v_scale,
                nullptr, nullptr, 1, M,
                M, prefix_before,
                ls.n_head, ls.n_head_kv, ls.head_dim,
                ls.attn_scale, ls.attn_softcap, ls.is_sliding, ls.sliding_window, ring_or_cap,
                eff_d_positions, d_attn_slots, eff_d_tree_mask, d_attn_out,
                d_layer_bt_single, d_layer_bt_single ? 1 : 0, eff_d_prefix_ptr,
                ls.is_sliding ? eff_d_vision_block_id : nullptr);
          }
          pt1(ls.is_sliding ? 4 : 5);
        } else if (kv_int8) {
          pt0();
          kern::gpu::launch_qkv_prep_and_cache_write<true>(
              compute_stream, prep_grid,
              d_q, k_prep_in, v_prep_in,
              rt.d_bq, rt.d_bk, rt.d_bv, rt.d_q_norm, rt.d_k_norm,
              M, ls.n_head, ls.n_head_kv, ls.head_dim, ls.rope_dim,
              ls.rope_base, spec.rope_neox, ls.rope_proportional, spec.rms_eps, spec.norm_add_unit_offset,
              ls.k_eq_v, ls.has_v_norm, ls.is_sliding, ring_or_cap,
              eff_d_positions, d_layer_slots, layer_k_cache, layer_v_cache, layer_k_scale, layer_v_scale,
              q_prep_in, ld_qkv_in, ld_qkv_in,
              ls.rope_llama3_factor, ls.rope_llama3_low_freq, ls.rope_llama3_high_freq, ls.rope_llama3_orig_ctx,
              d_rope_tbl, rope_mscale);
          pt1(3);  // QKVPrep+KVWrite

          pt0();
          if (stable_q4k_batch && prompt_rows && !eff_d_vision_block_id) {
            const dim3 grid(ls.n_head, M);
            if (batch_args) {
              kern::gpu::k_flash_tree_attention_d128<true, true, false, true><<<grid, 256, 0, compute_stream>>>(
                  d_q, layer_k_cache, layer_v_cache, M, prefix_before, ls.n_head, ls.n_head_kv,
                  ls.attn_scale, ls.attn_softcap, ls.is_sliding, ls.sliding_window, ring_or_cap,
                  eff_d_positions, d_layer_slots, nullptr, d_attn_out, layer_k_scale, layer_v_scale,
                  nullptr, d_layer_bt_batch, nullptr,
                  ls.is_sliding ? batch_args->d_seqs_swa : batch_args->d_seqs_glob,
                  batch_args->d_tok_seq_id, bt_stride_batch);
            } else {
              kern::gpu::k_flash_tree_attention_d128<true, false, false, true><<<grid, 256, 0, compute_stream>>>(
                  d_q, layer_k_cache, layer_v_cache, M, prefix_before, ls.n_head, ls.n_head_kv,
                  ls.attn_scale, ls.attn_softcap, ls.is_sliding, ls.sliding_window, ring_or_cap,
                  eff_d_positions, d_attn_slots, nullptr, d_attn_out, layer_k_scale, layer_v_scale,
                  eff_d_prefix_ptr, d_layer_bt_single);
            }
          } else if (batch_args != nullptr) {
            kern::gpu::launch_flash_attention_batch<true>(
                compute_stream, d_q, layer_k_cache, layer_v_cache,
                M, ls.is_sliding ? batch_args->d_seqs_swa : batch_args->d_seqs_glob,
                batch_args->d_tok_seq_id, batch_args->n_seqs, batch_args->max_seq_toks, batch_args->max_prefix_len,
                ls.n_head, ls.n_head_kv, ls.head_dim,
                ls.attn_scale, ls.attn_softcap, ls.is_sliding, ls.sliding_window, ring_or_cap,
                eff_d_positions, d_layer_slots, eff_d_tree_mask,
                d_attn_out, layer_k_scale, layer_v_scale,
                can_fuse_comb_wo ? &defer_comb : nullptr,
                d_layer_bt_batch, bt_stride_batch,
                ls.is_sliding ? batch_args->h_seqs_swa : batch_args->h_seqs_glob);
          } else {
            const bool split_ok = (decode_split_S > 1) && !is_prefill_chunk && !ls.is_sliding &&
                                  (M > 0 && M <= kMaxSpecWindow) && ls.head_dim == 128 &&
                                  d_split_val != nullptr && d_split_meta != nullptr;
            if (can_fuse_fa_rot_m1 && !split_ok) {
              const bool need_xq = !skip_int8_xq_for_sp();
              kern::gpu::launch_flash_attention_d128_rot128_m1<true>(
                  compute_stream, d_q, layer_k_cache, layer_v_cache,
                  prefix_before, ls.n_head, ls.n_head_kv,
                  ls.attn_scale, ls.attn_softcap, ls.is_sliding, ls.sliding_window, ring_or_cap,
                  eff_d_positions, d_attn_slots, eff_d_tree_mask,
                  (rt.has_o_lora || cfg.exact_fp32_fitq) ? d_attn_out : nullptr,
                  layer_k_scale, layer_v_scale, eff_d_prefix_ptr, d_layer_bt_single,
                  need_xq ? d_xq : nullptr,
                  opt_x_rot_fp32(),
                  opt_x_sum_fp32(),
                  need_wmma_f16_rot(1, rt.wo_type) ? d_x_rot_f16 : nullptr,
                  wo_vtq, allow_adapair_mode);
              fa_rot_fused = true;
            } else if (split_ok && kern::gpu::launch_flash_decode_split(
                                compute_stream, d_q, layer_k_cache, layer_v_cache,
                                M, prefix_before, ls.n_head, ls.n_head_kv, ls.head_dim,
                                ls.attn_scale, ls.attn_softcap, ls.is_sliding, ls.sliding_window, ring_or_cap,
                                eff_d_positions, d_attn_slots, eff_d_tree_mask, eff_d_prefix_ptr,
                                d_layer_bt_single, bt_stride, /*kv_slot_id=*/0,
                                layer_k_scale, layer_v_scale,
                                decode_split_S, d_split_val, d_split_meta, d_attn_out)) {
              // Split-K Flash-Decoding completed for this int8 KV decode step!
            } else {
              kern::gpu::launch_flash_attention<true>(
                  compute_stream, d_q, layer_k_cache, layer_v_cache,
                  M, prefix_before, ls.n_head, ls.n_head_kv, ls.head_dim,
                  ls.attn_scale, ls.attn_softcap, ls.is_sliding, ls.sliding_window, ring_or_cap,
                  eff_d_positions, d_attn_slots, eff_d_tree_mask,
                  d_attn_out, layer_k_scale, layer_v_scale, eff_d_prefix_ptr,
                  can_fuse_comb_wo ? &defer_comb : nullptr, d_layer_bt_single,
                  ls.is_sliding ? eff_d_vision_block_id : nullptr);
            }
          }
          pt1(ls.is_sliding ? 4 : 5);  // FlashAttn SWA(4) vs Global(5)
        } else {
          pt0();
          kern::gpu::launch_qkv_prep_and_cache_write<false>(
              compute_stream, prep_grid,
              d_q, k_prep_in, v_prep_in,
              rt.d_bq, rt.d_bk, rt.d_bv, rt.d_q_norm, rt.d_k_norm,
              M, ls.n_head, ls.n_head_kv, ls.head_dim, ls.rope_dim,
              ls.rope_base, spec.rope_neox, ls.rope_proportional, spec.rms_eps, spec.norm_add_unit_offset,
              ls.k_eq_v, ls.has_v_norm, ls.is_sliding, ring_or_cap,
              eff_d_positions, d_layer_slots, layer_k_cache, layer_v_cache,
              nullptr, nullptr, q_prep_in, ld_qkv_in, ld_qkv_in,
              ls.rope_llama3_factor, ls.rope_llama3_low_freq, ls.rope_llama3_high_freq, ls.rope_llama3_orig_ctx,
              d_rope_tbl, rope_mscale);
          pt1(3);

          pt0();
          if (batch_args != nullptr) {
            kern::gpu::launch_flash_attention_batch<false>(
                compute_stream, d_q, layer_k_cache, layer_v_cache,
                M, ls.is_sliding ? batch_args->d_seqs_swa : batch_args->d_seqs_glob,
                batch_args->d_tok_seq_id, batch_args->n_seqs, batch_args->max_seq_toks, batch_args->max_prefix_len,
                ls.n_head, ls.n_head_kv, ls.head_dim,
                ls.attn_scale, ls.attn_softcap, ls.is_sliding, ls.sliding_window, ring_or_cap,
                eff_d_positions, d_layer_slots, eff_d_tree_mask,
                d_attn_out, nullptr, nullptr,
                can_fuse_comb_wo ? &defer_comb : nullptr,
                d_layer_bt_batch, bt_stride_batch,
                ls.is_sliding ? batch_args->h_seqs_swa : batch_args->h_seqs_glob);
          } else if (can_fuse_fa_rot_m1) {
            const bool need_xq = !skip_int8_xq_for_sp();
            kern::gpu::launch_flash_attention_d128_rot128_m1<false>(
                compute_stream, d_q, layer_k_cache, layer_v_cache,
                prefix_before, ls.n_head, ls.n_head_kv,
                ls.attn_scale, ls.attn_softcap, ls.is_sliding, ls.sliding_window, ring_or_cap,
                eff_d_positions, d_attn_slots, eff_d_tree_mask,
                (rt.has_o_lora || cfg.exact_fp32_fitq) ? d_attn_out : nullptr,
                nullptr, nullptr, eff_d_prefix_ptr, d_layer_bt_single,
                need_xq ? d_xq : nullptr,
                opt_x_rot_fp32(),
                opt_x_sum_fp32(),
                need_wmma_f16_rot(1, rt.wo_type) ? d_x_rot_f16 : nullptr,
                wo_vtq, allow_adapair_mode);
            fa_rot_fused = true;
          } else {
            kern::gpu::launch_flash_attention<false>(
                compute_stream, d_q, layer_k_cache, layer_v_cache,
                M, prefix_before, ls.n_head, ls.n_head_kv, ls.head_dim,
                ls.attn_scale, ls.attn_softcap, ls.is_sliding, ls.sliding_window, ring_or_cap,
                eff_d_positions, d_attn_slots, eff_d_tree_mask,
                d_attn_out, nullptr, nullptr, eff_d_prefix_ptr,
                can_fuse_comb_wo ? &defer_comb : nullptr, d_layer_bt_single,
                ls.is_sliding ? eff_d_vision_block_id : nullptr);
          }
          pt1(ls.is_sliding ? 4 : 5);
        }

        __half* wo_pre_f16 = nullptr;
        bool wo_pre_ada_fp8 = false;
        pt0();
        if (defer_comb.n_splits > 1) {
          const float* gate_src = ls.has_attn_gate
                                      ? (packed_qkvg ? (d_gate_buf + ls.q_dim() + 2 * ls.kv_dim()) : d_attn_gate)
                                      : nullptr;
          const int gate_ld = (ls.has_attn_gate && packed_qkvg) ? rt.qkvg_rows : 0;
          const bool need_xq = !skip_int8_xq_for_sp();
          kern::gpu::launch_flash_spec_combine_and_fitq_act(
              compute_stream, defer_comb.part_o, defer_comb.part_m, defer_comb.part_l,
              M, ls.n_head, ls.head_dim, defer_comb.n_splits,
              gate_src, gate_ld,
              need_xq ? d_xq : nullptr,
              opt_x_rot_fp32(),
              opt_x_sum_fp32(),
              need_wmma_f16_rot(M, rt.wo_type) ? d_x_rot_f16 : nullptr,
              wo_vtq, allow_adapair_mode);
        } else if (ls.has_attn_gate) {
          const float* gate_src = packed_qkvg ? (d_gate_buf + ls.q_dim() + 2 * ls.kv_dim()) : d_attn_gate;
          const int gate_ld = packed_qkvg ? rt.qkvg_rows : 0;
          if (wo_fq && (ls.q_dim() % 128 == 0)) {
            const bool need_xq = !skip_int8_xq_for_sp();
            kern::gpu::launch_sigmoid_gate_and_fitq_act(
                compute_stream, d_attn_out, gate_src, M, ls.q_dim(), /*write_attn_out=*/rt.has_o_lora,
                need_xq ? d_xq : nullptr,
                opt_x_rot_fp32(),
                opt_x_sum_fp32(),
                need_wmma_f16_rot(M, rt.wo_type) ? d_x_rot_f16 : nullptr,
                wo_vtq, gate_ld, allow_adapair_mode);
          } else {
            void* ada_sp = nullptr;
            if (!wo_fq && !rt.has_o_lora &&
                can_pre_quant_ada_fp8_act(rt.wo_type, spec.n_embd, ls.q_dim(), M, /*in_ffn_phase=*/false, 0, ada_sp)) {
#if defined(CX_ARCH_PACK_ADA)
              kern::gpu::drain_prefill_overlap_if_pending(compute_stream, ada_sp);
              vx::arch::ada::launch_ada_sigmoid_gate_quantize_act_e4m3_128_sm89(
                  compute_stream, d_attn_out, gate_src, gate_ld, M, ls.q_dim(), ada_sp);
              wo_pre_ada_fp8 = true;
#endif
            } else {
              const int gtot = M * ls.q_dim();
              wo_pre_f16 = (!wo_fq) ? pre_cast_f16_buf_for(rt.wo_type, M, ls.q_dim()) : nullptr;
              kern::gpu::launch_sigmoid_gate_mul_inplace(
                  compute_stream, d_attn_out, d_attn_gate, gtot, wo_pre_f16);
              if (wo_fq) quant_fitq_act(d_attn_out, ls.q_dim(), M, ls.q_dim(), /*force_need_xq=*/false, wo_vtq, nullptr, rt.wo_type);
            }
          }
        } else if (wo_fq && !fa_rot_fused) {
          quant_fitq_act(d_attn_out, ls.q_dim(), M, ls.q_dim(), /*force_need_xq=*/false, wo_vtq, nullptr, rt.wo_type);
        }
        pt1(6);  // AttnGate+Rot

        // When `!has_post_attn_norm` (e.g. Muse-Glimmer), fuse residual add directly into `Wo_Lin` (`accumulate=true`)!
        const bool fuse_wo_res = !ls.has_post_attn_norm;
        float* wo_dst = fuse_wo_res ? d_x : d_proj_tmp;
        pt0();
        linear_gpu(rt.wo_type, rt.d_wo, rt.rb_wo_in, spec.n_embd, ls.q_dim(),
                   d_attn_out, ls.q_dim(), M, wo_dst, spec.n_embd,
                   fuse_wo_res, false, rt.wo_is_sp, nullptr, rt.wo_scale2, wo_pre_f16, wo_pre_ada_fp8, rt.d_wo_row_scales);
        if (rt.has_o_lora) {
          apply_lora_target(rt, model::LoraTarget::AttnO, d_attn_out, ls.q_dim(), M, wo_dst, spec.n_embd);
        }
        if (rt.d_bo) {
          add_bias_rows(wo_dst, spec.n_embd, rt.d_bo, M, spec.n_embd);
        }
        pt1(7);  // Wo Linear

        // Prefetch Gate+Up strip-0 on unpack_stream behind PostAttnNorm + FFNNorm+Rot!
        if (rt.n_vram > 0 && rt.ffn_homog_gated) {
          maybe_prefetch_vtq_strip0(rt.ffn_type, rt.d_gate_up_vram, 2 * rt.n_vram, spec.n_embd,
                                    rt.n_vram, rt.gu_vram_is_sp, is_prefill_chunk, M);
        }

        const float post_eps = spec.effective_post_rms_eps();
        const bool run_cpu_avx2 = (!is_prefill_chunk && rt.n_cpu > 0 && cpu_pool != nullptr);
        const bool ffn_fq = rt.ffn_homog_gated && is_trellis128_type(rt.ffn_type);
        const bool ffn_vtq = rt.ffn_homog_gated && is_vtq_type(rt.ffn_type);
        const bool has_extra_ffn_slices = (rt.n_dma > 0) || (is_prefill_chunk && rt.n_cpu > 0);
        const bool cpu_use_prequant = run_cpu_avx2 && !cfg.exact_fp32_fitq && rt.ffn_homog_gated &&
                                      (vx::quant::fitq::is_fitq(static_cast<int>(rt.ffn_type)) ||
                                       vx::ggml_is_xq_v22(rt.ffn_type)) &&
                                      !rt.cpu_gate_in_vram && (spec.n_embd % 128 == 0) &&
                                      (d_xq_pin_mapped != nullptr) && (d_x_ready_flag != nullptr);
        kern::gpu::FitqAct128* ffn_xq_dst = (has_extra_ffn_slices && d_xq_ffn_in != nullptr) ? d_xq_ffn_in : d_xq;
        bool ffn_pre_rotated = false;
        __half* ffn_pre_f16 = nullptr;
        bool ffn_pre_ada_fp8 = false;
        uint32_t expected_ready_tag = 0;

        const bool layer_has_ple = has_ple && (rt.d_ple_gate != nullptr) && (rt.d_ple_proj != nullptr);
        bool gpu_accum_initialized = false;
        const bool fuse_down_res = !layer_has_ple && (rt.n_vram > 0) && (rt.n_dma == 0) && (!run_cpu_avx2) &&
                                   (!(is_prefill_chunk && rt.n_cpu > 0)) &&
                                   (!ls.has_post_ffn_norm) && (rt.d_layer_scalar == nullptr);
        const bool use_persistent_ffn =
            (M == 1) && (!is_prefill_chunk) && (!prof_now) && is_rmsnorm && fuse_down_res &&
            !rt.has_ffn_in_lora && !rt.has_ffn_dn_lora &&
            (l >= 0 && l < static_cast<int>(layer_can_persistent_ffn.size()) &&
             layer_can_persistent_ffn[static_cast<size_t>(l)] != 0u) &&
            (d_persistent_ffn_descs != nullptr) && (persistent_ws.d_bar != nullptr);

        if (use_persistent_ffn) {
          if (!fuse_wo_res) {
            pt0();
            kern::gpu::k_sublayer_postnorm_residual<<<M, 256, 0, compute_stream>>>(
                d_x, spec.n_embd, d_proj_tmp, spec.n_embd, nullptr, 0,
                rt.d_post_attn_norm,
                /*block_exit_scalar_ptr=*/nullptr,
                spec.n_embd, post_eps, spec.norm_add_unit_offset);
            pt1(8);  // PostNorm+Res
          }
          pt0();
          axd::kern::persistent::PersistentDecodeConfig pcfg{};
          pcfg.is_geglu = (spec.act == model::ActKind::GeGLU);
          pcfg.add_unit_offset = spec.norm_add_unit_offset;
          pcfg.deterministic_down = persistent_decode_det;
          pcfg.sm_count_override = green_ctx.active() ? green_ctx.compute_sm_count() : 0;
          AXD_CU_CK(axd::kern::persistent::launch_persistent_decode_ffn(
              compute_stream, rt.ffn_type, d_persistent_ffn_descs + l, 1,
              spec.n_embd, rt.n_vram, d_x, persistent_ws, pcfg));
          pt1(12);  // Persistent FFN Megakernel
          gpu_accum_initialized = true;
        } else {
        // Fuse PostAttnNorm+Res + FFNNorm+Rot128 (or FFNNorm+FP16 cast for NVFP4!) into 1 L1-hot kernel launch.
        if (is_rmsnorm && !fuse_wo_res && ffn_fq && (spec.n_embd % 128 == 0) && !run_cpu_avx2) {
          pt0();
          const bool need_xq = !skip_int8_xq_for_sp() || has_extra_ffn_slices;
          kern::gpu::launch_postnorm_res_and_fitq_act(
              compute_stream, d_x, spec.n_embd, d_proj_tmp, spec.n_embd,
              rt.d_post_attn_norm, post_eps, /*d_layer_scalar=*/nullptr,
              rt.d_ffn_norm, spec.rms_eps, M, spec.n_embd, spec.norm_add_unit_offset,
              (has_extra_ffn_slices || rt.has_ffn_in_lora) ? d_x_norm : nullptr, spec.n_embd,
              need_xq ? ffn_xq_dst : nullptr,
              opt_x_rot_fp32(),
              opt_x_sum_fp32(),
              need_wmma_f16_rot(M, rt.ffn_type) ? d_x_rot_f16 : nullptr,
              ffn_vtq, nullptr, 0, allow_adapair_mode);
          ffn_pre_rotated = true;
          pt1(9);  // Fused PostAttnNorm+Res+FFNNorm+Rot
        } else if (is_rmsnorm && !fuse_wo_res && !ffn_fq && rt.ffn_homog_gated && !run_cpu_avx2) {
          pt0();
          void* ada_sp = nullptr;
          if (!has_extra_ffn_slices && !rt.has_ffn_in_lora && rt.n_vram > 0 &&
              can_pre_quant_ada_fp8_act(rt.ffn_type, 2 * rt.n_vram, spec.n_embd, M, /*in_ffn_phase=*/true, 8192, ada_sp)) {
#if defined(CX_ARCH_PACK_ADA)
            kern::gpu::drain_prefill_overlap_if_pending(compute_stream, ada_sp);
            vx::arch::ada::launch_ada_postnorm_res_rmsnorm_quantize_e4m3_128_sm89(
                compute_stream, d_x, spec.n_embd, d_proj_tmp, spec.n_embd, nullptr, 0,
                rt.d_post_attn_norm, nullptr, rt.d_ffn_norm,
                M, spec.n_embd, post_eps, spec.rms_eps, spec.norm_add_unit_offset, ada_sp);
            ffn_pre_ada_fp8 = true;
#endif
          } else {
            ffn_pre_f16 = pre_cast_f16_buf_for(rt.ffn_type, M, spec.n_embd);
            kern::gpu::launch_postnorm_res_rmsnorm_f16(
                compute_stream, M,
                d_x, spec.n_embd, d_proj_tmp, spec.n_embd, nullptr, 0,
                rt.d_post_attn_norm, nullptr, rt.d_ffn_norm,
                spec.n_embd, post_eps, spec.rms_eps, spec.norm_add_unit_offset,
                d_x_norm, spec.n_embd, ffn_pre_f16);
          }
          pt1(9);  // Fused PostAttnNorm+Res+FFNNorm+F16/FP8
        } else {
          if (!fuse_wo_res) {
            pt0();
            kern::gpu::k_sublayer_postnorm_residual<<<M, 256, 0, compute_stream>>>(
                d_x, spec.n_embd, d_proj_tmp, spec.n_embd, nullptr, 0,
                rt.d_post_attn_norm,
                /*block_exit_scalar_ptr=*/nullptr,
                spec.n_embd, post_eps, spec.norm_add_unit_offset);
            pt1(8);  // PostNorm+Res
          }

          // ---- 2. FFN Sub-Layer ----
          pt0();
          if (is_rmsnorm && ffn_fq && (spec.n_embd % 128 == 0)) {
            const bool need_xq = !skip_int8_xq_for_sp() || has_extra_ffn_slices;
            if (cpu_use_prequant) {
              if (++x_ready_tag == 0u) x_ready_tag = 1u;
              expected_ready_tag = x_ready_tag;
            }
            kern::gpu::launch_rmsnorm_and_fitq_act(
                compute_stream, d_x, spec.n_embd, rt.d_ffn_norm, spec.n_embd, M,
                spec.rms_eps, spec.norm_add_unit_offset,
                (rt.has_ffn_in_lora || (has_extra_ffn_slices && (cfg.exact_fp32_fitq || need_xq_fp32_fallback || use_wmma_fp16 || !rt.dma_is_sp))) ? d_x_norm : nullptr,
                spec.n_embd,
                (run_cpu_avx2 && !cpu_use_prequant) ? d_x_pin_mapped : nullptr, spec.n_embd,
                need_xq ? ffn_xq_dst : nullptr,
                opt_x_rot_fp32(),
                opt_x_sum_fp32(),
                need_wmma_f16_rot(M, rt.ffn_type) ? d_x_rot_f16 : nullptr,
                ffn_vtq,
                cpu_use_prequant ? d_xq_pin_mapped : nullptr,
                cpu_use_prequant ? d_x_done_cnt : nullptr,
                cpu_use_prequant ? d_x_ready_flag : nullptr,
                expected_ready_tag, allow_adapair_mode);
            ffn_pre_rotated = true;
          } else {
            void* ada_sp = nullptr;
            if (is_rmsnorm && rt.ffn_homog_gated && !ffn_fq && !run_cpu_avx2 &&
                !has_extra_ffn_slices && !rt.has_ffn_in_lora && rt.n_vram > 0 &&
                can_pre_quant_ada_fp8_act(rt.ffn_type, 2 * rt.n_vram, spec.n_embd, M, /*in_ffn_phase=*/true, 8192, ada_sp)) {
#if defined(CX_ARCH_PACK_ADA)
              kern::gpu::drain_prefill_overlap_if_pending(compute_stream, ada_sp);
              vx::arch::ada::launch_ada_rmsnorm_quantize_act_e4m3_128_sm89(
                  compute_stream, d_x, spec.n_embd, rt.d_ffn_norm, M, spec.n_embd,
                  spec.rms_eps, spec.norm_add_unit_offset, ada_sp);
              ffn_pre_ada_fp8 = true;
#endif
            } else {
              ffn_pre_f16 = (is_rmsnorm && rt.ffn_homog_gated && !ffn_fq)
                                ? pre_cast_f16_buf_for(rt.ffn_type, M, spec.n_embd)
                                : nullptr;
              apply_norm_rows(d_x, rt.d_ffn_norm, rt.d_ffn_norm_bias, M, d_x_norm,
                              run_cpu_avx2 ? d_x_pin_mapped : nullptr, ffn_pre_f16);
            }
          }
          pt1(9);  // FFNNorm+Rot
        }

        if (ffn_fq && !ffn_pre_rotated && (spec.n_embd % 128 == 0) &&
            (rt.n_vram > 0 || rt.n_dma > 0 || (is_prefill_chunk && rt.n_cpu > 0) ||
             (run_cpu_avx2 && !cpu_use_prequant && rt.cpu_gate_in_vram))) {
          quant_fitq_act(d_x_norm, spec.n_embd, M, spec.n_embd,
                         /*force_need_xq=*/has_extra_ffn_slices, ffn_vtq, ffn_xq_dst);
          ffn_pre_rotated = true;
        }

        if (run_cpu_avx2 && !cpu_use_prequant) {
          if (rt.cpu_gate_in_vram) {
            if (ffn_fq && !ffn_pre_rotated) {
              quant_fitq_act(d_x_norm, spec.n_embd, M, spec.n_embd, /*force_need_xq=*/has_extra_ffn_slices, ffn_vtq, ffn_xq_dst);
              ffn_pre_rotated = true;
            }
            linear_gpu(rt.ffn_type, rt.d_gate_cpu_router, rt.rb_gu,
                       rt.n_cpu, spec.n_embd, d_x_norm, spec.n_embd,
                       M, d_gate_router_act, rt.n_cpu, false, false, rt.router_is_sp,
                       (ffn_fq && !cfg.exact_fp32_fitq && !use_wmma_fp16) ? ffn_xq_dst : nullptr, rt.gate_scale2);
            const int gtot = M * rt.n_cpu;
            kern::gpu::k_gate_only_activate<<<(gtot + 255) / 256, 256, 0, compute_stream>>>(
                d_gate_router_act, gtot, spec.act == model::ActKind::GeGLU, d_gate_act_mapped);
          }
          AXD_CU_CK(cudaEventRecord(ev_x_ready, compute_stream));
        }

        if (rt.n_vram > 0) {
          if (prof_now && rt.ffn_homog_gated && !rt.has_ffn_in_lora && !rt.has_ffn_dn_lora) {
            const bool is_fq = is_trellis128_type(rt.ffn_type);
            const bool is_vtq = is_vtq_type(rt.ffn_type);
            if (is_fq && !ffn_pre_rotated) {
              quant_fitq_act(d_x_norm, spec.n_embd, M, spec.n_embd, false, is_vtq);
            }
            pt0();
            kern::gpu::OutSeg4 gu_segs;
            gu_segs.y[0] = d_gate_buf; gu_segs.end_row[0] = rt.n_vram; gu_segs.ldy[0] = rt.n_vram; gu_segs.scale[0] = rt.gate_scale2;
            gu_segs.y[1] = d_up_buf;   gu_segs.end_row[1] = 2 * rt.n_vram; gu_segs.ldy[1] = rt.n_vram; gu_segs.scale[1] = rt.up_scale2;
            gu_segs.row_scales = rt.d_gu_vram_row_scales;
            gu_segs.nseg = 2;
            linear_gpu_segs(rt.ffn_type, rt.d_gate_up_vram, rt.rb_gu, 2 * rt.n_vram, spec.n_embd,
                            d_x_norm, spec.n_embd, M, gu_segs, false, true, rt.gu_vram_is_sp, ffn_xq_dst, ffn_pre_f16, ffn_pre_ada_fp8);
            pt1(10);  // Gate+Up Linear
            const bool is_fq_down = is_trellis128_type(rt.ffn_down_type);
            const bool is_vtq_down = is_vtq_type(rt.ffn_down_type);
            maybe_prefetch_vtq_strip0(rt.ffn_down_type, rt.d_down_vram, spec.n_embd, rt.n_vram,
                                      spec.n_embd, rt.down_vram_is_sp, is_prefill_chunk, M);
            pt0();
            __half* h_f16 = nullptr;
            bool pre_quant_ada_fp8 = false;
            if (is_fq_down && (rt.n_vram % 128 == 0)) {
#if defined(CX_ARCH_PACK_ADA)
              if (is_vtq_down && rt.down_vram_is_sp && allow_adapair_mode && !rt.has_ffn_dn_lora &&
                  !cfg.exact_fp32_fitq && cfg.allow_imma && !cfg.force_wmma_fp16 && ((spec.n_embd & 7) == 0)) {
                void* sp = nullptr;
                size_t sb = 0;
                resolve_unpack_scratch(/*in_ffn_phase=*/true, sp, sb);
                if (sp != nullptr &&
                    vx::arch::ada::can_ada_vtq_fp8_pre_quant_a(spec.n_embd, rt.n_vram, M, sb, -1, compute_stream)) {
                  kern::gpu::drain_prefill_overlap_if_pending(compute_stream, sp);
                  vx::arch::ada::launch_ada_glu_rot128_quantize_adapair_e4m3_128_sm89(
                      compute_stream, d_gate_buf, d_up_buf, M, rt.n_vram, spec.act == model::ActKind::GeGLU, sp);
                  pre_quant_ada_fp8 = true;
                }
              }
#endif
              if (!pre_quant_ada_fp8) {
                const bool need_xq = !skip_int8_xq_for_sp();
                kern::gpu::launch_glu_and_fitq_act(
                    compute_stream, d_gate_buf, d_up_buf, M, rt.n_vram, spec.act == model::ActKind::GeGLU,
                    nullptr, need_xq ? d_xq : nullptr,
                    opt_x_rot_fp32(),
                    opt_x_sum_fp32(),
                    need_wmma_f16_rot(M, rt.ffn_down_type) ? d_x_rot_f16 : nullptr,
                    is_vtq_down, allow_adapair_mode);
              }
            } else {
#if defined(CX_ARCH_PACK_ADA)
              if (!is_fq_down && !rt.has_ffn_dn_lora && !cfg.exact_fp32_fitq && cfg.allow_imma && !cfg.force_wmma_fp16 &&
                  vx::quant::nvfp4::is_nvfp4(static_cast<int>(rt.ffn_down_type)) && ((rt.n_vram & 127) == 0)) {
                void* sp = nullptr;
                size_t sb = 0;
                resolve_unpack_scratch(/*in_ffn_phase=*/true, sp, sb);
                if (sp != nullptr &&
                    vx::arch::ada::can_ada_nvfp4_fp8_pre_quant_a(spec.n_embd, rt.n_vram, M, sb, -1, compute_stream)) {
                  kern::gpu::drain_prefill_overlap_if_pending(compute_stream, sp);
                  vx::arch::ada::launch_ada_glu_quantize_act_e4m3_128_sm89(
                      compute_stream, d_gate_buf, d_up_buf, M, rt.n_vram, spec.act == model::ActKind::GeGLU, sp);
                  pre_quant_ada_fp8 = true;
                }
              }
#endif
              if (!pre_quant_ada_fp8) {
                const int tot = M * rt.n_vram;
                h_f16 = (!is_fq_down) ? pre_cast_f16_buf_for(rt.ffn_down_type, M, rt.n_vram) : nullptr;
                const bool need_h_f32 = is_fq_down || (h_f16 == nullptr) || rt.has_ffn_dn_lora ||
                                        (rt.ffn_down_type == static_cast<uint32_t>(vx::GgmlType::Q8_0)) ||
                                        cfg.exact_fp32_fitq || !cfg.allow_imma || ((rt.n_vram & 63) != 0);
                kern::gpu::launch_glu_activate(
                    compute_stream, d_gate_buf, d_up_buf, tot, spec.act == model::ActKind::GeGLU,
                    need_h_f32 ? d_h_buf : nullptr, h_f16);
                if (is_fq_down) quant_fitq_act(d_h_buf, rt.n_vram, M, rt.n_vram, false, is_vtq_down, nullptr, rt.ffn_down_type);
              }
            }
            pt1(11);  // SwiGLU+Rot
            pt0();
            linear_gpu(rt.ffn_down_type, rt.d_down_vram, rt.rb_down_vram, spec.n_embd, rt.n_vram,
                       d_h_buf, rt.n_vram, M, fuse_down_res ? d_x : d_ffn_accum, spec.n_embd,
                       fuse_down_res, true, rt.down_vram_is_sp, nullptr, rt.down_scale2, h_f16, pre_quant_ada_fp8, rt.d_down_vram_row_scales);
            pt1(12);  // Down Linear
          } else {
            run_gpu_ffn_vram_slice(ls, rt, M, ffn_pre_rotated, is_prefill_chunk,
                                   fuse_down_res ? d_x : nullptr, fuse_down_res, ffn_xq_dst, ffn_pre_f16, ffn_pre_ada_fp8);
          }
          if (fuse_down_res && rt.d_b_ffn_down) {
            add_bias_rows(d_x, spec.n_embd, rt.d_b_ffn_down, M, spec.n_embd);
          }
          gpu_accum_initialized = true;
        }
        }  // !use_persistent_ffn

        if (rt.n_dma > 0) {
          AXD_CU_CK(cudaStreamWaitEvent(compute_stream, ev_dma_ready[pp], 0));
          uint8_t* base = d_dma_pingpong[pp];
          if (rt.dma_is_sp) {
            run_gpu_ffn_sp_slice(rt.ffn_type, base + rt.dma_gate_off, base + rt.dma_down_off,
                                 rt.rb_gu, rt.rb_down_dma, rt.n_dma, M, ffn_pre_rotated ? ffn_xq_dst : nullptr, gpu_accum_initialized,
                                 nullptr, rt.gate_scale2, rt.up_scale2, rt.down_scale2,
                                 rt.d_gu_dma_row_scales, rt.d_down_vram_row_scales);
          } else if (!rt.ffn_homog_gated) {
            run_gpu_ffn_hetero_slice(ls, rt,
                                     ls.has_ffn_gate ? (base + rt.dma_gate_off) : nullptr,
                                     base + rt.dma_up_off, base + rt.dma_down_off,
                                     rt.rb_down_dma, rt.n_vram, rt.n_dma, M, gpu_accum_initialized, false, false, nullptr,
                                     rt.d_gate_dma_row_scales, rt.d_up_dma_row_scales, rt.d_down_vram_row_scales);
          } else {
            run_gpu_ffn_slice(rt.ffn_type, base + rt.dma_gate_off, base + rt.dma_up_off, base + rt.dma_down_off,
                              rt.rb_gu, rt.rb_down_dma, rt.n_dma, M, gpu_accum_initialized, false,
                              nullptr, rt.gate_scale2, rt.up_scale2, rt.down_scale2,
                              rt.d_gate_dma_row_scales, rt.d_up_dma_row_scales, rt.d_down_vram_row_scales);
          }
          AXD_CU_CK(cudaEventRecord(ev_dma_consumed[pp], compute_stream));
          // Enqueue `l + 2` DMA IMMEDIATELY onto `dma_stream` BEFORE `cpu_pool->wait()` -> 0 PCIe bubble!
          enqueue_dma_l(l + 2);
          gpu_accum_initialized = true;
        }

        if (is_prefill_chunk && rt.n_cpu > 0) {
          AXD_CU_CK(cudaStreamWaitEvent(compute_stream, ev_pf_cpu_ready[pp], 0));
          uint8_t* base = d_pf_cpu_pingpong[pp];
          if (rt.pf_cpu_is_sp) {
            run_gpu_ffn_sp_slice(rt.ffn_type, base + rt.pf_cpu_gate_off, base + rt.pf_cpu_down_off,
                                 rt.rb_gu, rt.rb_down_cpu, rt.n_cpu, M, ffn_pre_rotated ? ffn_xq_dst : nullptr, gpu_accum_initialized,
                                 nullptr, rt.gate_scale2, rt.up_scale2, rt.down_scale2,
                                 rt.d_gu_cpu_row_scales, rt.d_down_vram_row_scales);
          } else if (!rt.ffn_homog_gated) {
            const uint8_t* pf_gate = ls.has_ffn_gate
                                         ? (rt.cpu_gate_in_vram ? rt.d_gate_cpu_router : (base + rt.pf_cpu_gate_off))
                                         : nullptr;
            run_gpu_ffn_hetero_slice(ls, rt, pf_gate, base + rt.pf_cpu_up_off, base + rt.pf_cpu_down_off,
                                     rt.rb_down_cpu, rt.n_vram + rt.n_dma, rt.n_cpu, M, gpu_accum_initialized,
                                     rt.cpu_gate_in_vram ? rt.router_is_sp : false, false, nullptr,
                                     rt.d_gate_cpu_row_scales, rt.d_up_cpu_row_scales, rt.d_down_vram_row_scales);
          } else {
            const uint8_t* pf_gate = rt.cpu_gate_in_vram ? rt.d_gate_cpu_router : (base + rt.pf_cpu_gate_off);
            run_gpu_ffn_slice(rt.ffn_type, pf_gate, base + rt.pf_cpu_up_off, base + rt.pf_cpu_down_off,
                              rt.rb_gu, rt.rb_down_cpu, rt.n_cpu, M, gpu_accum_initialized,
                              rt.cpu_gate_in_vram ? rt.router_is_sp : false,
                              nullptr, rt.gate_scale2, rt.up_scale2, rt.down_scale2,
                              rt.d_gate_cpu_row_scales, rt.d_up_cpu_row_scales, rt.d_down_vram_row_scales);
          }
          AXD_CU_CK(cudaEventRecord(ev_pf_cpu_consumed[pp], compute_stream));
          if (l + 2 < spec.n_layer && layers[l + 2].h_pf_registered) enqueue_pf_l(l + 2);
          gpu_accum_initialized = true;
        }

        if (!gpu_accum_initialized) {
          AXD_CU_CK(cudaMemsetAsync(d_ffn_accum, 0, static_cast<size_t>(M) * spec.n_embd * sizeof(float), compute_stream));
        }
        if (!fuse_down_res && rt.d_b_ffn_down) {
          add_bias_rows(d_ffn_accum, spec.n_embd, rt.d_b_ffn_down, M, spec.n_embd);
        }

        if (run_cpu_avx2 || (plan.hw.is_wddm && any_offload_slice)) {
          (void)cudaStreamQuery(dma_stream);
          (void)cudaStreamQuery(compute_stream);
        }

        if (run_cpu_avx2) {
          const auto tx0 = std::chrono::steady_clock::now();
          if (cpu_use_prequant) {
            host_spin_wait_flag(h_x_ready_flag, expected_ready_tag, compute_stream);
          } else {
            host_spin_wait_event(ev_x_ready);
          }
          const auto tx1 = std::chrono::steady_clock::now();
          kern::cpu::CpuFfnSlice csl;
          csl.type = rt.ffn_type;
          csl.gate_type = rt.ffn_gate_type;
          csl.up_type = rt.ffn_up_type;
          csl.down_type = rt.ffn_down_type;
          csl.has_gate = ls.has_ffn_gate;
          csl.n_embd = spec.n_embd;
          csl.n_cpu = rt.n_cpu;
          csl.rb_gu = rt.rb_gu;
          csl.rb_gate = rt.rb_gate;
          csl.rb_up = rt.rb_up;
          csl.rb_down = rt.rb_down_cpu;
          csl.gate_scale2 = rt.gate_scale2;
          csl.up_scale2 = rt.up_scale2;
          csl.down_scale2 = rt.down_scale2;
          if (!rt.h_gate_cpu_row_scales.empty()) csl.gate_row_scales = rt.h_gate_cpu_row_scales.data();
          if (!rt.h_up_cpu_row_scales.empty()) csl.up_row_scales = rt.h_up_cpu_row_scales.data();
          if (!rt.h_down_row_scales.empty()) csl.down_row_scales = rt.h_down_row_scales.data();
          if (!rt.h_b_ffn_gate.empty()) csl.b_gate = rt.h_b_ffn_gate.data() + rt.n_vram + rt.n_dma;
          if (!rt.h_b_ffn_up.empty()) csl.b_up = rt.h_b_ffn_up.data() + rt.n_vram + rt.n_dma;
          csl.stripes = rt.cpu_stripes.data();
          csl.num_stripes = static_cast<int>(rt.cpu_stripes.size());
          if (cpu_use_prequant) {
            csl.prequant_x = reinterpret_cast<const kern::cpu::CpuPreQuantAct128*>(h_xq_pin);
          }
          if (rt.cpu_gate_in_vram) {
            csl.gate_act_in = h_gate_act_pin;
            csl.skip_ratio = static_cast<float>(plan.opts.cpu_geglu_skip_ratio);
          }
          cpu_pool->launch_async(spec.act, csl, h_x_pin, spec.n_embd, M, h_y_cpu_mapped, spec.n_embd);
          cpu_pool->wait();
          const auto tx2 = std::chrono::steady_clock::now();
          step_xw_ms += std::chrono::duration<double, std::milli>(tx1 - tx0).count();
          step_cpu_ms += std::chrono::duration<double, std::milli>(tx2 - tx1).count();
        }

        // Prefetch next layer's QKV+Gate on unpack_stream behind PostFFNNorm + next AttnNorm+Rot!
        if (l + 1 < stage.l_end && layers[l + 1].attn_homog) {
          const auto& nxt = layers[l + 1];
          const auto& nls = spec.layers[l + 1];
          const bool nxt_packed_d128 =
              !nls.k_eq_v && nls.head_dim == 128 && (nls.rope_dim == 0 || nls.rope_dim == 128) &&
              !nls.rope_proportional && !nls.has_v_norm;
          const bool nxt_packed_gemma4 =
              (nls.rope_llama3_factor == 1.0f) &&
              ((!nls.k_eq_v && nls.head_dim == 256 && nls.rope_dim == 256 && !nls.rope_proportional) ||
               (nls.k_eq_v && nls.head_dim == 512 && nls.rope_dim == 128 && nls.rope_proportional));
          const bool nxt_packed = !nxt.has_qkv_lora && (!is_trellis128_type(nxt.attn_type) || use_wmma_fp16) &&
                                  is_prefill_chunk && (M >= 32) && (d_w_full_f16 != nullptr) &&
                                  (d_gate_buf != nullptr) && (nxt.qkvg_rows <= 2 * max_n_ff) &&
                                  (nxt_packed_d128 || nxt_packed_gemma4) &&
                                  spec.rope_neox && !nls.needs_custom_rope_table() &&
                                  !nxt.d_bq && !nxt.d_bk && !nxt.d_bv &&
                                  (!nls.has_attn_gate || (is_trellis128_type(nxt.attn_type) && is_trellis128_type(nxt.wo_type) && (nls.q_dim() % 128 == 0)));
          maybe_prefetch_vtq_strip0(nxt.attn_type, nxt.d_qkvg, nxt.qkvg_rows, spec.n_embd,
                                    nxt_packed ? nxt.qkvg_rows : nls.q_dim(),
                                    nxt.qkvg_is_sp, is_prefill_chunk, M);
        }

        if (!fuse_down_res) {
          const bool nxt_has_engram =
              engram_step_active && (l + 1 < stage.l_end) && layers[l + 1].has_engram_adapter;
          const bool can_fuse_next_attn =
              !layer_has_ple && is_rmsnorm && (l + 1 < stage.l_end) && layers[l + 1].attn_homog &&
              !layers[l + 1].has_qkv_lora && !nxt_has_engram &&
              is_trellis128_type(layers[l + 1].attn_type) && (spec.n_embd % 128 == 0);
          const bool fused_lm_ok = can_use_fused_fitq_lm_argmax(M, need_host_logits, want_top20, keep_device_logits);
          const bool can_fuse_final =
              !layer_has_ple && stage.is_last && is_rmsnorm && (l + 1 == stage.l_end) && (!skip_lm_head) && (!last_token_logits_only) &&
              ((M <= logit_row_cap) || fused_lm_ok) &&
              is_trellis128_type(head_type) && (spec.n_embd % 128 == 0);
          const bool can_fuse_next_attn_raw =
              !layer_has_ple && is_rmsnorm && (l + 1 < stage.l_end) && layers[l + 1].attn_homog &&
              !layers[l + 1].has_qkv_lora && !nxt_has_engram && !is_trellis128_type(layers[l + 1].attn_type);
          const bool can_fuse_final_raw =
              !layer_has_ple && stage.is_last && is_rmsnorm && (l + 1 == stage.l_end) && (!skip_lm_head) &&
              (!last_token_logits_only) && (M <= logit_row_cap) && !is_trellis128_type(head_type);
          const float* cpu_sub2 = run_cpu_avx2 ? d_y_cpu_mapped : nullptr;
          const int cpu_lds2 = run_cpu_avx2 ? spec.n_embd : 0;
          if (can_fuse_next_attn) {
            pt0();
            const bool need_xq = !skip_int8_xq_for_sp();
            kern::gpu::launch_postnorm_res_and_fitq_act(
                compute_stream, d_x, spec.n_embd, d_ffn_accum, spec.n_embd,
                ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr, post_eps, rt.d_layer_scalar,
                layers[l + 1].d_attn_norm, spec.rms_eps, M, spec.n_embd, spec.norm_add_unit_offset,
                nullptr, spec.n_embd,
                need_xq ? d_xq : nullptr,
                opt_x_rot_fp32(),
                opt_x_sum_fp32(),
                need_wmma_f16_rot(M, layers[l + 1].attn_type) ? d_x_rot_f16 : nullptr,
                is_vtq_type(layers[l + 1].attn_type),
                cpu_sub2, cpu_lds2, allow_adapair_mode);
            next_attn_pre_rotated = true;
            pt1(1);  // Fused PostFFNNorm+Res+y_cpu+NextAttnNorm+Rot
          } else if (can_fuse_final) {
            pt0();
            const bool need_xq = !skip_int8_xq_for_sp();
            kern::gpu::launch_postnorm_res_and_fitq_act(
                compute_stream, d_x, spec.n_embd, d_ffn_accum, spec.n_embd,
                ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr, post_eps, rt.d_layer_scalar,
                d_output_norm, spec.rms_eps, M, spec.n_embd, spec.norm_add_unit_offset,
                nullptr, spec.n_embd,
                need_xq ? d_xq : nullptr,
                opt_x_rot_fp32(),
                opt_x_sum_fp32(),
                need_wmma_f16_rot(M, head_type) ? d_x_rot_f16 : nullptr,
                is_vtq_type(head_type),
                cpu_sub2, cpu_lds2, allow_adapair_mode);
            final_pre_rotated = true;
            pt1(8);  // Fused PostFFNNorm+Res+y_cpu+FinalNorm+Rot
          } else if (can_fuse_next_attn_raw) {
            pt0();
            void* ada_sp = nullptr;
            if (can_pre_quant_ada_fp8_act(layers[l + 1].attn_type, layers[l + 1].qkvg_rows, spec.n_embd, M,
                                          /*in_ffn_phase=*/false, 8192, ada_sp)) {
#if defined(CX_ARCH_PACK_ADA)
              kern::gpu::drain_prefill_overlap_if_pending(compute_stream, ada_sp);
              vx::arch::ada::launch_ada_postnorm_res_rmsnorm_quantize_e4m3_128_sm89(
                  compute_stream, d_x, spec.n_embd, d_ffn_accum, spec.n_embd, cpu_sub2, cpu_lds2,
                  ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr, rt.d_layer_scalar,
                  layers[l + 1].d_attn_norm, M, spec.n_embd, post_eps, spec.rms_eps,
                  spec.norm_add_unit_offset, ada_sp);
              next_attn_pre_normed = true;
              next_attn_pre_f16 = nullptr;
              next_attn_pre_ada_fp8 = true;
#endif
            } else {
              __half* next_f16 = pre_cast_f16_buf_for(layers[l + 1].attn_type, M, spec.n_embd);
              kern::gpu::launch_postnorm_res_rmsnorm_f16(
                  compute_stream, M,
                  d_x, spec.n_embd, d_ffn_accum, spec.n_embd, cpu_sub2, cpu_lds2,
                  ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr, rt.d_layer_scalar,
                  layers[l + 1].d_attn_norm, spec.n_embd, post_eps, spec.rms_eps, spec.norm_add_unit_offset,
                  d_x_norm, spec.n_embd, next_f16);
              next_attn_pre_normed = true;
              next_attn_pre_f16 = next_f16;
              next_attn_pre_ada_fp8 = false;
            }
            pt1(8);  // Fused PostFFNNorm+Res+NextAttnNorm+F16/FP8
          } else if (can_fuse_final_raw) {
            pt0();
            __half* fin_f16 = pre_cast_f16_buf_for(head_type, M, spec.n_embd);
            kern::gpu::launch_postnorm_res_rmsnorm_f16(
                compute_stream, M,
                d_x, spec.n_embd, d_ffn_accum, spec.n_embd, cpu_sub2, cpu_lds2,
                ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr, rt.d_layer_scalar,
                d_output_norm, spec.n_embd, post_eps, spec.rms_eps, spec.norm_add_unit_offset,
                d_x_norm, spec.n_embd, fin_f16);
            final_pre_normed = true;
            final_pre_f16 = fin_f16;
            pt1(8);  // Fused PostFFNNorm+Res+FinalNorm+F16
          } else {
            pt0();
            kern::gpu::k_sublayer_postnorm_residual<<<M, 256, 0, compute_stream>>>(
                d_x, spec.n_embd,
                d_ffn_accum, spec.n_embd,
                cpu_sub2, spec.n_embd,
                ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr,
                layer_has_ple ? nullptr : rt.d_layer_scalar, spec.n_embd, post_eps, spec.norm_add_unit_offset);
            pt1(8);  // PostNorm+Res
          }
        }

        // Gemma 4 Small (E2B / E4B) Per-Layer Embedding Residual Injection (`x = (x + post_norm(proj(gelu(gate(x)) * ple_l))) * layer_scalar`)
        if (layer_has_ple) {
          if (is_trellis128_type(rt.ple_gate_type) && (spec.n_embd % 128 == 0)) {
            quant_fitq_act(d_x, spec.n_embd, M, spec.n_embd, false, is_vtq_type(rt.ple_gate_type));
          }
          linear_gpu(rt.ple_gate_type, rt.d_ple_gate, rt.rb_ple_gate, spec.ple_dim, spec.n_embd,
                     d_x, spec.n_embd, M, d_ple_gate_buf, spec.ple_dim, false, false, rt.ple_gate_is_sp,
                     nullptr, rt.ple_gate_scale2);
          const int ple_tot = M * spec.ple_dim;
          kern::gpu::k_ple_gelu_mul_slice<<<(ple_tot + 255) / 256, 256, 0, compute_stream>>>(
              d_ple_gate_buf, d_ple_all, M, spec.n_layer, l, spec.ple_dim);
          if (is_trellis128_type(rt.ple_proj_type) && (spec.ple_dim % 128 == 0)) {
            quant_fitq_act(d_ple_gate_buf, spec.ple_dim, M, spec.ple_dim, false, is_vtq_type(rt.ple_proj_type));
          }
          linear_gpu(rt.ple_proj_type, rt.d_ple_proj, rt.rb_ple_proj, spec.n_embd, spec.ple_dim,
                     d_ple_gate_buf, spec.ple_dim, M, d_proj_tmp, spec.n_embd, false, false, rt.ple_proj_is_sp,
                     nullptr, rt.ple_proj_scale2);
          kern::gpu::k_sublayer_postnorm_residual<<<M, 256, 0, compute_stream>>>(
              d_x, spec.n_embd, d_proj_tmp, spec.n_embd, nullptr, 0,
              rt.d_ple_post_norm, rt.d_layer_scalar, spec.n_embd, post_eps, spec.norm_add_unit_offset);
        }

        const int cur_min_tap_pos =
            (batch_args != nullptr) ? 0 : slot_prefill_tap_min_pos(active_prefill_slot);
        if (d_tap_bf16 != nullptr && !tap_layer_ids.empty() &&
            (!is_prefill_chunk || cur_min_tap_pos <= 0 || (prefix_before + M > cur_min_tap_pos))) {
          const int num_taps = static_cast<int>(tap_layer_ids.size());
          const int tap_tot = M * spec.n_embd;
          for (int ts = 0; ts < num_taps; ++ts) {
            if (tap_layer_ids[static_cast<size_t>(ts)] == l) {
              k_pack_layer_tap_bf16<<<(tap_tot + 255) / 256, 256, 0, compute_stream>>>(
                  d_x, spec.n_embd, M, ts, num_taps, d_tap_bf16);
            }
          }
        }
        // Flush WDDM command queue every 8 layers during large prefill chunks to stay within the 2s TDR window.
        if (plan.hw.is_wddm && is_prefill_chunk && M >= 512 && (((l - stage.l_begin + 1) & 7) == 0)) {
          (void)cudaStreamQuery(compute_stream);
        }
      }

      pt0();
      if (h_out_hidden_override != nullptr) {
        AXD_CU_CK(cudaMemcpyAsync(h_out_hidden_override, d_x,
                                  static_cast<size_t>(M) * spec.n_embd * sizeof(float),
                                  cudaMemcpyDeviceToHost, compute_stream));
      }
      // ---- 3. Final Norm + LM Head ----
      if (!skip_lm_head && stage.is_last) {
        const int logit_rows = last_token_logits_only ? 1 : M;
        const float* d_final_base = last_token_logits_only ? (d_x + static_cast<size_t>(M - 1) * spec.n_embd) : d_x;
        run_lm_head_rows(d_final_base, logit_rows, final_pre_rotated, need_host_logits, want_top20,
                         keep_device_logits, pt0, pt1, final_pre_normed, final_pre_f16);
      } else {
        pt1(13);
      }
      if (!is_prefill_chunk) {
        if (prof_now) {
          dec_prof_steps += 1;
          dec_prof_last_m = M;
        }
        stats.last_step_cpu_ms = step_cpu_ms;
        stats.last_step_xwait_ms = step_xw_ms;
      } else {
        if (prof_now) {
          pf_prof_chunks += 1;
          pf_prof_tokens += M;
        }
      }
    };

    if (full_vram_decode && !cuda_graph_disabled) {
      bool long_rope = false;
      uint64_t split_sig = 0;
      for (int l = 0; l < spec.n_layer; ++l) {
        const auto& ls = spec.layers[static_cast<size_t>(l)];
        const auto& rt = layers[static_cast<size_t>(l)];
        if (rt.d_rope_inv_freq_long != nullptr && (prefix_before + M) > ls.rope_llama3_orig_ctx) {
          long_rope = true;
          split_sig ^= (0x9E3779B97F4A7C15ULL + static_cast<uint64_t>(l) * 0xBF58476D1CE4E5B9ULL);
        }
        if (batch_args != nullptr && !kv_fp4 && kv_xq_bits == 0) {
          const int ns = kern::gpu::compute_flash_batch_splits(
              M, batch_args->n_seqs, batch_args->max_seq_toks, batch_args->max_prefix_len,
              ls.n_head, ls.n_head_kv, ls.head_dim, ls.is_sliding, ls.sliding_window,
              h_tree_mask != nullptr);
          split_sig ^= (static_cast<uint64_t>(ns) + 1ULL) *
                       (0x9E3779B97F4A7C15ULL + static_cast<uint64_t>(l) * 0x94D049BB133111EBULL);
        } else if (batch_args != nullptr && kv_xq_bits > 0) {
          const int eff_h =
              (ls.is_sliding && ls.sliding_window > 0 && batch_args->max_prefix_len > ls.sliding_window)
                  ? ls.sliding_window
                  : batch_args->max_prefix_len;
          const int xq_bkt = (eff_h < 256) ? 0 : ((eff_h < 512) ? 1 : ((eff_h < 1024) ? 2 : 3));
          split_sig ^= (static_cast<uint64_t>(xq_bkt) + 1ULL) *
                       (0x9E3779B97F4A7C15ULL + static_cast<uint64_t>(l) * 0x94D049BB133111EBULL);
        }
      }
      const DecodeGraphKey key = make_decode_graph_key(
          M, h_slots_swa != nullptr, h_slots_glob != nullptr, h_tree_mask != nullptr,
          last_token_logits_only, need_host_logits, want_top20,
          (d_tap_bf16 != nullptr && !tap_layer_ids.empty()), gpu_vtq_deq,
          /*kv_split_bucket=*/0, skip_lm_head, (eff_d_vision_block_id != nullptr), long_rope,
          keep_device_logits, kv_fp4, (batch_args != nullptr),
          use_paged_kv && (batch_args != nullptr || single_bt_glob != nullptr),
          batch_args ? batch_args->n_seqs : 1,
          batch_args ? batch_args->max_seq_toks : M,
          split_sig,
          static_cast<uint8_t>(kv_xq_bits));

      DecodeGraphEntry* entry = nullptr;
      for (auto& g : decode_graphs) {
        if (g.key == key) { entry = &g; break; }
      }
      if (!entry && decode_graphs.size() < 16) {
        decode_graphs.push_back(DecodeGraphEntry{key, 0, nullptr});
        entry = &decode_graphs.back();
      }
      if (entry) {
        if (entry->exec) {
          const cudaError_t lerr = cudaGraphLaunch(entry->exec, compute_stream);
          if (lerr == cudaSuccess) {
            stats.last_step_cpu_ms = 0.0;
            stats.last_step_xwait_ms = 0.0;
            return;
          }
          if (lerr != cudaErrorMemoryAllocation) AXD_CU_CK(lerr);
          (void)cudaGetLastError();
          AXD_CU_CK(cudaStreamSynchronize(compute_stream));
          clear_decode_graphs();
          cuda_graph_disabled = true;
        } else if (entry->seen == 0) {
          // Run 1st call eagerly so all lazy static allocations / cudaFuncSetAttribute complete BEFORE capture!
          entry->seen = 1;
          emit_gpu_forward();
          return;
        } else {
          // Capture on 2nd call for this shape (RAII guard guarantees end-capture on exception unwind):
#if defined(CX_ARCH_PACK_HOPPER)
          vx::arch::hopper::prealloc_hopper_fa3_splitkv_scratch(cfg.device, compute_stream);
#endif
          cudaError_t launch_err = cudaSuccess;
          cudaGraph_t graph = nullptr;
          {
            vx::gpu::ScopedStreamCapture cap(compute_stream);
            if (cap.active) {
              emit_gpu_forward();
              const cudaError_t cap_end = cap.end(&graph);
              if (cap_end == cudaSuccess && graph != nullptr) {
                cudaGraphExec_t exec = nullptr;
                if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess && exec != nullptr) {
                  (void)cudaGraphDestroy(graph);
                  launch_err = cudaGraphLaunch(exec, compute_stream);
                  if (launch_err == cudaSuccess) {
                    entry->exec = exec;
                    stats.last_step_cpu_ms = 0.0;
                    stats.last_step_xwait_ms = 0.0;
                    return;
                  }
                  (void)cudaGraphExecDestroy(exec);
                } else {
                  (void)cudaGraphDestroy(graph);
                }
              } else if (graph != nullptr) {
                (void)cudaGraphDestroy(graph);
              }
            }
          }
          if (launch_err != cudaSuccess && launch_err != cudaErrorMemoryAllocation) {
            AXD_CU_CK(launch_err);
          }
          (void)cudaGetLastError();
          AXD_CU_CK(cudaStreamSynchronize(compute_stream));
          clear_decode_graphs();
          cuda_graph_disabled = true;
        }
      }
    }

    emit_gpu_forward();
    if (init_mu_this_step) {
      slot_mu_frozen[static_cast<size_t>(active_prefill_slot)] = 1u;
    }
  }

  // Run Final Norm + LM Head + Softcap/Argmax on `[logit_rows, spec.n_embd]` stored at `d_in`.
  // Used by batched prefill (`prefill_batch`) to score ONLY the `n_finished <= C` prompt tails after skipping LM head
  // during the full `total_m`-token Transformer body pass!
  void run_lm_head_rows(const float* d_in, int logit_rows, bool need_host_logits, bool want_top20) {
    if (!stage.is_last || logit_rows <= 0) return;
    last_logits_scaled = need_host_logits;
    const bool head_fq = is_trellis128_type(head_type);
    const bool head_vtq = is_vtq_type(head_type);
    for (int l_off = 0; l_off < logit_rows; l_off += logit_row_cap) {
      const int cur_rows = std::min(logit_row_cap, logit_rows - l_off);
      const float* d_final_in = d_in + static_cast<size_t>(l_off) * spec.n_embd;
      const __half* head_pre_f16 = nullptr;
      if (spec.norm_kind == model::NormKind::RMSNorm && head_fq && (spec.n_embd % 128 == 0)) {
        const bool need_xq = !skip_int8_xq_for_sp();
        kern::gpu::launch_rmsnorm_and_fitq_act(
            compute_stream, d_final_in, spec.n_embd, d_output_norm, spec.n_embd, cur_rows,
            spec.rms_eps, spec.norm_add_unit_offset,
            nullptr, spec.n_embd, nullptr, 0,
            need_xq ? d_xq : nullptr,
            opt_x_rot_fp32(),
            opt_x_sum_fp32(),
            need_wmma_f16_rot(cur_rows, head_type) ? d_x_rot_f16 : nullptr,
            head_vtq, nullptr, nullptr, nullptr, 0, allow_adapair_mode);
      } else {
        __half* fin_f16 = (spec.norm_kind == model::NormKind::RMSNorm && !head_fq)
                              ? pre_cast_f16_buf_for(head_type, cur_rows, spec.n_embd)
                              : nullptr;
        apply_norm_rows(d_final_in, d_output_norm, d_output_norm_bias, cur_rows, d_x_norm, nullptr, fin_f16);
        head_pre_f16 = fin_f16;
        if (head_fq) quant_fitq_act(d_x_norm, spec.n_embd, cur_rows, spec.n_embd, /*force_need_xq=*/false, head_vtq);
      }
      linear_gpu(head_type, d_output_head, head_rb, spec.n_vocab, spec.n_embd,
                 d_x_norm, spec.n_embd, cur_rows, d_logits, spec.n_vocab, false, false, head_is_sp,
                 nullptr, head_scale2, head_pre_f16, false, d_head_row_scales);
      if (want_top20) {
        kern::gpu::launch_logit_softcap_and_topk20(
            compute_stream, d_logits, cur_rows, spec.n_vocab,
            spec.final_logit_softcap, spec.output_multiplier,
            need_host_logits, d_top20_s1_val, d_top20_s1_idx,
            d_top20_val, d_top20_idx, d_argmax + l_off);
      } else {
        kern::gpu::launch_logit_softcap_and_argmax(
            compute_stream, d_logits, cur_rows, spec.n_vocab,
            spec.final_logit_softcap, d_argmax + l_off, spec.output_multiplier,
            need_host_logits, d_argmax_pval, d_argmax_pidx);
      }
    }
  }

  // Layer-First Super-Chunk Offload Prefill (`S_cap = 1024..4096` tokens, `micro_tile = max_batch`):
  // Streams each layer's entire offloaded FFN (`h_dma_slab` + `h_pf_fitq_slab`) over PCIe ONLY ONCE per Super-Chunk
  // (`4x-8x` less PCIe H2D traffic!) while hiding 100% of H2D latency behind `n_tiles` of Attention + Static VRAM FFN!
  // On 2-norm FITQ-SP8 models (e.g. Muse-Glimmer-1.5-30B), uses compact `direct_res_mode` (`d_sc_x` + `d_sc_xq` = only
  // `133 MiB` for `S=4096`, zero `d_sc_ffn`, zero `FFNNorm+Rot` recompute, zero `PostNorm+Res`!).
  bool try_prefill_layer_first_superchunk(std::span<const int32_t> prompt_tokens,
                                          float* last_logits_out,
                                          std::span<const MultimodalEmbedSpan> mm_spans,
                                          int micro_tile,
                                          int32_t& out_next_tok,
                                          bool keep_device_logits = false) {
    const size_t total = prompt_tokens.size();
    if (micro_tile <= 0 || total <= static_cast<size_t>(micro_tile)) return false;

    const int embd_nb128 = (spec.n_embd + 127) / 128;
    bool direct_res_mode = (spec.norm_kind == model::NormKind::RMSNorm) &&
                           (!cfg.exact_fp32_fitq) && (!need_xq_fp32_fallback) && (!use_wmma_fp16) && ((spec.n_embd % 128) == 0);
    if (direct_res_mode) {
      for (int l = 0; l < spec.n_layer; ++l) {
        const auto& ls = spec.layers[l];
        const auto& rt = layers[l];
        if (!rt.attn_homog || !rt.ffn_homog_gated || ls.has_o_bias || ls.has_ffn_bias ||
            ls.has_post_ffn_norm || rt.d_layer_scalar != nullptr ||
            !is_trellis128_type(rt.ffn_type) || is_vtq_type(rt.ffn_type) ||
            !is_trellis128_type(rt.ffn_down_type) || is_vtq_type(rt.ffn_down_type) ||
            (rt.n_dma > 0 && !rt.dma_is_sp) || (rt.n_cpu > 0 && !rt.pf_cpu_is_sp)) {
          direct_res_mode = false;
          break;
        }
      }
    }

    const size_t bytes_per_tok =
        direct_res_mode
            ? (static_cast<size_t>(spec.n_embd) * sizeof(float) +
               static_cast<size_t>(embd_nb128) * sizeof(kern::gpu::FitqAct128) + sizeof(int32_t))
            : (2ull * static_cast<size_t>(spec.n_embd) * sizeof(float) + sizeof(int32_t));

    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    const uint64_t nvml_free = plan::query_physical_free_vram_bytes(cfg.device, dev_pci_bus_id);
    if (nvml_free > 0) free_b = static_cast<size_t>(nvml_free);
    const size_t base_guard = plan.hw.is_wddm ? (320ull << 20) : (160ull << 20);
    const size_t safety_reserve = std::max<size_t>(base_guard, cfg.reserved_vram_after_engine + (192ull << 20));
    if (free_b <= safety_reserve) return false;
    const size_t avail_b = free_b - safety_reserve;

    const size_t aligned_total = ((total + static_cast<size_t>(micro_tile) - 1) / static_cast<size_t>(micro_tile)) *
                                 static_cast<size_t>(micro_tile);
    size_t max_sc = std::min<size_t>(4096ull, aligned_total);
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
      kern::gpu::FitqAct128* d_sc_xq = nullptr;
      int32_t* d_sc_pos = nullptr;
      ~ScVramGuard() {
        if (d_sc_x) (void)cudaFree(d_sc_x);
        if (d_sc_ffn) (void)cudaFree(d_sc_ffn);
        if (d_sc_xq) (void)cudaFree(d_sc_xq);
        if (d_sc_pos) (void)cudaFree(d_sc_pos);
      }
    } sc;

    if (cudaMalloc(&sc.d_sc_x, sc_cap * static_cast<size_t>(spec.n_embd) * sizeof(float)) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    if (direct_res_mode) {
      if (cudaMalloc(&sc.d_sc_xq, sc_cap * static_cast<size_t>(embd_nb128) * sizeof(kern::gpu::FitqAct128)) !=
          cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
    } else {
      if (cudaMalloc(&sc.d_sc_ffn, sc_cap * static_cast<size_t>(spec.n_embd) * sizeof(float)) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
    }
    if (cudaMalloc(&sc.d_sc_pos, sc_cap * sizeof(int32_t)) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }

    const bool want_taps = ((on_slot_prefill_tap_chunk || on_prefill_tap_chunk) &&
                            d_tap_bf16 != nullptr && !tap_layer_ids.empty());
    struct ScopedFlag {
      bool& ref;
      bool prev;
      ScopedFlag(bool& r, bool v) : ref(r), prev(r) { ref = v; }
      ~ScopedFlag() { ref = prev; }
    } imma4_scope(cur_prefill_imma4, true);
    const int num_taps = want_taps ? static_cast<int>(tap_layer_ids.size()) : 0;
    const int tap_chunk_cap = std::max(1, std::min(max_batch, kPrefillChunkSize));
    std::vector<std::vector<uint16_t>> h_sc_taps_slot;
    std::vector<uint16_t> h_tap_interleave;
    if (want_taps) {
      h_sc_taps_slot.resize(static_cast<size_t>(num_taps));
      for (int ts = 0; ts < num_taps; ++ts) {
        h_sc_taps_slot[static_cast<size_t>(ts)].resize(sc_cap * static_cast<size_t>(spec.n_embd));
      }
      h_tap_interleave.resize(static_cast<size_t>(tap_chunk_cap) * static_cast<size_t>(num_taps) *
                              static_cast<size_t>(spec.n_embd));
    }

    const bool prof_now = pf_prof_enabled;
    auto pt0 = [&]() {
      if (prof_now) AXD_CU_CK(cudaEventRecord(pf_ev0, compute_stream));
    };
    auto pt1 = [&](int bucket) {
      if (prof_now) {
        AXD_CU_CK(cudaEventRecord(pf_ev1, compute_stream));
        AXD_CU_CK(cudaEventSynchronize(pf_ev1));
        float dt = 0.0f;
        (void)cudaEventElapsedTime(&dt, pf_ev0, pf_ev1);
        pf_prof_ms[bucket] += static_cast<double>(dt);
      }
    };
    if (prof_now) {
      std::printf("[PREFILL-SC] total=%zu sc_cap=%zu micro=%d mode=%s vram=%.1f MiB\n",
                  total, sc_cap, micro_tile, direct_res_mode ? "direct_res" : "sc_ffn",
                  (sc_cap * bytes_per_tok) / 1048576.0);
    }

    std::vector<int32_t> h_sc_pos(sc_cap);

    for (size_t sc_off = 0; sc_off < total; sc_off += sc_cap) {
      const int S_len = static_cast<int>(std::min<size_t>(sc_cap, total - sc_off));
      const bool is_last_sc = (sc_off + static_cast<size_t>(S_len) == total);
      const int sc_base_pos = slot_seq_len[static_cast<size_t>(active_prefill_slot)];
      const int n_tiles = (S_len + micro_tile - 1) / micro_tile;

      for (int i = 0; i < S_len; ++i) h_sc_pos[static_cast<size_t>(i)] = sc_base_pos + i;
      AXD_CU_CK(cudaMemcpyAsync(sc.d_sc_pos, h_sc_pos.data(),
                                static_cast<size_t>(S_len) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, compute_stream));

      // 1. Stage Embeddings + Multimodal Scatter for entire SuperChunk into `sc.d_sc_x`!
      pt0();
      for (int t = 0; t < n_tiles; ++t) {
        const int t_off = t * micro_tile;
        const int m_t = std::min(micro_tile, S_len - t_off);
        float* d_xt = sc.d_sc_x + static_cast<size_t>(t_off) * spec.n_embd;
        bool gpu_vtq_deq = false;
        const int32_t* sc_gather_toks =
            (can_gpu_gather_nvfp4_embd() && d_prefill_tokens != nullptr && m_t <= max_batch)
                ? d_prefill_tokens
                : nullptr;
        stage_embeddings_h2d_only(prompt_tokens.data() + sc_off + static_cast<size_t>(t_off), m_t, gpu_vtq_deq, d_xt);
        run_embedding_gpu_ops(m_t, gpu_vtq_deq, d_xt, sc_gather_toks);
        // Ensure pinned host staging buffers (`h_embd_raw_pin` / `h_embd_stage_pin`) are fully consumed before next tile!
        if (sc_gather_toks == nullptr && (gpu_vtq_deq || (m_t <= kMaxSpecWindow && h_embd_stage_pin != nullptr))) {
          AXD_CU_CK(cudaStreamSynchronize(compute_stream));
        }
      }
      const int sc_lo = static_cast<int>(sc_off);
      const int sc_hi = sc_lo + S_len;
      for (const auto& sp : mm_spans) {
        if (sp.num_tokens <= 0 || !sp.embeds_f32) continue;
        const int s_lo = std::max(sc_lo, sp.token_offset);
        const int s_hi = std::min(sc_hi, sp.token_offset + sp.num_tokens);
        if (s_lo < s_hi) {
          const size_t row_skip = static_cast<size_t>(s_lo - sp.token_offset);
          AXD_CU_CK(cudaMemcpyAsync(
              sc.d_sc_x + static_cast<size_t>(s_lo - sc_lo) * spec.n_embd,
              sp.embeds_f32 + row_skip * static_cast<size_t>(spec.n_embd),
              static_cast<size_t>(s_hi - s_lo) * spec.n_embd * sizeof(float),
              cudaMemcpyHostToDevice, compute_stream));
        }
      }
      pt1(0);  // Embed + RMSNorm + Multimodal scatter

      // Depth-2 Bubble-Free PCIe DMA pipeline for this SuperChunk (streams each layer's offload ONCE per S_len tokens!).
      int next_dma_l = 0;
      int next_pf_l = 0;
      auto enqueue_dma_l = [&](int l) {
        if (l < 0 || l >= spec.n_layer || l < next_dma_l) return;
        next_dma_l = l + 1;
        const auto& rt = layers[l];
        if (rt.n_dma <= 0) return;
        const int pp = l & 1;
        if (l == 0 && layer0_dma_prefetched) {
          layer0_dma_prefetched = false;
          dma_pp_in_use[pp] = true;
          return;
        }
        if (dma_pp_in_use[pp]) {
          AXD_CU_CK(cudaStreamWaitEvent(dma_stream, ev_dma_consumed[pp], 0));
        }
        AXD_CU_CK(cudaMemcpyAsync(d_dma_pingpong[pp], rt.h_dma_slab, rt.dma_total_bytes,
                                  cudaMemcpyHostToDevice, dma_stream));
        AXD_CU_CK(cudaEventRecord(ev_dma_ready[pp], dma_stream));
        dma_pp_in_use[pp] = true;
      };
      auto enqueue_pf_l = [&](int l) {
        if (l < 0 || l >= spec.n_layer || l < next_pf_l) return;
        next_pf_l = l + 1;
        const auto& rt = layers[l];
        if (rt.n_cpu <= 0 || !rt.h_pf_fitq_slab) return;
        const int pp = l & 1;
        if (pf_cpu_pp_in_use[pp]) {
          if (rt.h_pf_registered) {
            AXD_CU_CK(cudaStreamWaitEvent(dma_stream, ev_pf_cpu_consumed[pp], 0));
          } else {
            host_spin_wait_event(ev_pf_cpu_consumed[pp]);
          }
        }
        if (rt.h_pf_registered) {
          AXD_CU_CK(cudaMemcpyAsync(d_pf_cpu_pingpong[pp], rt.h_pf_fitq_slab, rt.pf_cpu_total_bytes,
                                    cudaMemcpyHostToDevice, dma_stream));
        } else {
          std::memcpy(h_pf_cpu_stage[pp], rt.h_pf_fitq_slab, rt.pf_cpu_total_bytes);
          AXD_CU_CK(cudaMemcpyAsync(d_pf_cpu_pingpong[pp], h_pf_cpu_stage[pp], rt.pf_cpu_total_bytes,
                                    cudaMemcpyHostToDevice, dma_stream));
        }
        AXD_CU_CK(cudaEventRecord(ev_pf_cpu_ready[pp], dma_stream));
        pf_cpu_pp_in_use[pp] = true;
      };

      enqueue_dma_l(0);
      enqueue_dma_l(1);
      enqueue_pf_l(0);
      if (spec.n_layer > 1 && layers[1].h_pf_registered) enqueue_pf_l(1);
      (void)cudaStreamQuery(dma_stream);

      const float post_eps = spec.effective_post_rms_eps();

      // 2. Layer-First Loop: each layer streams offloaded FFN weights ONCE across all `n_tiles` micro-tiles!
      for (int l = 0; l < spec.n_layer; ++l) {
        const auto& ls = spec.layers[l];
        const auto& rt = layers[l];
        const int pp = l & 1;

        enqueue_dma_l(l + 1);
        enqueue_pf_l(l + 1);

        const bool attn_fq = is_trellis128_type(rt.attn_type);
        const bool attn_vtq = is_vtq_type(rt.attn_type);
        const bool ffn_fq = is_trellis128_type(rt.ffn_type);
        const bool ffn_vtq = is_vtq_type(rt.ffn_type);
        const bool has_offload_l = (rt.n_dma > 0) || (rt.n_cpu > 0);
        const bool fuse_wo_res = !ls.has_post_attn_norm;
        const int ring_or_cap = ls.is_sliding ? rt.swa_ring_cap : rt.kv_cap_tokens;

        // ---- Phase A: Attention + Static VRAM FFN across all `n_tiles` (hides 100% of Layer `l` PCIe DMA!) ----
        for (int t = 0; t < n_tiles; ++t) {
          const int t_off = t * micro_tile;
          const int m_t = std::min(micro_tile, S_len - t_off);
          const int tile_prefix = sc_base_pos + t_off;
          float* d_xt = sc.d_sc_x + static_cast<size_t>(t_off) * spec.n_embd;
          const int32_t* d_pos_t = sc.d_sc_pos + t_off;

          // A1. AttnNorm + Rot
          const bool is_rmsnorm = (spec.norm_kind == model::NormKind::RMSNorm);
          pt0();
          if (is_rmsnorm && rt.attn_homog && attn_fq && (spec.n_embd % 128 == 0)) {
            const bool need_xq = !skip_int8_xq_for_sp();
            kern::gpu::launch_rmsnorm_and_fitq_act(
                compute_stream, d_xt, spec.n_embd, rt.d_attn_norm, spec.n_embd, m_t,
                spec.rms_eps, spec.norm_add_unit_offset,
                nullptr, spec.n_embd, nullptr, 0,
                need_xq ? d_xq : nullptr,
                d_x_rot,
                d_x_sum,
                need_wmma_f16_rot(m_t) ? d_x_rot_f16 : nullptr,
                attn_vtq, nullptr, nullptr, nullptr, 0, allow_adapair_mode);
          } else {
            apply_norm_rows(d_xt, rt.d_attn_norm, rt.d_attn_norm_bias, m_t, d_x_norm);
            if (rt.attn_homog && attn_fq) quant_fitq_act(d_x_norm, spec.n_embd, m_t, spec.n_embd, false, attn_vtq);
          }
          pt1(1);

          // A2. QKV + Gate Linear
          pt0();
          if (!rt.attn_homog) {
            run_hetero_attn_qkvg(ls, rt, m_t);
          } else {
            kern::gpu::OutSeg4 qkvg_segs;
            int cur_end = 0;
            int si = 0;
            qkvg_segs.y[si] = d_q; qkvg_segs.scale[si] = rt.qkvg_scale2[si]; cur_end += ls.q_dim(); qkvg_segs.end_row[si] = cur_end; qkvg_segs.ldy[si] = ls.q_dim(); ++si;
            qkvg_segs.y[si] = d_k_raw; qkvg_segs.scale[si] = rt.qkvg_scale2[si]; cur_end += ls.kv_dim(); qkvg_segs.end_row[si] = cur_end; qkvg_segs.ldy[si] = ls.kv_dim(); ++si;
            if (!ls.k_eq_v) {
              qkvg_segs.y[si] = d_v_raw; qkvg_segs.scale[si] = rt.qkvg_scale2[si]; cur_end += ls.kv_dim(); qkvg_segs.end_row[si] = cur_end; qkvg_segs.ldy[si] = ls.kv_dim(); ++si;
            }
            if (ls.has_attn_gate) {
              qkvg_segs.y[si] = d_attn_gate; qkvg_segs.scale[si] = rt.qkvg_scale2[si]; cur_end += ls.q_dim(); qkvg_segs.end_row[si] = cur_end; qkvg_segs.ldy[si] = ls.q_dim(); ++si;
            }
            qkvg_segs.row_scales = rt.d_qkvg_row_scales;
            qkvg_segs.nseg = si;
            linear_gpu_segs(rt.attn_type, rt.d_qkvg, rt.rb_qkv_in, rt.qkvg_rows, spec.n_embd,
                            d_x_norm, spec.n_embd, m_t, qkvg_segs, false, false, rt.qkvg_is_sp);
          }
          pt1(2);

          // A3. QKVPrep + KVWrite & FlashAttention
          const bool use_long_rope = (rt.d_rope_inv_freq_long != nullptr) &&
                                     ((tile_prefix + m_t) > ls.rope_llama3_orig_ctx);
          const float* d_rope_tbl = use_long_rope ? rt.d_rope_inv_freq_long : rt.d_rope_inv_freq_short;
          const float rope_mscale = use_long_rope ? rt.rope_mscale_long : rt.rope_mscale_short;
          const int prep_items = m_t * (ls.n_head + ls.n_head_kv);
          const int prep_grid = std::min(1024, (prep_items + 7) / 8);
          void* sc_k_cache = rt.d_k_cache;
          void* sc_v_cache = rt.d_v_cache;
          __half* sc_k_scale = rt.d_k_scale;
          __half* sc_v_scale = rt.d_v_scale;
          if (active_prefill_slot > 0) {
            kv_layer_ptrs_for_slot(rt, ls, active_prefill_slot, sc_k_cache, sc_v_cache, sc_k_scale, sc_v_scale);
          }
          if (kv_int8) {
            pt0();
            kern::gpu::launch_qkv_prep_and_cache_write<true>(
                compute_stream, prep_grid, d_q, d_k_raw, ls.k_eq_v ? nullptr : d_v_raw,
                rt.d_bq, rt.d_bk, rt.d_bv, rt.d_q_norm, rt.d_k_norm,
                m_t, ls.n_head, ls.n_head_kv, ls.head_dim, ls.rope_dim,
                ls.rope_base, spec.rope_neox, ls.rope_proportional, spec.rms_eps, spec.norm_add_unit_offset,
                ls.k_eq_v, ls.has_v_norm, ls.is_sliding, ring_or_cap,
                d_pos_t, nullptr, sc_k_cache, sc_v_cache, sc_k_scale, sc_v_scale,
                nullptr, 0, 0,
                ls.rope_llama3_factor, ls.rope_llama3_low_freq, ls.rope_llama3_high_freq, ls.rope_llama3_orig_ctx,
                d_rope_tbl, rope_mscale);
            pt1(3);
            pt0();
            kern::gpu::launch_flash_attention<true>(
                compute_stream, d_q, sc_k_cache, sc_v_cache,
                m_t, tile_prefix, ls.n_head, ls.n_head_kv, ls.head_dim,
                ls.attn_scale, ls.attn_softcap, ls.is_sliding, ls.sliding_window, ring_or_cap,
                d_pos_t, nullptr, nullptr, d_attn_out, sc_k_scale, sc_v_scale, nullptr);
            pt1(ls.is_sliding ? 4 : 5);
          } else {
            pt0();
            kern::gpu::launch_qkv_prep_and_cache_write<false>(
                compute_stream, prep_grid, d_q, d_k_raw, ls.k_eq_v ? nullptr : d_v_raw,
                rt.d_bq, rt.d_bk, rt.d_bv, rt.d_q_norm, rt.d_k_norm,
                m_t, ls.n_head, ls.n_head_kv, ls.head_dim, ls.rope_dim,
                ls.rope_base, spec.rope_neox, ls.rope_proportional, spec.rms_eps, spec.norm_add_unit_offset,
                ls.k_eq_v, ls.has_v_norm, ls.is_sliding, ring_or_cap,
                d_pos_t, nullptr, sc_k_cache, sc_v_cache, nullptr, nullptr,
                nullptr, 0, 0,
                ls.rope_llama3_factor, ls.rope_llama3_low_freq, ls.rope_llama3_high_freq, ls.rope_llama3_orig_ctx,
                d_rope_tbl, rope_mscale);
            pt1(3);
            pt0();
            kern::gpu::launch_flash_attention<false>(
                compute_stream, d_q, sc_k_cache, sc_v_cache,
                m_t, tile_prefix, ls.n_head, ls.n_head_kv, ls.head_dim,
                ls.attn_scale, ls.attn_softcap, ls.is_sliding, ls.sliding_window, ring_or_cap,
                d_pos_t, nullptr, nullptr, d_attn_out, nullptr, nullptr, nullptr);
            pt1(ls.is_sliding ? 4 : 5);
          }

          // A4. AttnGate + Rot & Wo Linear
          const bool wo_fq = is_trellis128_type(rt.wo_type);
          const bool wo_vtq = is_vtq_type(rt.wo_type);
          pt0();
          if (ls.has_attn_gate) {
            if (wo_fq && (ls.q_dim() % 128 == 0)) {
              const bool need_xq = !skip_int8_xq_for_sp();
              kern::gpu::launch_sigmoid_gate_and_fitq_act(
                  compute_stream, d_attn_out, d_attn_gate, m_t, ls.q_dim(), /*write_attn_out=*/false,
                  need_xq ? d_xq : nullptr,
                  d_x_rot,
                  d_x_sum,
                  need_wmma_f16_rot(m_t) ? d_x_rot_f16 : nullptr,
                  wo_vtq, 0, allow_adapair_mode);
            } else {
              const int gtot = m_t * ls.q_dim();
              kern::gpu::launch_sigmoid_gate_mul_inplace(
                  compute_stream, d_attn_out, d_attn_gate, gtot);
              if (wo_fq) quant_fitq_act(d_attn_out, ls.q_dim(), m_t, ls.q_dim(), false, wo_vtq);
            }
          } else if (wo_fq) {
            quant_fitq_act(d_attn_out, ls.q_dim(), m_t, ls.q_dim(), false, wo_vtq);
          }
          pt1(6);

          pt0();
          linear_gpu(rt.wo_type, rt.d_wo, rt.rb_wo_in, spec.n_embd, ls.q_dim(),
                     d_attn_out, ls.q_dim(), m_t, fuse_wo_res ? d_xt : d_proj_tmp, spec.n_embd,
                     fuse_wo_res, false, rt.wo_is_sp, nullptr, rt.wo_scale2, nullptr, false, rt.d_wo_row_scales);
          if (rt.d_bo) {
            add_bias_rows(fuse_wo_res ? d_xt : d_proj_tmp, spec.n_embd, rt.d_bo, m_t, spec.n_embd);
          }
          pt1(7);

          // A5. PostAttnNorm+Res + FFNNorm+Rot + Static VRAM FFN
          if (direct_res_mode) {
            kern::gpu::FitqAct128* d_xqt = sc.d_sc_xq + static_cast<size_t>(t_off) * embd_nb128;
            pt0();
            if (!fuse_wo_res) {
              kern::gpu::launch_postnorm_res_and_fitq_act(
                  compute_stream, d_xt, spec.n_embd, d_proj_tmp, spec.n_embd,
                  rt.d_post_attn_norm, post_eps, nullptr,
                  rt.d_ffn_norm, spec.rms_eps, m_t, spec.n_embd, spec.norm_add_unit_offset,
                  nullptr, spec.n_embd, d_xqt, nullptr, nullptr, nullptr, false);
            } else {
              kern::gpu::launch_rmsnorm_and_fitq_act(
                  compute_stream, d_xt, spec.n_embd, rt.d_ffn_norm, spec.n_embd, m_t,
                  spec.rms_eps, spec.norm_add_unit_offset,
                  nullptr, spec.n_embd, nullptr, 0, d_xqt, nullptr, nullptr, nullptr, false);
            }
            pt1(9);

            if (rt.n_vram > 0) {
              if (prof_now) {
                pt0();
                kern::gpu::OutSeg4 gu_segs;
                gu_segs.y[0] = d_gate_buf; gu_segs.end_row[0] = rt.n_vram; gu_segs.ldy[0] = rt.n_vram; gu_segs.scale[0] = rt.gate_scale2;
                gu_segs.y[1] = d_up_buf; gu_segs.end_row[1] = 2 * rt.n_vram; gu_segs.ldy[1] = rt.n_vram; gu_segs.scale[1] = rt.up_scale2;
                gu_segs.row_scales = rt.d_gu_vram_row_scales;
                gu_segs.nseg = 2;
                linear_gpu_segs(rt.ffn_type, rt.d_gate_up_vram, rt.rb_gu, 2 * rt.n_vram, spec.n_embd,
                                d_x_norm, spec.n_embd, m_t, gu_segs, false, true, rt.gu_vram_is_sp, d_xqt);
                pt1(10);
                pt0();
                kern::gpu::launch_glu_and_fitq_act(
                    compute_stream, d_gate_buf, d_up_buf, m_t, rt.n_vram, spec.act == model::ActKind::GeGLU,
                    nullptr, d_xq, nullptr, nullptr, nullptr, false);
                pt1(11);
                pt0();
                linear_gpu(rt.ffn_down_type, rt.d_down_vram, rt.rb_down_vram, spec.n_embd, rt.n_vram,
                           d_h_buf, rt.n_vram, m_t, d_xt, spec.n_embd, /*accumulate=*/true, true, rt.down_vram_is_sp,
                           nullptr, rt.down_scale2, nullptr, false, rt.d_down_vram_row_scales);
                pt1(12);
              } else {
                run_gpu_ffn_vram_slice(ls, rt, m_t, /*pre_rotated=*/true, /*is_prefill_chunk=*/true,
                                       /*d_down_out_override=*/d_xt, /*down_accumulate=*/true, /*d_xq_in=*/d_xqt);
              }
            }
          } else {
            float* d_ft = sc.d_sc_ffn + static_cast<size_t>(t_off) * spec.n_embd;
            bool vram_pre_rot = false;
            if (is_rmsnorm && !fuse_wo_res && rt.n_vram > 0 && rt.ffn_homog_gated && ffn_fq && (spec.n_embd % 128 == 0)) {
              pt0();
              const bool need_xq = !skip_int8_xq_for_sp();
              kern::gpu::launch_postnorm_res_and_fitq_act(
                  compute_stream, d_xt, spec.n_embd, d_proj_tmp, spec.n_embd,
                  rt.d_post_attn_norm, post_eps, nullptr,
                  rt.d_ffn_norm, spec.rms_eps, m_t, spec.n_embd, spec.norm_add_unit_offset,
                  nullptr, spec.n_embd,
                  need_xq ? d_xq : nullptr,
                  d_x_rot,
                  d_x_sum,
                  need_wmma_f16_rot(m_t) ? d_x_rot_f16 : nullptr,
                  ffn_vtq, nullptr, 0, allow_adapair_mode);
              vram_pre_rot = true;
              pt1(9);
            } else {
              if (!fuse_wo_res) {
                pt0();
                kern::gpu::k_sublayer_postnorm_residual<<<m_t, 256, 0, compute_stream>>>(
                    d_xt, spec.n_embd, d_proj_tmp, spec.n_embd, nullptr, 0,
                    rt.d_post_attn_norm, nullptr, spec.n_embd, post_eps, spec.norm_add_unit_offset);
                pt1(8);
              }
              if (rt.n_vram > 0) {
                pt0();
                if (is_rmsnorm && rt.ffn_homog_gated && ffn_fq && (spec.n_embd % 128 == 0)) {
                  const bool need_xq = !skip_int8_xq_for_sp();
                  kern::gpu::launch_rmsnorm_and_fitq_act(
                      compute_stream, d_xt, spec.n_embd, rt.d_ffn_norm, spec.n_embd, m_t,
                      spec.rms_eps, spec.norm_add_unit_offset,
                      nullptr, spec.n_embd, nullptr, 0,
                      need_xq ? d_xq : nullptr,
                      d_x_rot,
                      d_x_sum,
                      need_wmma_f16_rot(m_t) ? d_x_rot_f16 : nullptr,
                      ffn_vtq, nullptr, nullptr, nullptr, 0, allow_adapair_mode);
                  vram_pre_rot = true;
                } else {
                  apply_norm_rows(d_xt, rt.d_ffn_norm, rt.d_ffn_norm_bias, m_t, d_x_norm);
                }
                pt1(9);
              }
            }
            const bool fuse_vram_only = (!has_offload_l) && (!ls.has_post_ffn_norm) && (rt.d_layer_scalar == nullptr);
            if (rt.n_vram > 0) {
              run_gpu_ffn_vram_slice(ls, rt, m_t, vram_pre_rot, /*is_prefill_chunk=*/true,
                                     fuse_vram_only ? d_xt : d_ft, /*down_accumulate=*/fuse_vram_only, d_xq);
              if (fuse_vram_only && rt.d_b_ffn_down) {
                add_bias_rows(d_xt, spec.n_embd, rt.d_b_ffn_down, m_t, spec.n_embd);
              }
            }
            if (!has_offload_l && !fuse_vram_only) {
              if (rt.n_vram == 0) {
                AXD_CU_CK(cudaMemsetAsync(d_ft, 0, static_cast<size_t>(m_t) * spec.n_embd * sizeof(float), compute_stream));
              }
              if (rt.d_b_ffn_down) add_bias_rows(d_ft, spec.n_embd, rt.d_b_ffn_down, m_t, spec.n_embd);
              pt0();
              kern::gpu::k_sublayer_postnorm_residual<<<m_t, 256, 0, compute_stream>>>(
                  d_xt, spec.n_embd, d_ft, spec.n_embd, nullptr, 0,
                  ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr,
                  rt.d_layer_scalar, spec.n_embd, post_eps, spec.norm_add_unit_offset);
              pt1(8);
            }
          }
        }

        // ---- Phase B: Offloaded DMA + PF-CPU FFN across ALL `n_tiles` (reuses Layer `l` DMA buffer `n_tiles`x!) ----
        if (has_offload_l) {
          if (rt.n_dma > 0) AXD_CU_CK(cudaStreamWaitEvent(compute_stream, ev_dma_ready[pp], 0));
          if (rt.n_cpu > 0) AXD_CU_CK(cudaStreamWaitEvent(compute_stream, ev_pf_cpu_ready[pp], 0));

          for (int t = 0; t < n_tiles; ++t) {
            const int t_off = t * micro_tile;
            const int m_t = std::min(micro_tile, S_len - t_off);
            float* d_xt = sc.d_sc_x + static_cast<size_t>(t_off) * spec.n_embd;

            if (direct_res_mode) {
              const kern::gpu::FitqAct128* d_xqt = sc.d_sc_xq + static_cast<size_t>(t_off) * embd_nb128;
              auto run_sp_prof = [&](const uint8_t* d_gu_sp, const uint8_t* d_dn_sp,
                                     size_t rb_gu, size_t rb_dn, int n_sl, const float* gu_rs) {
                if (prof_now) {
                  pt0();
                  kern::gpu::OutSeg4 gu_segs;
                  gu_segs.y[0] = d_gate_buf; gu_segs.end_row[0] = n_sl; gu_segs.ldy[0] = n_sl; gu_segs.scale[0] = rt.gate_scale2;
                  gu_segs.y[1] = d_up_buf; gu_segs.end_row[1] = 2 * n_sl; gu_segs.ldy[1] = n_sl; gu_segs.scale[1] = rt.up_scale2;
                  gu_segs.row_scales = gu_rs;
                  gu_segs.nseg = 2;
                  linear_gpu_segs(rt.ffn_type, d_gu_sp, rb_gu, 2 * n_sl, spec.n_embd,
                                  d_x_norm, spec.n_embd, m_t, gu_segs, false, true, true, d_xqt);
                  pt1(10);
                  pt0();
                  kern::gpu::launch_glu_and_fitq_act(
                      compute_stream, d_gate_buf, d_up_buf, m_t, n_sl, spec.act == model::ActKind::GeGLU,
                      nullptr, d_xq, nullptr, nullptr, nullptr, false);
                  pt1(11);
                  pt0();
                  linear_gpu(rt.ffn_type, d_dn_sp, rb_dn, spec.n_embd, n_sl,
                             d_h_buf, n_sl, m_t, d_xt, spec.n_embd, /*accumulate=*/true, true, true,
                             nullptr, rt.down_scale2, nullptr, false, rt.d_down_vram_row_scales);
                  pt1(12);
                } else {
                  run_gpu_ffn_sp_slice(rt.ffn_type, d_gu_sp, d_dn_sp, rb_gu, rb_dn, n_sl, m_t, d_xqt, true, d_xt,
                                       rt.gate_scale2, rt.up_scale2, rt.down_scale2, gu_rs, rt.d_down_vram_row_scales);
                }
              };
              if (rt.n_dma > 0) {
                uint8_t* base = d_dma_pingpong[pp];
                run_sp_prof(base + rt.dma_gate_off, base + rt.dma_down_off, rt.rb_gu, rt.rb_down_dma, rt.n_dma, rt.d_gu_dma_row_scales);
              }
              if (rt.n_cpu > 0) {
                uint8_t* base = d_pf_cpu_pingpong[pp];
                run_sp_prof(base + rt.pf_cpu_gate_off, base + rt.pf_cpu_down_off, rt.rb_gu, rt.rb_down_cpu, rt.n_cpu, rt.d_gu_cpu_row_scales);
              }
            } else {
              float* d_ft = sc.d_sc_ffn + static_cast<size_t>(t_off) * spec.n_embd;
              kern::gpu::FitqAct128* ffn_xq_dst = (d_xq_ffn_in != nullptr) ? d_xq_ffn_in : d_xq;
              const bool is_rmsnorm_b = (spec.norm_kind == model::NormKind::RMSNorm);
              bool ffn_sc_pre_rotated = false;
              pt0();
              if (is_rmsnorm_b && rt.ffn_homog_gated && ffn_fq && (spec.n_embd % 128 == 0)) {
                kern::gpu::launch_rmsnorm_and_fitq_act(
                    compute_stream, d_xt, spec.n_embd, rt.d_ffn_norm, spec.n_embd, m_t,
                    spec.rms_eps, spec.norm_add_unit_offset,
                    d_x_norm, spec.n_embd, nullptr, 0,
                    ffn_xq_dst,
                    d_x_rot,
                    d_x_sum,
                    need_wmma_f16_rot(m_t) ? d_x_rot_f16 : nullptr,
                    ffn_vtq, nullptr, nullptr, nullptr, 0, allow_adapair_mode);
                ffn_sc_pre_rotated = true;
              } else {
                apply_norm_rows(d_xt, rt.d_ffn_norm, rt.d_ffn_norm_bias, m_t, d_x_norm);
                if (rt.ffn_homog_gated && ffn_fq && (spec.n_embd % 128 == 0)) {
                  quant_fitq_act(d_x_norm, spec.n_embd, m_t, spec.n_embd,
                                 /*force_need_xq=*/true, ffn_vtq, ffn_xq_dst);
                  ffn_sc_pre_rotated = true;
                }
              }
              pt1(9);

              bool acc_init = (rt.n_vram > 0);
              if (rt.n_dma > 0) {
                uint8_t* base = d_dma_pingpong[pp];
                if (rt.dma_is_sp) {
                  run_gpu_ffn_sp_slice(rt.ffn_type, base + rt.dma_gate_off, base + rt.dma_down_off,
                                       rt.rb_gu, rt.rb_down_dma, rt.n_dma, m_t, ffn_sc_pre_rotated ? ffn_xq_dst : nullptr, acc_init, d_ft,
                                       rt.gate_scale2, rt.up_scale2, rt.down_scale2,
                                       rt.d_gu_dma_row_scales, rt.d_down_vram_row_scales);
                } else if (!rt.ffn_homog_gated) {
                  run_gpu_ffn_hetero_slice(ls, rt,
                                           ls.has_ffn_gate ? (base + rt.dma_gate_off) : nullptr,
                                           base + rt.dma_up_off, base + rt.dma_down_off,
                                           rt.rb_down_dma, rt.n_vram, rt.n_dma, m_t, acc_init, false, false, d_ft,
                                           rt.d_gate_dma_row_scales, rt.d_up_dma_row_scales, rt.d_down_vram_row_scales);
                } else {
                  run_gpu_ffn_slice(rt.ffn_type, base + rt.dma_gate_off, base + rt.dma_up_off, base + rt.dma_down_off,
                                    rt.rb_gu, rt.rb_down_dma, rt.n_dma, m_t, acc_init, false, d_ft,
                                    rt.gate_scale2, rt.up_scale2, rt.down_scale2,
                                    rt.d_gate_dma_row_scales, rt.d_up_dma_row_scales, rt.d_down_vram_row_scales);
                }
                acc_init = true;
              }
              if (rt.n_cpu > 0) {
                uint8_t* base = d_pf_cpu_pingpong[pp];
                if (rt.pf_cpu_is_sp) {
                  run_gpu_ffn_sp_slice(rt.ffn_type, base + rt.pf_cpu_gate_off, base + rt.pf_cpu_down_off,
                                       rt.rb_gu, rt.rb_down_cpu, rt.n_cpu, m_t, ffn_sc_pre_rotated ? ffn_xq_dst : nullptr, acc_init, d_ft,
                                       rt.gate_scale2, rt.up_scale2, rt.down_scale2,
                                       rt.d_gu_cpu_row_scales, rt.d_down_vram_row_scales);
                } else if (!rt.ffn_homog_gated) {
                  const uint8_t* pf_gate = ls.has_ffn_gate
                                               ? (rt.cpu_gate_in_vram ? rt.d_gate_cpu_router : (base + rt.pf_cpu_gate_off))
                                               : nullptr;
                  run_gpu_ffn_hetero_slice(ls, rt, pf_gate, base + rt.pf_cpu_up_off, base + rt.pf_cpu_down_off,
                                           rt.rb_down_cpu, rt.n_vram + rt.n_dma, rt.n_cpu, m_t, acc_init,
                                           rt.cpu_gate_in_vram ? rt.router_is_sp : false, false, d_ft,
                                           rt.d_gate_cpu_row_scales, rt.d_up_cpu_row_scales, rt.d_down_vram_row_scales);
                } else {
                  const uint8_t* pf_gate = rt.cpu_gate_in_vram ? rt.d_gate_cpu_router : (base + rt.pf_cpu_gate_off);
                  run_gpu_ffn_slice(rt.ffn_type, pf_gate, base + rt.pf_cpu_up_off, base + rt.pf_cpu_down_off,
                                    rt.rb_gu, rt.rb_down_cpu, rt.n_cpu, m_t, acc_init,
                                    rt.cpu_gate_in_vram ? rt.router_is_sp : false, d_ft,
                                    rt.gate_scale2, rt.up_scale2, rt.down_scale2,
                                    rt.d_gate_cpu_row_scales, rt.d_up_cpu_row_scales, rt.d_down_vram_row_scales);
                }
                acc_init = true;
              }
              if (rt.d_b_ffn_down) add_bias_rows(d_ft, spec.n_embd, rt.d_b_ffn_down, m_t, spec.n_embd);
              pt0();
              kern::gpu::k_sublayer_postnorm_residual<<<m_t, 256, 0, compute_stream>>>(
                  d_xt, spec.n_embd, d_ft, spec.n_embd, nullptr, 0,
                  ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr,
                  rt.d_layer_scalar, spec.n_embd, post_eps, spec.norm_add_unit_offset);
              pt1(8);
            }
          }

          if (rt.n_dma > 0) {
            AXD_CU_CK(cudaEventRecord(ev_dma_consumed[pp], compute_stream));
            enqueue_dma_l(l + 2);
          }
          if (rt.n_cpu > 0) {
            AXD_CU_CK(cudaEventRecord(ev_pf_cpu_consumed[pp], compute_stream));
            if (l + 2 < spec.n_layer && layers[l + 2].h_pf_registered) enqueue_pf_l(l + 2);
          }
          if (plan.hw.is_wddm) {
            (void)cudaStreamQuery(dma_stream);
            (void)cudaStreamQuery(compute_stream);
          }
        }

        // Capture DFlash target taps if this layer is a tap layer!
        if (want_taps) {
          for (int ts = 0; ts < num_taps; ++ts) {
            if (tap_layer_ids[static_cast<size_t>(ts)] == l) {
              for (int t = 0; t < n_tiles; ++t) {
                const int t_off = t * micro_tile;
                const int m_t = std::min(micro_tile, S_len - t_off);
                const int n_el = m_t * spec.n_embd;
                k_pack_single_tap_bf16<<<(n_el + 255) / 256, 256, 0, compute_stream>>>(
                    sc.d_sc_x + static_cast<size_t>(t_off) * spec.n_embd, n_el, d_tap_bf16);
                AXD_CU_CK(cudaMemcpyAsync(
                    h_sc_taps_slot[static_cast<size_t>(ts)].data() + static_cast<size_t>(t_off) * spec.n_embd,
                    d_tap_bf16, static_cast<size_t>(n_el) * sizeof(uint16_t),
                    cudaMemcpyDeviceToHost, compute_stream));
              }
            }
          }
        }
      }

      slot_seq_len[static_cast<size_t>(active_prefill_slot)] += S_len;
      slot_max_seq[static_cast<size_t>(active_prefill_slot)] =
          std::max(slot_max_seq[static_cast<size_t>(active_prefill_slot)],
                   slot_seq_len[static_cast<size_t>(active_prefill_slot)]);
      if (active_prefill_slot == 0) {
        seq_len = slot_seq_len[0];
        max_seq_since_reset = slot_max_seq[0];
      }

      // Flush DFlash target taps bounded by `min(max_batch, kPrefillChunkSize)` (matching `d_tap_bf16` capacity).
      if (want_taps) {
        AXD_CU_CK(cudaStreamSynchronize(compute_stream));
        const size_t H = static_cast<size_t>(spec.n_embd);
        const size_t tap_row_elems = static_cast<size_t>(num_taps) * H;
        for (int sub = 0; sub < S_len; sub += tap_chunk_cap) {
          const int n_sub = std::min(tap_chunk_cap, S_len - sub);
          for (int m = 0; m < n_sub; ++m) {
            for (int ts = 0; ts < num_taps; ++ts) {
              std::memcpy(h_tap_interleave.data() + (static_cast<size_t>(m) * num_taps + ts) * H,
                          h_sc_taps_slot[static_cast<size_t>(ts)].data() + static_cast<size_t>(sub + m) * H,
                          H * sizeof(uint16_t));
            }
          }
          AXD_CU_CK(cudaMemcpy(d_tap_bf16, h_tap_interleave.data(),
                               static_cast<size_t>(n_sub) * tap_row_elems * sizeof(uint16_t),
                               cudaMemcpyHostToDevice));
          if (on_slot_prefill_tap_chunk) {
            on_slot_prefill_tap_chunk(active_prefill_slot, d_tap_bf16, sc_base_pos + sub, n_sub);
          } else if (on_prefill_tap_chunk) {
            on_prefill_tap_chunk(d_tap_bf16, sc_base_pos + sub, n_sub);
          }
        }
      }

      if (is_last_sc) {
        last_logits_scaled = (last_logits_out != nullptr);
        pt0();
        const float* d_final_in = sc.d_sc_x + static_cast<size_t>(S_len - 1) * spec.n_embd;
        run_lm_head_rows(d_final_in, 1, /*final_pre_rotated=*/false,
                         last_logits_out != nullptr, /*want_top20=*/false, keep_device_logits, pt0, pt1);
        AXD_CU_CK(cudaMemcpyAsync(&out_next_tok, d_argmax, sizeof(int32_t),
                                  cudaMemcpyDeviceToHost, compute_stream));
        if (last_logits_out) {
          AXD_CU_CK(cudaMemcpyAsync(last_logits_out, d_logits,
                                    static_cast<size_t>(spec.n_vocab) * sizeof(float),
                                    cudaMemcpyDeviceToHost, compute_stream));
        }
      }
      if (prof_now) {
        pf_prof_chunks += 1;
        pf_prof_tokens += S_len;
      }
    }

    AXD_CU_CK(cudaStreamSynchronize(compute_stream));
    return true;
  }
};

class GgufEngineBackend final : public EngineBackend {
 public:
  GgufEngineBackend(const ref::RawDenseWeights& weights,
                    const plan::SplitPlan& split_plan,
                    const EngineConfig& cfg,
                    StageSlice stage = {})
      : impl_(std::make_unique<GgufEngineImpl>(weights, split_plan, cfg, stage)) {}

  void validate_slot(int slot_id) const {
    if (slot_id < 0 || slot_id >= impl_->max_slots) {
      vx::fail("GgufEngineBackend: slot_id {} out of [0, {})", slot_id, impl_->max_slots);
    }
  }

  void reset_kv() override { reset_slot_kv(0); }

  void truncate_kv(int new_seq_len) override { truncate_slot_kv(0, new_seq_len); }

  bool can_reuse_kv_prefix(int prefix_len) const override {
    return can_reuse_slot_kv_prefix(0, prefix_len);
  }

  int seq_len() const override { return impl_->slot_seq_len[0]; }
  int max_slots() const override { return impl_->max_slots; }
  int max_logit_rows() const override { return impl_->logit_row_cap; }
  int max_eval_batch_tokens() const override { return impl_->max_decode_m; }
  int max_batch_tokens() const override { return impl_->max_batch; }
  bool supports_batched_prefill() const override {
    return impl_->max_slots > 1 && impl_->stage.is_first && impl_->stage.is_last &&
           !impl_->kv_fp4 && !impl_->has_long_rope;
  }

  void reset_slot_mu(int slot_id) {
    if (impl_->kv_xq_bits <= 0) return;
    impl_->slot_mu_frozen[static_cast<size_t>(slot_id)] = 0u;
    AXD_CU_CK(cudaSetDevice(impl_->cfg.device));
    for (int l = impl_->stage.l_begin; l < impl_->stage.l_end; ++l) {
      const size_t kv_d = static_cast<size_t>(impl_->spec.layers[static_cast<size_t>(l)].kv_dim());
      const size_t off = static_cast<size_t>(slot_id) * kv_d;
      const size_t nb = kv_d * sizeof(float);
      if (impl_->layers[static_cast<size_t>(l)].d_xq_kv_mu_k) {
        AXD_CU_CK(cudaMemsetAsync(impl_->layers[static_cast<size_t>(l)].d_xq_kv_mu_k + off, 0, nb, impl_->compute_stream));
      }
      if (impl_->layers[static_cast<size_t>(l)].d_xq_kv_mu_v) {
        AXD_CU_CK(cudaMemsetAsync(impl_->layers[static_cast<size_t>(l)].d_xq_kv_mu_v + off, 0, nb, impl_->compute_stream));
      }
    }
  }

  void reset_slot_kv(int slot_id) override {
    validate_slot(slot_id);
    if (impl_->use_paged_kv) {
      impl_->paged_glob.release_slot(slot_id);
      if (impl_->has_swa_layers) impl_->paged_swa.release_slot(slot_id);
    }
    impl_->slot_seq_len[static_cast<size_t>(slot_id)] = 0;
    impl_->slot_max_seq[static_cast<size_t>(slot_id)] = 0;
    if (static_cast<size_t>(slot_id) < impl_->prefill_tap_min_pos_per_slot.size()) {
      impl_->prefill_tap_min_pos_per_slot[static_cast<size_t>(slot_id)] = impl_->prefill_tap_min_pos;
    }
    reset_slot_mu(slot_id);
    if (impl_->has_engram_adapter) {
      impl_->slot_tok_history[static_cast<size_t>(slot_id)].clear();
    }
    if (slot_id == 0) {
      impl_->seq_len = 0;
      impl_->max_seq_since_reset = 0;
      impl_->last_tree_m = 0;
    }
  }

  void truncate_slot_kv(int slot_id, int new_seq_len) override {
    validate_slot(slot_id);
    int& sl = impl_->slot_seq_len[static_cast<size_t>(slot_id)];
    sl = std::clamp(new_seq_len, 0, sl);
    if (sl == 0) reset_slot_mu(slot_id);
    if (impl_->has_engram_adapter) {
      auto& hist = impl_->slot_tok_history[static_cast<size_t>(slot_id)];
      if (hist.size() > static_cast<size_t>(sl)) hist.resize(static_cast<size_t>(sl));
    }
    if (impl_->use_paged_kv) {
      impl_->paged_glob.truncate_slot(slot_id, sl);
      if (impl_->has_swa_layers) impl_->paged_swa.truncate_slot(slot_id, sl);
      impl_->upload_slot_block_table(slot_id);
    }
    if (slot_id == 0) {
      impl_->seq_len = sl;
      impl_->last_tree_m = 0;
    }
  }

  bool can_reuse_slot_kv_prefix(int slot_id, int prefix_len) const override {
    validate_slot(slot_id);
    if (impl_->kv_xq_bits > 0) return false;
    const int sl = impl_->slot_seq_len[static_cast<size_t>(slot_id)];
    const int msl = impl_->slot_max_seq[static_cast<size_t>(slot_id)];
    if (prefix_len <= 0 || prefix_len > sl || prefix_len >= impl_->cfg.max_context) {
      return false;
    }
    for (int l = 0; l < impl_->spec.n_layer; ++l) {
      const auto& ls = impl_->spec.layers[l];
      if (!ls.is_sliding) continue;
      const auto& rt = impl_->layers[l];
      const int overwritten_end = impl_->use_paged_kv
                                      ? impl_->paged_swa.swa_active_start_pos(slot_id)
                                      : std::max(0, msl - rt.swa_ring_cap);
      const int oldest_needed = std::max(0, prefix_len - ls.sliding_window + 1);
      if (overwritten_end > oldest_needed) return false;
    }
    return true;
  }

  int slot_seq_len(int slot_id) const override {
    validate_slot(slot_id);
    return impl_->slot_seq_len[static_cast<size_t>(slot_id)];
  }

  int device() const override { return impl_->cfg.device; }
  bool uses_int8_kv() const override { return impl_->kv_int8; }
  bool uses_fp4_kv() const override { return impl_->kv_fp4; }
  int kv_xq_bits() const override { return impl_->kv_xq_bits; }
  bool uses_paged_kv() const override { return impl_->use_paged_kv; }
  PagedKvStats paged_kv_stats() const override {
    if (!impl_->use_paged_kv) return PagedKvStats{};
    const PagedKvStats g = impl_->paged_glob.stats();
    return impl_->has_swa_layers
               ? combine_conservative_paged_kv_stats(g, impl_->paged_swa.stats())
               : g;
  }
  int slot_allocated_kv_blocks(int slot_id) const override {
    validate_slot(slot_id);
    return impl_->use_paged_kv ? static_cast<int>(impl_->paged_glob.slot_block_table(slot_id).size()) : 0;
  }

  int prepare_slot_prefix(int slot_id, std::span<const int32_t> prompt_tokens, bool allow_prefix_share) override {
    validate_slot(slot_id);
    if (impl_->kv_xq_bits > 0) allow_prefix_share = false;
    if (!impl_->use_paged_kv) {
      reset_slot_kv(slot_id);
      return 0;
    }
    if (impl_->kv_xq_bits > 0) {
      reset_slot_kv(slot_id);
    }
    int shared_g = 0;
    if (!impl_->paged_glob.prepare_slot_for_prompt(slot_id, prompt_tokens, shared_g, allow_prefix_share)) {
      vx::fail("GgufEngineBackend::prepare_slot_prefix: paged global KV pool exhausted for slot {}", slot_id);
    }
    int shared = shared_g;
    if (impl_->has_swa_layers) {
      int shared_s = 0;
      if (!impl_->paged_swa.prepare_slot_for_prompt(
              slot_id, prompt_tokens, shared_s, allow_prefix_share && (shared_g > 0),
              shared_g, impl_->uniform_swa_win)) {
        impl_->paged_glob.release_slot(slot_id);
        vx::fail("GgufEngineBackend::prepare_slot_prefix: paged SWA KV pool exhausted for slot {}", slot_id);
      }
      if (shared_s < shared_g) {
        if (!impl_->paged_glob.prepare_slot_for_prompt(
                slot_id, prompt_tokens, shared_g, shared_s > 0, shared_s)) {
          impl_->paged_swa.release_slot(slot_id);
          vx::fail("GgufEngineBackend::prepare_slot_prefix: paged global KV pool exhausted for slot {}", slot_id);
        }
        if (shared_g != shared_s) {
          if (!impl_->paged_glob.prepare_slot_for_prompt(slot_id, prompt_tokens, shared_g, false) ||
              !impl_->paged_swa.prepare_slot_for_prompt(slot_id, prompt_tokens, shared_s, false)) {
            impl_->paged_glob.release_slot(slot_id);
            impl_->paged_swa.release_slot(slot_id);
            vx::fail("GgufEngineBackend::prepare_slot_prefix: paged KV pool exhausted on fallback for slot {}", slot_id);
          }
          shared = 0;
        } else {
          shared = shared_s;
        }
      } else {
        shared = shared_g;
      }
    }
    impl_->slot_seq_len[static_cast<size_t>(slot_id)] = shared;
    impl_->slot_max_seq[static_cast<size_t>(slot_id)] = shared;
    if (impl_->has_engram_adapter) {
      auto& hist = impl_->slot_tok_history[static_cast<size_t>(slot_id)];
      const size_t keep = std::min<size_t>(static_cast<size_t>(shared), prompt_tokens.size());
      hist.assign(prompt_tokens.begin(), prompt_tokens.begin() + static_cast<std::ptrdiff_t>(keep));
    }
    if (slot_id == 0) {
      impl_->seq_len = shared;
      impl_->max_seq_since_reset = shared;
    }
    impl_->upload_slot_block_table(slot_id);
    return shared;
  }

  void commit_slot_prefix_tokens(int slot_id, std::span<const int32_t> tokens, bool cacheable) override {
    validate_slot(slot_id);
    if (!impl_->use_paged_kv) return;
    if (impl_->kv_xq_bits > 0) cacheable = false;
    impl_->paged_glob.commit_tokens(slot_id, tokens, cacheable);
    if (impl_->has_swa_layers) {
      impl_->paged_swa.commit_tokens(slot_id, tokens, cacheable);
    }
  }

  void release_slot_kv(int slot_id) override { reset_slot_kv(slot_id); }

  void extract_embedding(std::span<const int32_t> tokens,
                         float* out_embd,
                         bool mean_pool,
                         bool l2_normalize) override {
    AXD_CU_CK(cudaSetDevice(impl_->cfg.device));
    if (tokens.empty() || !out_embd) vx::fail("GgufEngineBackend::extract_embedding: empty tokens or null out");
    if (static_cast<int>(tokens.size()) > impl_->cfg.max_context) {
      vx::fail("GgufEngineBackend::extract_embedding: tokens {} > max_context {}", tokens.size(), impl_->cfg.max_context);
    }
    reset_slot_kv(0);
    if (impl_->use_paged_kv) (void)prepare_slot_prefix(0, tokens, false);
    AXD_CU_CK(cudaMemsetAsync(impl_->d_embd_pool, 0, static_cast<size_t>(impl_->spec.n_embd) * sizeof(float), impl_->compute_stream));
    const size_t total = tokens.size();
    const size_t pf_cap = static_cast<size_t>(impl_->max_batch);
    int cur_seq = 0;
    for (size_t off = 0; off < total; off += pf_cap) {
      const int chunk = static_cast<int>(std::min<size_t>(pf_cap, total - off));
      const bool is_last = (off + chunk == total);
      std::vector<int32_t> pos(static_cast<size_t>(chunk));
      std::vector<int32_t> sl_swa, sl_glob;
      if (impl_->use_paged_kv) {
        if (!impl_->paged_glob.ensure_capacity(0, cur_seq + chunk)) vx::fail("extract_embedding: paged pool exhausted");
        if (impl_->has_swa_layers && !impl_->paged_swa.ensure_capacity(0, cur_seq + chunk)) vx::fail("extract_embedding: paged SWA exhausted");
        impl_->upload_slot_block_table(0);
        sl_glob.resize(static_cast<size_t>(chunk));
        if (impl_->has_swa_layers) sl_swa.resize(static_cast<size_t>(chunk));
      }
      for (int i = 0; i < chunk; ++i) {
        pos[static_cast<size_t>(i)] = cur_seq + i;
        if (impl_->use_paged_kv) {
          sl_glob[static_cast<size_t>(i)] = impl_->paged_glob.physical_row(0, cur_seq + i);
          if (impl_->has_swa_layers) sl_swa[static_cast<size_t>(i)] = impl_->paged_swa.physical_row(0, cur_seq + i);
        }
      }
      impl_->stage_engram_linear(0, tokens.data() + off, chunk);
      impl_->forward_body(tokens.data() + off, chunk, cur_seq, pos.data(),
                          sl_swa.empty() ? nullptr : sl_swa.data(),
                          sl_glob.empty() ? nullptr : sl_glob.data(),
                          nullptr, (chunk > 16), true, false, false, /*skip_lm_head=*/true, {}, nullptr,
                          impl_->use_paged_kv ? impl_->d_block_tables_swa : nullptr,
                          impl_->use_paged_kv ? impl_->d_block_tables_glob : nullptr);
      if (impl_->has_engram_adapter) {
        auto& hist = impl_->slot_tok_history[0];
        hist.insert(hist.end(), tokens.data() + off, tokens.data() + off + chunk);
      }
      if (mean_pool || is_last) {
        impl_->apply_norm_rows(impl_->d_x, impl_->d_output_norm, impl_->d_output_norm_bias, chunk, impl_->d_x_norm);
        kern::gpu::k_pool_embedding_rows<<<(impl_->spec.n_embd + 255) / 256, 256, 0, impl_->compute_stream>>>(
            impl_->d_x_norm, chunk, impl_->spec.n_embd, mean_pool, impl_->d_embd_pool);
      }
      cur_seq += chunk;
    }
    AXD_CU_CK(cudaMemcpyAsync(out_embd, impl_->d_embd_pool, static_cast<size_t>(impl_->spec.n_embd) * sizeof(float),
                              cudaMemcpyDeviceToHost, impl_->compute_stream));
    AXD_CU_CK(cudaStreamSynchronize(impl_->compute_stream));
    reset_slot_kv(0);
    if (mean_pool) {
      const float inv = 1.0f / static_cast<float>(total);
      for (int i = 0; i < impl_->spec.n_embd; ++i) out_embd[i] *= inv;
    }
    if (l2_normalize) {
      double sq = 0.0;
      for (int i = 0; i < impl_->spec.n_embd; ++i) sq += static_cast<double>(out_embd[i]) * out_embd[i];
      if (sq > 1e-24) {
        const float inv_n = static_cast<float>(1.0 / std::sqrt(sq));
        for (int i = 0; i < impl_->spec.n_embd; ++i) out_embd[i] *= inv_n;
      }
    }
  }

  const model::DenseModelSpec& spec() const override { return impl_->spec; }
  const plan::SplitPlan& split_plan() const override { return impl_->plan; }
  const EngineStats& stats() const override { return impl_->stats; }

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
    AXD_CU_CK(cudaSetDevice(impl_->cfg.device));
    int& sl = impl_->slot_seq_len[static_cast<size_t>(slot_id)];
    if (prompt_tokens.empty()) vx::fail("HybridDenseEngine::prefill: empty prompt");
    if (static_cast<int64_t>(sl) + static_cast<int64_t>(prompt_tokens.size()) >
        static_cast<int64_t>(impl_->cfg.max_context)) {
      vx::fail("HybridDenseEngine::prefill: prompt length {} + seq_len {} exceeds max_context {}",
               prompt_tokens.size(), sl, impl_->cfg.max_context);
    }
    struct ActiveSlotReset {
      int& ref;
      ~ActiveSlotReset() { ref = 0; }
    } slot_guard{impl_->active_prefill_slot};
    impl_->active_prefill_slot = slot_id;
    const size_t pf_chunk_cap = static_cast<size_t>(impl_->max_batch);
    validate_prefill_mm_spans(impl_->spec.family, impl_->spec.n_embd, prompt_tokens.size(), pf_chunk_cap, mm_spans);
    const auto t0 = std::chrono::steady_clock::now();
    if (impl_->pf_prof_enabled) {
      for (int i = 0; i < 15; ++i) impl_->pf_prof_ms[i] = 0.0;
      impl_->pf_prof_chunks = 0;
      impl_->pf_prof_tokens = 0;
    }

    int32_t next_tok = 0;
    const size_t total = prompt_tokens.size();
    const int micro_tile = (impl_->cfg.prefill_superchunk_micro > 0)
                               ? std::min(impl_->max_batch, impl_->cfg.prefill_superchunk_micro)
                               : impl_->max_batch;
    const bool sc_disabled = []() {
      const char* e = std::getenv("AXD_DISABLE_SUPERCHUNK");
      return e && e[0] == '1';
    }();
    const bool gemma4_mm = (impl_->spec.family == model::Family::Gemma4 && !mm_spans.empty());
    bool used_superchunk = false;
    if (!sc_disabled && !gemma4_mm && !impl_->use_paged_kv && !impl_->kv_fp4 && (impl_->kv_xq_bits == 0) && !impl_->has_ple &&
        impl_->max_lora_rank == 0 && !impl_->has_engram_adapter && slot_id == 0 &&
        impl_->stage.l_begin == 0 && impl_->stage.l_end == impl_->spec.n_layer &&
        impl_->any_offload_slice && total > static_cast<size_t>(micro_tile)) {
      used_superchunk = impl_->try_prefill_layer_first_superchunk(
          prompt_tokens, last_logits_out, mm_spans, micro_tile, next_tok, keep_device_logits);
    }
    std::vector<MultimodalEmbedSpan> chunk_spans;
    for (size_t off = 0; !used_superchunk && off < total; ) {
      const size_t chunk_sz = plan_prefill_chunk_size(
          impl_->spec.family, off, total, sl, pf_chunk_cap, /*l2_adaptive_pf_chunk=*/false, mm_spans);
      const int chunk = static_cast<int>(chunk_sz);
      const bool is_last = (off + chunk_sz == total);
      std::vector<int32_t> pos(static_cast<size_t>(chunk));
      std::vector<int32_t> sl_swa, sl_glob;
      if (impl_->use_paged_kv) {
        std::vector<std::pair<int32_t, int32_t>> cow_glob, cow_swa;
        if (!impl_->paged_glob.prepare_write_range(slot_id, sl, chunk, cow_glob)) {
          vx::fail("GgufEngineBackend::prefill_slot: paged global KV pool exhausted");
        }
        if (impl_->has_swa_layers && !impl_->paged_swa.prepare_write_range(slot_id, sl, chunk, cow_swa)) {
          vx::fail("GgufEngineBackend::prefill_slot: paged SWA KV pool exhausted");
        }
        impl_->exec_paged_cow_copies(cow_swa, cow_glob);
        impl_->upload_slot_block_table(slot_id);
        sl_glob.resize(static_cast<size_t>(chunk));
        if (impl_->has_swa_layers) sl_swa.resize(static_cast<size_t>(chunk));
      }
      for (int i = 0; i < chunk; ++i) {
        pos[static_cast<size_t>(i)] = sl + i;
        if (impl_->use_paged_kv) {
          sl_glob[static_cast<size_t>(i)] = impl_->paged_glob.physical_row(slot_id, sl + i);
          if (impl_->has_swa_layers) sl_swa[static_cast<size_t>(i)] = impl_->paged_swa.physical_row(slot_id, sl + i);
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
          const size_t row_skip = static_cast<size_t>(s_lo - sp.token_offset);
          chunk_spans.push_back(MultimodalEmbedSpan{
              s_lo - c_lo,
              s_hi - s_lo,
              sp.embeds_f32 + row_skip * static_cast<size_t>(impl_->spec.n_embd),
              impl_->spec.n_embd,
              static_cast<size_t>(s_hi - s_lo) * static_cast<size_t>(impl_->spec.n_embd),
          });
        }
      }

      const int chunk_start_pos = sl;
      const int32_t* d_bt_swa = (impl_->use_paged_kv && impl_->has_swa_layers)
                                    ? (impl_->d_block_tables_swa + static_cast<size_t>(slot_id) * impl_->bt_stride)
                                    : nullptr;
      const int32_t* d_bt_glob = impl_->use_paged_kv
                                     ? (impl_->d_block_tables_glob + static_cast<size_t>(slot_id) * impl_->bt_stride)
                                     : nullptr;
      impl_->stage_engram_linear(slot_id, prompt_tokens.data() + off, chunk);
      impl_->forward_body(prompt_tokens.data() + off, chunk, sl,
                          pos.data(),
                          sl_swa.empty() ? nullptr : sl_swa.data(),
                          sl_glob.empty() ? nullptr : sl_glob.data(),
                          nullptr,
                          /*is_prefill_chunk=*/(chunk > 16),
                          /*last_token_logits_only=*/true,
                          /*need_host_logits=*/(is_last && last_logits_out != nullptr),
                          /*want_top20=*/false,
                          /*skip_lm_head=*/(!is_last || !impl_->stage.is_last),
                          chunk_spans, nullptr, d_bt_swa, d_bt_glob,
                          nullptr, nullptr, /*keep_device_logits=*/(is_last && keep_device_logits));
      sl += chunk;
      impl_->slot_max_seq[static_cast<size_t>(slot_id)] =
          std::max(impl_->slot_max_seq[static_cast<size_t>(slot_id)], sl);
      if (impl_->has_engram_adapter) {
        auto& hist = impl_->slot_tok_history[static_cast<size_t>(slot_id)];
        hist.insert(hist.end(), prompt_tokens.data() + off, prompt_tokens.data() + off + chunk);
      }
      if (impl_->use_paged_kv && impl_->has_swa_layers && sl > impl_->uniform_swa_win + impl_->max_batch) {
        impl_->paged_swa.trim_swa_prefix(slot_id, sl - impl_->uniform_swa_win);
      }
      if (slot_id == 0) {
        impl_->seq_len = sl;
        impl_->max_seq_since_reset = impl_->slot_max_seq[0];
      }
      const int min_tap_pos = impl_->slot_prefill_tap_min_pos(slot_id);
      if ((impl_->on_slot_prefill_tap_chunk || impl_->on_prefill_tap_chunk) && impl_->d_tap_bf16 != nullptr &&
          (min_tap_pos <= 0 || (chunk_start_pos + chunk > min_tap_pos))) {
        AXD_CU_CK(cudaStreamSynchronize(impl_->compute_stream));
        const size_t tap_row_elems = impl_->tap_layer_ids.size() * static_cast<size_t>(impl_->spec.n_embd);
        const int start_sub = (min_tap_pos > chunk_start_pos) ? (min_tap_pos - chunk_start_pos) : 0;
        const int tap_chunk_cap = std::max(1, std::min(impl_->max_batch, kPrefillChunkSize));
        for (int sub = start_sub; sub < chunk; sub += tap_chunk_cap) {
          const int n_sub = std::min(tap_chunk_cap, chunk - sub);
          const uint16_t* tap_ptr = impl_->d_tap_bf16 + static_cast<size_t>(sub) * tap_row_elems;
          if (impl_->on_slot_prefill_tap_chunk) {
            impl_->on_slot_prefill_tap_chunk(slot_id, tap_ptr, chunk_start_pos + sub, n_sub);
          } else {
            impl_->on_prefill_tap_chunk(tap_ptr, chunk_start_pos + sub, n_sub);
          }
        }
      }
      if (is_last && impl_->stage.is_last) {
        AXD_CU_CK(cudaMemcpyAsync(&next_tok, impl_->d_argmax, sizeof(int32_t),
                                  cudaMemcpyDeviceToHost, impl_->compute_stream));
        if (last_logits_out) {
          AXD_CU_CK(cudaMemcpyAsync(last_logits_out, impl_->d_logits,
                                    static_cast<size_t>(impl_->spec.n_vocab) * sizeof(float),
                                    cudaMemcpyDeviceToHost, impl_->compute_stream));
        }
      }
      off += chunk_sz;
    }
    AXD_CU_CK(cudaStreamSynchronize(impl_->compute_stream));
    impl_->embd_raw_pending = false;

    const auto t1 = std::chrono::steady_clock::now();
    const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    impl_->stats.prefill_tokens += total;
    impl_->stats.prefill_ms += wall_ms;
    if (impl_->pf_prof_enabled && impl_->pf_prof_chunks > 0) {
      const char* names[15] = {
          "Embed", "AttnNorm+Rot", "QKV+Gate_Lin", "QKVPrep+KVWr",
          "FlashAttn_SWA", "FlashAttn_Glob", "AttnGate+Rot", "Wo_Lin",
          "PostNorm+Res", "FFNNorm+Rot", "GateUp_Lin", "SwiGLU+Rot",
          "Down_Lin", "LMHead_Lin", "Argmax/Top20"};
      double sum_ms = 0.0;
      for (int i = 0; i < 15; ++i) sum_ms += impl_->pf_prof_ms[i];
      std::printf("[PF-PROF] total=%zu tok (%d chunks, max_batch=%d, scratch=%.1f MiB) wall=%.1f ms (%.1f tok/s) sum=%.1f ms:\n",
                  total, impl_->pf_prof_chunks, impl_->max_batch, impl_->w_full_f16_bytes / 1048576.0,
                  wall_ms, total * 1000.0 / wall_ms, sum_ms);
      for (int i = 0; i < 15; ++i) {
        std::printf("  %-15s %8.2f ms (%5.1f%%)\n", names[i], impl_->pf_prof_ms[i],
                    sum_ms > 0.0 ? (100.0 * impl_->pf_prof_ms[i] / sum_ms) : 0.0);
      }
    }
    return next_tok;
  }

  int prefill_batch(std::span<const BatchPrefillSlice> slices,
                    int32_t* argmax_out,
                    bool keep_device_logits) override {
    if (slices.empty()) return 0;

    AXD_CU_CK(cudaSetDevice(impl_->cfg.device));
    const int n_seqs = static_cast<int>(slices.size());
    if (n_seqs > impl_->max_slots) {
      vx::fail("GgufEngineBackend::prefill_batch: n_seqs={} > max_slots={}", n_seqs, impl_->max_slots);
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
        vx::fail("GgufEngineBackend::prefill_batch: duplicate slot_id {}", sl.slot_id);
      }
      used_slots[static_cast<size_t>(sl.slot_id)] = 1u;
      const int mc = static_cast<int>(sl.tokens.size());
      if (mc <= 0) vx::fail("GgufEngineBackend::prefill_batch: empty slice for slot {}", sl.slot_id);
      const int cur_seq = impl_->slot_seq_len[static_cast<size_t>(sl.slot_id)];
      if (static_cast<int64_t>(cur_seq) + mc > static_cast<int64_t>(impl_->cfg.max_context)) {
        vx::fail("GgufEngineBackend::prefill_batch: slot {} seq_len {} + chunk {} > max_context {}",
                 sl.slot_id, cur_seq, mc, impl_->cfg.max_context);
      }
      total_m += mc;
      max_seq_toks = std::max(max_seq_toks, mc);
      max_prefix_len = std::max(max_prefix_len, cur_seq);
      if (sl.compute_logits) ++n_finished;
    }
    if (impl_->stage.is_last && keep_device_logits && n_finished > impl_->logit_row_cap) {
      vx::fail("GgufEngineBackend::prefill_batch: n_finished {} > logit_row_cap {}", n_finished, impl_->logit_row_cap);
    }

    if (slices.size() == 1 || !supports_batched_prefill()) {
      if (argmax_out) {
        for (int s = 0; s < n_seqs; ++s) argmax_out[s] = 0;
      }
      if (!keep_device_logits || n_finished == 0 || !impl_->stage.is_last) {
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
      const size_t row_bytes = static_cast<size_t>(impl_->spec.n_vocab) * sizeof(float);
      for (int k = n_finished - 1; k >= 0; --k) {
        const int s = fin_indices[static_cast<size_t>(k)];
        const auto& sl = slices[static_cast<size_t>(s)];
        const int32_t tok = prefill_slot(sl.slot_id, sl.tokens, nullptr, {}, true);
        if (argmax_out) argmax_out[s] = tok;
        if (k > 0) {
          AXD_CU_CK(cudaMemcpyAsync(
              impl_->d_logits + static_cast<size_t>(k) * static_cast<size_t>(impl_->spec.n_vocab),
              impl_->d_logits, row_bytes, cudaMemcpyDeviceToDevice, impl_->compute_stream));
          AXD_CU_CK(cudaStreamSynchronize(impl_->compute_stream));
        }
      }
      return n_finished;
    }

    if (total_m > impl_->max_batch) {
      vx::fail("GgufEngineBackend::prefill_batch: total tokens {} exceeds max_batch {}", total_m, impl_->max_batch);
    }

    const auto t0 = std::chrono::steady_clock::now();
    if (impl_->embd_raw_pending && impl_->ev_embd_raw_copied) {
      host_spin_wait_event(impl_->ev_embd_raw_copied);
      impl_->embd_raw_pending = false;
    }

    std::vector<int32_t> flat_tokens(static_cast<size_t>(total_m));
    std::vector<int32_t> flat_pos(static_cast<size_t>(total_m));
    std::vector<int32_t> flat_slots_swa(static_cast<size_t>(total_m));
    std::vector<int32_t> flat_slots_glob(static_cast<size_t>(total_m));
    std::vector<int> finished_slice_idx;
    finished_slice_idx.reserve(static_cast<size_t>(n_finished));

    const int swa_ring = (impl_->uniform_swa_ring_cap > 0) ? impl_->uniform_swa_ring_cap : std::max(1024, kPrefillChunkSize);
    const int swa_stride = impl_->uniform_swa_slot_stride;
    const int glob_stride = impl_->uniform_glob_slot_stride;

    int cur_off = 0;
    for (int s = 0; s < n_seqs; ++s) {
      const auto& sl = slices[static_cast<size_t>(s)];
      const int sid = sl.slot_id;
      const int mc = static_cast<int>(sl.tokens.size());
      const int cur_seq = impl_->slot_seq_len[static_cast<size_t>(sid)];
      if (impl_->use_paged_kv) {
        std::vector<std::pair<int32_t, int32_t>> cow_glob, cow_swa;
        if (!impl_->paged_glob.prepare_write_range(sid, cur_seq, mc, cow_glob)) {
          vx::fail("GgufEngineBackend::prefill_batch: paged global KV pool exhausted (slot={}, len={})",
                   sid, cur_seq + mc);
        }
        if (impl_->has_swa_layers && !impl_->paged_swa.prepare_write_range(sid, cur_seq, mc, cow_swa)) {
          vx::fail("GgufEngineBackend::prefill_batch: paged SWA KV pool exhausted (slot={}, len={})",
                   sid, cur_seq + mc);
        }
        impl_->exec_paged_cow_copies(cow_swa, cow_glob);
        impl_->upload_slot_block_table(sid);
      }
      const int base_swa = impl_->use_paged_kv ? sid : (sid * swa_stride);
      const int base_glob = impl_->use_paged_kv ? sid : (sid * glob_stride);
      impl_->h_batch_seqs_swa_pin[s] = kern::gpu::BatchSeqDesc{cur_off, mc, base_swa, cur_seq};
      impl_->h_batch_seqs_glob_pin[s] = kern::gpu::BatchSeqDesc{cur_off, mc, base_glob, cur_seq};

      for (int j = 0; j < mc; ++j) {
        const int pos_j = cur_seq + j;
        const size_t gi = static_cast<size_t>(cur_off + j);
        flat_tokens[gi] = sl.tokens[static_cast<size_t>(j)];
        flat_pos[gi] = pos_j;
        if (impl_->use_paged_kv) {
          flat_slots_glob[gi] = impl_->paged_glob.physical_row(sid, pos_j);
          flat_slots_swa[gi] = impl_->has_swa_layers ? impl_->paged_swa.physical_row(sid, pos_j) : 0;
        } else {
          flat_slots_swa[gi] = base_swa + (pos_j % swa_ring);
          flat_slots_glob[gi] = base_glob + pos_j;
        }
        impl_->h_tok_seq_id_pin[gi] = s;
      }
      if (sl.compute_logits) {
        impl_->h_gather_rows_pin[static_cast<int>(finished_slice_idx.size())] = cur_off + mc - 1;
        finished_slice_idx.push_back(s);
      }
      cur_off += mc;
    }

    AXD_CU_CK(cudaMemcpyAsync(impl_->d_batch_seqs_swa, impl_->h_batch_seqs_swa_pin,
                              static_cast<size_t>(n_seqs) * sizeof(kern::gpu::BatchSeqDesc),
                              cudaMemcpyHostToDevice, impl_->compute_stream));
    AXD_CU_CK(cudaMemcpyAsync(impl_->d_batch_seqs_glob, impl_->h_batch_seqs_glob_pin,
                              static_cast<size_t>(n_seqs) * sizeof(kern::gpu::BatchSeqDesc),
                              cudaMemcpyHostToDevice, impl_->compute_stream));
    AXD_CU_CK(cudaMemcpyAsync(impl_->d_tok_seq_id, impl_->h_tok_seq_id_pin,
                              static_cast<size_t>(total_m) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, impl_->compute_stream));

    GgufEngineImpl::BatchRunArgs bargs{};
    bargs.n_seqs = n_seqs;
    bargs.max_seq_toks = max_seq_toks;
    bargs.max_prefix_len = max_prefix_len;
    bargs.d_seqs_swa = impl_->d_batch_seqs_swa;
    bargs.d_seqs_glob = impl_->d_batch_seqs_glob;
    bargs.h_seqs_swa = impl_->h_batch_seqs_swa_pin;
    bargs.h_seqs_glob = impl_->h_batch_seqs_glob_pin;
    bargs.d_tok_seq_id = impl_->d_tok_seq_id;
    bargs.d_bt_swa = impl_->use_paged_kv ? impl_->d_block_tables_swa : nullptr;
    bargs.d_bt_glob = impl_->use_paged_kv ? impl_->d_block_tables_glob : nullptr;
    bargs.bt_stride = impl_->use_paged_kv ? impl_->bt_stride : 0;
    if (impl_->kv_xq_bits > 0) {
      for (int s = 0; s < n_seqs; ++s) {
        const int sid = slices[static_cast<size_t>(s)].slot_id;
        if (impl_->slot_seq_len[static_cast<size_t>(sid)] == 0 &&
            impl_->slot_mu_frozen[static_cast<size_t>(sid)] == 0u) {
          bargs.xq_init_mu = true;
          break;
        }
      }
    }

    // 1) Single Batched Transformer Body Forward Pass across ALL prefilling prompts (skips LM head on M rows!)
    if (impl_->has_engram_adapter && impl_->engram_adapter) {
      int n_act = 0;
      int off_m = 0;
      for (int s = 0; s < n_seqs; ++s) {
        const auto& sl = slices[static_cast<size_t>(s)];
        const int mc = static_cast<int>(sl.tokens.size());
        n_act += impl_->engram_adapter->gather_linear(
            impl_->slot_tok_history[static_cast<size_t>(sl.slot_id)], sl.tokens.data(), mc,
            impl_->h_engram_c_stage.data() + static_cast<size_t>(off_m) * static_cast<size_t>(impl_->engram_concat_dim),
            impl_->h_engram_active_stage.data() + off_m);
        off_m += mc;
      }
      impl_->upload_engram_staged(total_m, n_act);
    } else {
      impl_->engram_step_active = false;
    }
    impl_->forward_body(flat_tokens.data(), total_m, max_prefix_len,
                        flat_pos.data(), flat_slots_swa.data(), flat_slots_glob.data(),
                        nullptr, /*is_prefill_chunk=*/(total_m > 16), /*last_token_logits_only=*/false,
                        /*need_host_logits=*/false, /*want_top20=*/false,
                        /*skip_lm_head=*/true, {}, &bargs,
                        nullptr, nullptr, nullptr, nullptr, /*keep_device_logits=*/false);

    // 2) Gather ONLY the `n_finished` prompt-tail hidden states and run ONE compact LM Head!
    if (impl_->stage.is_last && n_finished > 0) {
      impl_->last_logits_scaled = false;
      AXD_CU_CK(cudaMemcpyAsync(impl_->d_gather_rows, impl_->h_gather_rows_pin,
                                static_cast<size_t>(n_finished) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, impl_->compute_stream));
      const int g_elems = n_finished * impl_->spec.n_embd;
      k_gather_rows_f32<<<(g_elems + 255) / 256, 256, 0, impl_->compute_stream>>>(
          impl_->d_x, impl_->d_gather_rows, n_finished, impl_->spec.n_embd, impl_->d_proj_tmp);
      auto nop0 = []() {};
      auto nop1 = [](int) {};
      impl_->run_lm_head_rows(impl_->d_proj_tmp, n_finished, /*final_pre_rotated=*/false,
                              /*need_host_logits=*/false, /*want_top20=*/false, keep_device_logits,
                              nop0, nop1);
      if (argmax_out) {
        AXD_CU_CK(cudaMemcpyAsync(impl_->h_argmax_pin, impl_->d_argmax,
                                  static_cast<size_t>(n_finished) * sizeof(int32_t),
                                  cudaMemcpyDeviceToHost, impl_->compute_stream));
      }
    }
    AXD_CU_CK(cudaStreamSynchronize(impl_->compute_stream));
    impl_->embd_raw_pending = false;

    if (argmax_out) {
      for (int s = 0; s < n_seqs; ++s) argmax_out[s] = 0;
      for (int k = 0; k < n_finished; ++k) {
        argmax_out[finished_slice_idx[static_cast<size_t>(k)]] = impl_->h_argmax_pin[k];
      }
    }

    for (int s = 0; s < n_seqs; ++s) {
      const auto& sl = slices[static_cast<size_t>(s)];
      const int sid = sl.slot_id;
      if (impl_->kv_xq_bits > 0) {
        impl_->slot_mu_frozen[static_cast<size_t>(sid)] = 1u;
      }
      int& cur_seq = impl_->slot_seq_len[static_cast<size_t>(sid)];
      int& cur_max = impl_->slot_max_seq[static_cast<size_t>(sid)];
      cur_seq += static_cast<int>(sl.tokens.size());
      cur_max = std::max(cur_max, cur_seq);
      if (impl_->has_engram_adapter) {
        auto& hist = impl_->slot_tok_history[static_cast<size_t>(sid)];
        hist.insert(hist.end(), sl.tokens.begin(), sl.tokens.end());
      }
      if (impl_->use_paged_kv && impl_->has_swa_layers && cur_seq > impl_->uniform_swa_win + impl_->max_batch) {
        impl_->paged_swa.trim_swa_prefix(sid, cur_seq - impl_->uniform_swa_win);
      }
      if (sid == 0) {
        impl_->seq_len = cur_seq;
        impl_->max_seq_since_reset = cur_max;
      }
    }

    const auto t1 = std::chrono::steady_clock::now();
    impl_->stats.prefill_tokens += static_cast<uint64_t>(total_m);
    impl_->stats.prefill_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return n_finished;
  }

  int32_t decode_one(int32_t token_id, float* logits_out, bool keep_device_logits) override {
    AXD_CU_CK(cudaSetDevice(impl_->cfg.device));
    if (impl_->seq_len >= impl_->cfg.max_context) {
      vx::fail("HybridDenseEngine::decode_one: seq_len {} reached max_context {}",
               impl_->seq_len, impl_->cfg.max_context);
    }
    if (impl_->use_paged_kv) {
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
    const int32_t pos = impl_->seq_len;
    impl_->stage_engram_linear(0, &token_id, 1);
    impl_->forward_body(&token_id, 1, impl_->seq_len, &pos, nullptr, nullptr, nullptr,
                        /*is_prefill_chunk=*/false, /*last_token_logits_only=*/false,
                        /*need_host_logits=*/(logits_out != nullptr),
                        /*want_top20=*/false, /*skip_lm_head=*/false, {}, nullptr,
                        nullptr, nullptr, nullptr, nullptr, keep_device_logits);
    AXD_CU_CK(cudaMemcpyAsync(impl_->h_argmax_pin, impl_->d_argmax, sizeof(int32_t),
                              cudaMemcpyDeviceToHost, impl_->compute_stream));
    if (logits_out) {
      AXD_CU_CK(cudaMemcpyAsync(logits_out, impl_->d_logits,
                                static_cast<size_t>(impl_->spec.n_vocab) * sizeof(float),
                                cudaMemcpyDeviceToHost, impl_->compute_stream));
    }
    AXD_CU_CK(cudaStreamSynchronize(impl_->compute_stream));
    impl_->embd_raw_pending = false;
    const int32_t next_tok = impl_->h_argmax_pin[0];
    impl_->seq_len += 1;
    impl_->max_seq_since_reset = std::max(impl_->max_seq_since_reset, impl_->seq_len);
    impl_->slot_seq_len[0] = impl_->seq_len;
    impl_->slot_max_seq[0] = impl_->max_seq_since_reset;
    if (impl_->has_engram_adapter) {
      impl_->slot_tok_history[0].push_back(token_id);
    }

    const auto t1 = std::chrono::steady_clock::now();
    impl_->stats.decode_steps += 1;
    impl_->stats.decode_tokens += 1;
    impl_->stats.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return next_tok;
  }

  void evaluate_tree(const TreeWindow& tree,
                     int32_t* argmax_per_node,
                     float* logits_out,
                     Top20Row* top20_out,
                     bool keep_device_logits) override {
    AXD_CU_CK(cudaSetDevice(impl_->cfg.device));
    const int M = static_cast<int>(tree.tokens.size());
    if (M <= 0 || M > kMaxSpecWindow) {
      vx::fail("HybridDenseEngine::evaluate_tree: M={} out of [1, {}]", M, kMaxSpecWindow);
    }
    if (static_cast<int>(tree.parent.size()) != M) {
      vx::fail("HybridDenseEngine::evaluate_tree: parent.size() != tokens.size()");
    }
    if (impl_->seq_len >= impl_->cfg.max_context) {
      vx::fail("HybridDenseEngine::evaluate_tree: seq_len {} reached max_context {}",
               impl_->seq_len, impl_->cfg.max_context);
    }
    if (static_cast<int64_t>(impl_->seq_len) + M >
        static_cast<int64_t>(impl_->cfg.max_context) + kMaxSpecWindow) {
      vx::fail("HybridDenseEngine::evaluate_tree: seq_len {} + M {} exceeds KV buffer capacity",
               impl_->seq_len, M);
    }
    if (impl_->use_paged_kv) {
      BatchSeqWindow w;
      w.slot_id = 0;
      w.tokens = tree.tokens;
      w.parent = tree.parent;
      evaluate_batch_internal(std::span<const BatchSeqWindow>(&w, 1), argmax_per_node,
                              keep_device_logits || (logits_out != nullptr), nullptr, nullptr, top20_out);
      impl_->last_tree_m = M;
      if (logits_out) {
        for (int m = 0; m < M; ++m) {
          copy_logit_row(m, logits_out + static_cast<size_t>(m) * impl_->spec.n_vocab);
        }
      }
      return;
    }

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int32_t> depth(static_cast<size_t>(M), 0);
    std::vector<int32_t> pos(static_cast<size_t>(M), 0);
    std::vector<uint32_t> mask(static_cast<size_t>(M), 0u);
    impl_->last_slots_swa.resize(static_cast<size_t>(M));
    impl_->last_slots_glob.resize(static_cast<size_t>(M));

    int swa_ring = std::max(1024, kPrefillChunkSize);
    for (size_t l = 0; l < impl_->spec.layers.size(); ++l) {
      if (impl_->spec.layers[l].is_sliding && impl_->layers[l].swa_ring_cap > 0) {
        swa_ring = impl_->layers[l].swa_ring_cap;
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
      pos[static_cast<size_t>(m)] = impl_->seq_len + depth[static_cast<size_t>(m)];
      impl_->last_slots_swa[static_cast<size_t>(m)] = swa_ring + m;
      impl_->last_slots_glob[static_cast<size_t>(m)] = impl_->seq_len + m;
    }
    impl_->last_tree_m = M;
    impl_->last_tree_tokens.assign(tree.tokens.begin(), tree.tokens.end());

    const bool want_top20 = (top20_out != nullptr);
    impl_->stage_engram_tree(0, tree.tokens.data(), tree.parent.data(), M);
    impl_->forward_body(tree.tokens.data(), M, impl_->seq_len,
                        pos.data(), impl_->last_slots_swa.data(), impl_->last_slots_glob.data(),
                        mask.data(), /*is_prefill_chunk=*/false, /*last_token_logits_only=*/false,
                        /*need_host_logits=*/(logits_out != nullptr),
                        want_top20, /*skip_lm_head=*/false, {}, nullptr,
                        nullptr, nullptr, nullptr, nullptr, keep_device_logits);

    if (argmax_per_node) {
      AXD_CU_CK(cudaMemcpyAsync(impl_->h_argmax_pin, impl_->d_argmax,
                                static_cast<size_t>(M) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, impl_->compute_stream));
    }
    if (want_top20) {
      const size_t k_cnt = static_cast<size_t>(M) * kern::gpu::kTopK20;
      AXD_CU_CK(cudaMemcpyAsync(impl_->h_top20_val_pin, impl_->d_top20_val,
                                k_cnt * sizeof(float), cudaMemcpyDeviceToHost, impl_->compute_stream));
      AXD_CU_CK(cudaMemcpyAsync(impl_->h_top20_idx_pin, impl_->d_top20_idx,
                                k_cnt * sizeof(int32_t), cudaMemcpyDeviceToHost, impl_->compute_stream));
    }
    if (logits_out) {
      AXD_CU_CK(cudaMemcpyAsync(logits_out, impl_->d_logits,
                                static_cast<size_t>(M) * impl_->spec.n_vocab * sizeof(float),
                                cudaMemcpyDeviceToHost, impl_->compute_stream));
    }
    AXD_CU_CK(cudaStreamSynchronize(impl_->compute_stream));
    impl_->embd_raw_pending = false;
    if (argmax_per_node) {
      std::memcpy(argmax_per_node, impl_->h_argmax_pin, static_cast<size_t>(M) * sizeof(int32_t));
    }
    if (want_top20) {
      for (int m = 0; m < M; ++m) {
        std::memcpy(top20_out[m].vals, impl_->h_top20_val_pin + static_cast<size_t>(m) * Top20Row::kK,
                    Top20Row::kK * sizeof(float));
        std::memcpy(top20_out[m].ids, impl_->h_top20_idx_pin + static_cast<size_t>(m) * Top20Row::kK,
                    Top20Row::kK * sizeof(int32_t));
      }
    }

    const auto t1 = std::chrono::steady_clock::now();
    impl_->stats.decode_steps += 1;
    impl_->stats.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
  }

  void copy_logit_row(int row, float* dst_host) override {
    AXD_CU_CK(cudaSetDevice(impl_->cfg.device));
    if (row < 0 || row >= impl_->logit_row_cap || !dst_host) {
      vx::fail("GgufEngineBackend::copy_logit_row: invalid row {}", row);
    }
    const float eff_mult = impl_->last_logits_scaled ? 1.0f : impl_->spec.output_multiplier;
    const float eff_cap = impl_->last_logits_scaled ? 0.0f : impl_->spec.final_logit_softcap;
    AXD_CU_CK(kern::gpu::gpu_copy_logit_row(
        impl_->compute_stream, impl_->gpu_sampler, impl_->d_logits, row, impl_->spec.n_vocab,
        eff_mult, eff_cap, dst_host));
  }

  RowLogprobsResult query_gpu_row_top_logprobs(int row, int32_t chosen_tok, int top_k) override {
    AXD_CU_CK(cudaSetDevice(impl_->cfg.device));
    if (row < 0 || row >= impl_->logit_row_cap) {
      vx::fail("GgufEngineBackend::query_gpu_row_top_logprobs: invalid row {} (cap={})", row, impl_->logit_row_cap);
    }
    RowLogprobsResult res;
    int32_t ids[kern::gpu::kTopK20] = {};
    float lps[kern::gpu::kTopK20] = {};
    int cnt = 0;
    const float eff_mult = impl_->last_logits_scaled ? 1.0f : impl_->spec.output_multiplier;
    const float eff_cap = impl_->last_logits_scaled ? 0.0f : impl_->spec.final_logit_softcap;
    AXD_CU_CK(kern::gpu::gpu_query_row_top_logprobs(
        impl_->compute_stream, impl_->gpu_sampler, impl_->d_logits, row, impl_->spec.n_vocab,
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
    AXD_CU_CK(cudaSetDevice(impl_->cfg.device));
    const int chunk = static_cast<int>(tokens.size());
    int& sl = impl_->slot_seq_len[static_cast<size_t>(slot_id)];
    struct ActiveSlotReset { int& r; ~ActiveSlotReset() { r = 0; } } sg{impl_->active_prefill_slot};
    impl_->active_prefill_slot = slot_id;
    std::vector<int32_t> pos(static_cast<size_t>(chunk));
    std::vector<int32_t> sl_swa, sl_glob;
    if (impl_->use_paged_kv) {
      std::vector<std::pair<int32_t, int32_t>> cow_glob, cow_swa;
      if (!impl_->paged_glob.prepare_write_range(slot_id, sl, chunk, cow_glob)) {
        vx::fail("pipeline_prefill_chunk: paged global pool exhausted");
      }
      if (impl_->has_swa_layers && !impl_->paged_swa.prepare_write_range(slot_id, sl, chunk, cow_swa)) {
        vx::fail("pipeline_prefill_chunk: paged SWA pool exhausted");
      }
      impl_->exec_paged_cow_copies(cow_swa, cow_glob);
      impl_->upload_slot_block_table(slot_id);
      sl_glob.resize(static_cast<size_t>(chunk));
      if (impl_->has_swa_layers) sl_swa.resize(static_cast<size_t>(chunk));
    }
    for (int i = 0; i < chunk; ++i) {
      pos[static_cast<size_t>(i)] = sl + i;
      if (impl_->use_paged_kv) {
        sl_glob[static_cast<size_t>(i)] = impl_->paged_glob.physical_row(slot_id, sl + i);
        if (impl_->has_swa_layers) sl_swa[static_cast<size_t>(i)] = impl_->paged_swa.physical_row(slot_id, sl + i);
      }
    }
    const int32_t* d_bt_swa = (impl_->use_paged_kv && impl_->has_swa_layers)
                                  ? (impl_->d_block_tables_swa + static_cast<size_t>(slot_id) * impl_->bt_stride)
                                  : nullptr;
    const int32_t* d_bt_glob = impl_->use_paged_kv
                                   ? (impl_->d_block_tables_glob + static_cast<size_t>(slot_id) * impl_->bt_stride)
                                   : nullptr;
    const bool run_head = impl_->stage.is_last && is_last_chunk && need_logits;
    impl_->stage_engram_linear(slot_id, tokens.data(), chunk);
    impl_->forward_body(tokens.data(), chunk, sl, pos.data(),
                        sl_swa.empty() ? nullptr : sl_swa.data(),
                        sl_glob.empty() ? nullptr : sl_glob.data(),
                        nullptr, (chunk > 16), true, (run_head && last_logits_out != nullptr),
                        false, !run_head,
                        mm_spans,
                        nullptr, d_bt_swa, d_bt_glob, h_in_hidden, h_out_hidden,
                        run_head && keep_device_logits);
    if (impl_->has_engram_adapter) {
      auto& hist = impl_->slot_tok_history[static_cast<size_t>(slot_id)];
      hist.insert(hist.end(), tokens.begin(), tokens.end());
    }
    sl += chunk;
    impl_->slot_max_seq[static_cast<size_t>(slot_id)] = std::max(impl_->slot_max_seq[static_cast<size_t>(slot_id)], sl);
    if (slot_id == 0) { impl_->seq_len = sl; impl_->max_seq_since_reset = impl_->slot_max_seq[0]; }
    if (run_head) {
      if (out_next_tok) {
        AXD_CU_CK(cudaMemcpyAsync(out_next_tok, impl_->d_argmax, sizeof(int32_t),
                                  cudaMemcpyDeviceToHost, impl_->compute_stream));
      }
      if (last_logits_out) {
        AXD_CU_CK(cudaMemcpyAsync(last_logits_out, impl_->d_logits,
                                  static_cast<size_t>(impl_->spec.n_vocab) * sizeof(float),
                                  cudaMemcpyDeviceToHost, impl_->compute_stream));
      }
    }
    AXD_CU_CK(cudaStreamSynchronize(impl_->compute_stream));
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
    AXD_CU_CK(cudaSetDevice(impl_->cfg.device));
    const int chunk = static_cast<int>(tokens.size());
    if (chunk <= 0 || chunk > impl_->max_batch) {
      vx::fail("GgufEngineBackend::pipeline_extract_hidden: chunk {} out of [1, {}]", chunk, impl_->max_batch);
    }
    int& sl = impl_->slot_seq_len[0];
    if (static_cast<int64_t>(sl) + static_cast<int64_t>(chunk) > static_cast<int64_t>(impl_->cfg.max_context)) {
      vx::fail("GgufEngineBackend::pipeline_extract_hidden: seq_len {} + chunk {} > max_context {}",
               sl, chunk, impl_->cfg.max_context);
    }
    std::vector<int32_t> pos(static_cast<size_t>(chunk));
    std::vector<int32_t> sl_swa, sl_glob;
    if (impl_->use_paged_kv) {
      if (!impl_->paged_glob.ensure_capacity(0, sl + chunk)) {
        vx::fail("GgufEngineBackend::pipeline_extract_hidden: paged global KV pool exhausted");
      }
      if (impl_->has_swa_layers && !impl_->paged_swa.ensure_capacity(0, sl + chunk)) {
        vx::fail("GgufEngineBackend::pipeline_extract_hidden: paged SWA KV pool exhausted");
      }
      impl_->upload_slot_block_table(0);
      sl_glob.resize(static_cast<size_t>(chunk));
      if (impl_->has_swa_layers) sl_swa.resize(static_cast<size_t>(chunk));
    }
    for (int i = 0; i < chunk; ++i) {
      pos[static_cast<size_t>(i)] = sl + i;
      if (impl_->use_paged_kv) {
        sl_glob[static_cast<size_t>(i)] = impl_->paged_glob.physical_row(0, sl + i);
        if (impl_->has_swa_layers) sl_swa[static_cast<size_t>(i)] = impl_->paged_swa.physical_row(0, sl + i);
      }
    }
    impl_->stage_engram_linear(0, tokens.data(), chunk);
    impl_->forward_body(tokens.data(), chunk, sl, pos.data(),
                        sl_swa.empty() ? nullptr : sl_swa.data(),
                        sl_glob.empty() ? nullptr : sl_glob.data(),
                        nullptr, (chunk > 16), true, false, false, true, {}, nullptr,
                        impl_->use_paged_kv ? impl_->d_block_tables_swa : nullptr,
                        impl_->use_paged_kv ? impl_->d_block_tables_glob : nullptr,
                        h_in_hidden, apply_final_norm ? nullptr : h_out_hidden);
    if (impl_->has_engram_adapter) {
      auto& hist = impl_->slot_tok_history[0];
      hist.insert(hist.end(), tokens.begin(), tokens.end());
    }
    if (apply_final_norm && h_out_hidden) {
      impl_->apply_norm_rows(impl_->d_x, impl_->d_output_norm, impl_->d_output_norm_bias, chunk, impl_->d_x_norm);
      AXD_CU_CK(cudaMemcpyAsync(h_out_hidden, impl_->d_x_norm,
                                static_cast<size_t>(chunk) * impl_->spec.n_embd * sizeof(float),
                                cudaMemcpyDeviceToHost, impl_->compute_stream));
    }
    AXD_CU_CK(cudaStreamSynchronize(impl_->compute_stream));
    sl += chunk;
    impl_->seq_len = sl;
  }

  void query_gpu_tree_probs_offset(int row_offset, int M, float temperature, float min_p,
                                   const GpuLogitQuery& q, GpuRowProbStats& out,
                                   const uint64_t* const* row_masks, int mask_words) override {
    AXD_CU_CK(cudaSetDevice(impl_->cfg.device));
    if (row_offset < 0 || M <= 0 || M > kMaxSpecWindow || row_offset + M > impl_->logit_row_cap ||
        q.count < 0 || q.count > GpuLogitQuery::kMaxEdges) {
      vx::fail("GgufEngineBackend::query_gpu_tree_probs_offset: invalid offset={} M={} cap={}",
               row_offset, M, impl_->logit_row_cap);
    }
    kern::gpu::DevEdgeQuery64 dq{};
    dq.count = q.count;
    for (int i = 0; i < q.count; ++i) {
      dq.row[i] = q.row[i];
      dq.tok[i] = q.tok[i];
    }
    const float eff_mult = impl_->last_logits_scaled ? 1.0f : impl_->spec.output_multiplier;
    const float eff_cap = impl_->last_logits_scaled ? 0.0f : impl_->spec.final_logit_softcap;
    const float* d_base = impl_->d_logits + static_cast<size_t>(row_offset) * static_cast<size_t>(impl_->spec.n_vocab);
    AXD_CU_CK(kern::gpu::gpu_query_tree_probs(
        impl_->compute_stream, impl_->gpu_sampler, d_base, M, impl_->spec.n_vocab,
        eff_mult, eff_cap, temperature, min_p, dq,
        out.row_max, out.row_Z, out.edge_prob, row_masks, mask_words));
  }

  void query_gpu_tree_probs(int M, float temperature, float min_p,
                            const GpuLogitQuery& q, GpuRowProbStats& out,
                            const uint64_t* const* row_masks, int mask_words) override {
    query_gpu_tree_probs_offset(0, M, temperature, min_p, q, out, row_masks, mask_words);
  }

  void query_gpu_row_tok_probs(int row, float temperature, float min_p,
                               float row_max, double row_Z,
                               const int32_t* tok_ids, int n_toks, float* probs_out,
                               const uint64_t* row_mask, int mask_words) override {
    AXD_CU_CK(cudaSetDevice(impl_->cfg.device));
    if (row < 0 || row >= impl_->logit_row_cap || n_toks < 0 || n_toks > GpuLogitQuery::kMaxEdges) {
      vx::fail("GgufEngineBackend::query_gpu_row_tok_probs: invalid row={} n_toks={}", row, n_toks);
    }
    if (n_toks == 0) return;
    kern::gpu::DevTokList64 dl{};
    dl.count = n_toks;
    for (int i = 0; i < n_toks; ++i) dl.ids[i] = tok_ids[i];
    const float eff_mult = impl_->last_logits_scaled ? 1.0f : impl_->spec.output_multiplier;
    const float eff_cap = impl_->last_logits_scaled ? 0.0f : impl_->spec.final_logit_softcap;
    AXD_CU_CK(kern::gpu::gpu_query_row_tok_probs(
        impl_->compute_stream, impl_->gpu_sampler, impl_->d_logits, row, impl_->spec.n_vocab,
        eff_mult, eff_cap, temperature, min_p, row_max, row_Z, dl, probs_out, row_mask, mask_words));
  }

  int32_t sample_gpu_residual_row(int row, float temperature, float min_p,
                                  float row_max, double row_Z,
                                  const GpuSparseSub& sub, double u_rand,
                                  const uint64_t* row_mask, int mask_words) override {
    AXD_CU_CK(cudaSetDevice(impl_->cfg.device));
    if (row < 0 || row >= impl_->logit_row_cap || sub.count < 0 || sub.count > GpuSparseSub::kMaxEntries) {
      vx::fail("GgufEngineBackend::sample_gpu_residual_row: invalid row={} sub.count={}", row, sub.count);
    }
    kern::gpu::DevSparseSub64 dsub{};
    dsub.count = sub.count;
    for (int i = 0; i < sub.count; ++i) {
      dsub.ids[i] = sub.ids[i];
      dsub.probs[i] = sub.probs[i];
    }
    const float eff_mult = impl_->last_logits_scaled ? 1.0f : impl_->spec.output_multiplier;
    const float eff_cap = impl_->last_logits_scaled ? 0.0f : impl_->spec.final_logit_softcap;
    int32_t out_tok = 0;
    AXD_CU_CK(kern::gpu::gpu_sample_residual_row(
        impl_->compute_stream, impl_->gpu_sampler, impl_->d_logits, row, impl_->spec.n_vocab,
        eff_mult, eff_cap, temperature, min_p, row_max, row_Z,
        dsub, u_rand, out_tok, row_mask, mask_words));
    return out_tok;
  }

  bool supports_gpu_dense_residual(int draft_device) const override {
    return impl_->stage.is_last && (impl_->cfg.device == draft_device);
  }

  int32_t sample_gpu_dense_residual_row(int row, const float* d_draft_row,
                                        float draft_mult, float draft_softcap,
                                        float draft_row_max, double draft_row_Z,
                                        float temperature, float min_p,
                                        float target_row_max, double target_row_Z,
                                        double u_rand,
                                        const uint64_t* row_mask, int mask_words) override {
    AXD_CU_CK(cudaSetDevice(impl_->cfg.device));
    if (row < 0 || row >= impl_->logit_row_cap) {
      vx::fail("GgufEngineBackend::sample_gpu_dense_residual_row: invalid row={}", row);
    }
    const float eff_mult = impl_->last_logits_scaled ? 1.0f : impl_->spec.output_multiplier;
    const float eff_cap = impl_->last_logits_scaled ? 0.0f : impl_->spec.final_logit_softcap;
    int32_t out_tok = 0;
    AXD_CU_CK(kern::gpu::gpu_sample_dense_residual_row(
        impl_->compute_stream, impl_->gpu_sampler, impl_->d_logits, row, impl_->spec.n_vocab,
        eff_mult, eff_cap, d_draft_row, draft_mult, draft_softcap,
        temperature, min_p, target_row_max, target_row_Z, draft_row_max, draft_row_Z,
        u_rand, out_tok, row_mask, mask_words));
    return out_tok;
  }

  void commit_tree_path(std::span<const int32_t> accepted_nodes) override {
    if (accepted_nodes.empty()) return;
    if (impl_->use_paged_kv) {
      BatchSlotCommit c{0, std::vector<int32_t>(accepted_nodes.begin(), accepted_nodes.end())};
      commit_batch_paths(std::span<const BatchSlotCommit>(&c, 1));
      return;
    }
    AXD_CU_CK(cudaSetDevice(impl_->cfg.device));
    const int K = static_cast<int>(accepted_nodes.size());
    if (K > kMaxSpecWindow) vx::fail("commit_tree_path: accepted_nodes.size() {} > {}", K, kMaxSpecWindow);
    if (impl_->seq_len + K > impl_->cfg.max_context) {
      vx::fail("commit_tree_path: seq_len {} + K {} exceeds max_context {}",
               impl_->seq_len, K, impl_->cfg.max_context);
    }
    TreeCommitPlan32 cplan{};
    cplan.seq_base = impl_->seq_len;
    for (int step = 0; step < K; ++step) {
      const int node = accepted_nodes[static_cast<size_t>(step)];
      if (node < 0 || node >= impl_->last_tree_m) vx::fail("commit_tree_path: node {} out of range", node);
      cplan.src_swa[step] = impl_->last_slots_swa[static_cast<size_t>(node)];
      cplan.src_glob[step] = impl_->last_slots_glob[static_cast<size_t>(node)];
    }
    const int max_kv_blocks = (impl_->max_kv_dim + 255) / 256;
    const dim3 grid(static_cast<unsigned>(std::max(1, max_kv_blocks)),
                    static_cast<unsigned>(impl_->stage.l_end - impl_->stage.l_begin));
    if (impl_->kv_xq_bits > 0) {
      k_commit_kv_all_layers<3><<<grid, 256, 0, impl_->compute_stream>>>(impl_->d_kv_commit_descs, cplan, K);
    } else if (impl_->kv_fp4) {
      k_commit_kv_all_layers<2><<<grid, 256, 0, impl_->compute_stream>>>(impl_->d_kv_commit_descs, cplan, K);
    } else if (impl_->kv_int8) {
      k_commit_kv_all_layers<1><<<grid, 256, 0, impl_->compute_stream>>>(impl_->d_kv_commit_descs, cplan, K);
    } else {
      k_commit_kv_all_layers<0><<<grid, 256, 0, impl_->compute_stream>>>(impl_->d_kv_commit_descs, cplan, K);
    }
    if (impl_->has_engram_adapter) {
      auto& hist = impl_->slot_tok_history[0];
      if (hist.size() > static_cast<size_t>(impl_->seq_len)) hist.resize(static_cast<size_t>(impl_->seq_len));
      for (int step = 0; step < K; ++step) {
        const int node = accepted_nodes[static_cast<size_t>(step)];
        hist.push_back((static_cast<size_t>(node) < impl_->last_tree_tokens.size())
                           ? impl_->last_tree_tokens[static_cast<size_t>(node)]
                           : 0);
      }
    }
    impl_->seq_len += K;
    impl_->max_seq_since_reset = std::max(impl_->max_seq_since_reset, impl_->seq_len);
    impl_->slot_seq_len[0] = impl_->seq_len;
    impl_->slot_max_seq[0] = impl_->max_seq_since_reset;
    impl_->stats.decode_tokens += accepted_nodes.size();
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
    AXD_CU_CK(cudaSetDevice(impl_->cfg.device));
    const int n_seqs = static_cast<int>(windows.size());
    if (n_seqs <= 0 || n_seqs > impl_->max_slots) {
      vx::fail("GgufEngineBackend::evaluate_batch: n_seqs={} out of [1, {}]", n_seqs, impl_->max_slots);
    }
    const int max_total_m = impl_->max_decode_m;
    int total_m = 0;
    int max_seq_toks = 0;
    int max_prefix_len = 0;
    uint8_t used_slots[kMaxBatchSlots] = {};
    for (int s = 0; s < n_seqs; ++s) {
      const auto& w = windows[static_cast<size_t>(s)];
      validate_slot(w.slot_id);
      if (used_slots[static_cast<size_t>(w.slot_id)] != 0u) {
        vx::fail("GgufEngineBackend::evaluate_batch: duplicate slot_id {}", w.slot_id);
      }
      used_slots[static_cast<size_t>(w.slot_id)] = 1u;
      const int mc = static_cast<int>(w.tokens.size());
      if (mc <= 0 || mc > kMaxSpecWindow) {
        vx::fail("GgufEngineBackend::evaluate_batch: slot {} tokens.size()={} out of [1, {}]",
                 w.slot_id, mc, kMaxSpecWindow);
      }
      if (!w.parent.empty() && static_cast<int>(w.parent.size()) != mc) {
        vx::fail("GgufEngineBackend::evaluate_batch: slot {} parent.size() != tokens.size()", w.slot_id);
      }
      const int sl = impl_->slot_seq_len[static_cast<size_t>(w.slot_id)];
      if (sl >= impl_->cfg.max_context) {
        vx::fail("GgufEngineBackend::evaluate_batch: slot {} seq_len {} reached max_context {}",
                 w.slot_id, sl, impl_->cfg.max_context);
      }
      if (static_cast<int64_t>(sl) + mc > static_cast<int64_t>(impl_->cfg.max_context) + kMaxSpecWindow) {
        vx::fail("GgufEngineBackend::evaluate_batch: slot {} seq_len {} + M {} exceeds KV capacity",
                 w.slot_id, sl, mc);
      }
      total_m += mc;
      max_seq_toks = std::max(max_seq_toks, mc);
      max_prefix_len = std::max(max_prefix_len, sl);
    }
    if (total_m > max_total_m) {
      vx::fail("GgufEngineBackend::evaluate_batch: total tokens {} exceeds max_decode_m {}",
               total_m, max_total_m);
    }
    if (impl_->stage.is_last && keep_device_logits && total_m > impl_->logit_row_cap) {
      vx::fail("GgufEngineBackend::evaluate_batch: keep_device_logits requested for M={} > logit_row_cap {}",
               total_m, impl_->logit_row_cap);
    }

    if (h_in_hidden == nullptr && h_out_hidden == nullptr && impl_->stage.is_first && impl_->stage.is_last &&
        impl_->max_slots == 1 && n_seqs == 1 && windows[0].slot_id == 0) {
      TreeWindow tw;
      tw.tokens = windows[0].tokens;
      if (!windows[0].parent.empty()) {
        tw.parent = windows[0].parent;
      } else {
        tw.parent.resize(tw.tokens.size(), 0);
        for (size_t i = 1; i < tw.tokens.size(); ++i) tw.parent[i] = static_cast<int32_t>(i - 1);
      }
      evaluate_tree(tw, argmax_out, nullptr, nullptr, keep_device_logits);
      impl_->last_batch_recs.clear();
      GgufEngineImpl::LastBatchRec rec;
      rec.slot_id = 0;
      rec.tok_offset = 0;
      rec.tok_count = static_cast<int>(tw.tokens.size());
      rec.slots_swa = impl_->last_slots_swa;
      rec.slots_glob = impl_->last_slots_glob;
      rec.tokens = tw.tokens;
      impl_->last_batch_recs.push_back(std::move(rec));
      return;
    }

    const auto t0 = std::chrono::steady_clock::now();
    if (impl_->embd_raw_pending && impl_->ev_embd_raw_copied) {
      host_spin_wait_event(impl_->ev_embd_raw_copied);
      impl_->embd_raw_pending = false;
    }
    std::vector<int32_t> flat_tokens(static_cast<size_t>(total_m));
    std::vector<int32_t> flat_pos(static_cast<size_t>(total_m));
    std::vector<int32_t> flat_slots_swa(static_cast<size_t>(total_m));
    std::vector<int32_t> flat_slots_glob(static_cast<size_t>(total_m));
    std::vector<uint32_t> flat_mask(static_cast<size_t>(total_m));

    impl_->last_batch_recs.clear();
    impl_->last_batch_recs.reserve(static_cast<size_t>(n_seqs));

    const int swa_ring = (impl_->uniform_swa_ring_cap > 0) ? impl_->uniform_swa_ring_cap : std::max(1024, kPrefillChunkSize);
    const int swa_stride = impl_->uniform_swa_slot_stride;
    const int glob_stride = impl_->uniform_glob_slot_stride;
    const int paged_glob_scratch_base = impl_->paged_glob_blocks * kKvBlockSize;
    const int paged_swa_scratch_base = impl_->paged_swa_blocks * kKvBlockSize;

    int cur_off = 0;
    for (int s = 0; s < n_seqs; ++s) {
      const auto& w = windows[static_cast<size_t>(s)];
      const int sid = w.slot_id;
      if (impl_->kv_xq_bits > 0) {
        impl_->slot_mu_frozen[static_cast<size_t>(sid)] = 1u;
      }
      const int mc = static_cast<int>(w.tokens.size());
      const int sl = impl_->slot_seq_len[static_cast<size_t>(sid)];
      const bool direct_ar = (mc == 1 && w.parent.empty());
      if (impl_->use_paged_kv) {
        if (direct_ar) {
          std::vector<std::pair<int32_t, int32_t>> cow_glob, cow_swa;
          if (!impl_->paged_glob.prepare_write_range(sid, sl, 1, cow_glob)) {
            vx::fail("evaluate_batch: paged global pool exhausted");
          }
          if (impl_->has_swa_layers && !impl_->paged_swa.prepare_write_range(sid, sl, 1, cow_swa)) {
            vx::fail("evaluate_batch: paged SWA pool exhausted");
          }
          impl_->exec_paged_cow_copies(cow_swa, cow_glob);
        }
        impl_->upload_slot_block_table(sid);
      }
      const int base_swa = impl_->use_paged_kv ? sid : (sid * swa_stride);
      const int base_glob = impl_->use_paged_kv ? sid : (sid * glob_stride);
      impl_->h_batch_seqs_swa_pin[s] = kern::gpu::BatchSeqDesc{cur_off, mc, base_swa, sl};
      impl_->h_batch_seqs_glob_pin[s] = kern::gpu::BatchSeqDesc{cur_off, mc, base_glob, sl};

      GgufEngineImpl::LastBatchRec rec;
      rec.slot_id = sid;
      rec.tok_offset = cur_off;
      rec.tok_count = mc;
      rec.slots_swa.resize(static_cast<size_t>(mc));
      rec.slots_glob.resize(static_cast<size_t>(mc));
      rec.tokens = w.tokens;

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
        if (impl_->use_paged_kv) {
          dst_glob = direct_ar ? impl_->paged_glob.physical_row(sid, pos_j)
                               : (paged_glob_scratch_base + sid * kMaxSpecWindow + j);
          dst_swa = impl_->has_swa_layers
                        ? (direct_ar ? impl_->paged_swa.physical_row(sid, pos_j)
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
        impl_->h_tok_seq_id_pin[gi] = s;
        rec.slots_swa[static_cast<size_t>(j)] = dst_swa;
        rec.slots_glob[static_cast<size_t>(j)] = dst_glob;
      }
      impl_->last_batch_recs.push_back(std::move(rec));
      cur_off += mc;
    }

    AXD_CU_CK(cudaMemcpyAsync(impl_->d_batch_seqs_swa, impl_->h_batch_seqs_swa_pin,
                              static_cast<size_t>(n_seqs) * sizeof(kern::gpu::BatchSeqDesc),
                              cudaMemcpyHostToDevice, impl_->compute_stream));
    AXD_CU_CK(cudaMemcpyAsync(impl_->d_batch_seqs_glob, impl_->h_batch_seqs_glob_pin,
                              static_cast<size_t>(n_seqs) * sizeof(kern::gpu::BatchSeqDesc),
                              cudaMemcpyHostToDevice, impl_->compute_stream));
    AXD_CU_CK(cudaMemcpyAsync(impl_->d_tok_seq_id, impl_->h_tok_seq_id_pin,
                              static_cast<size_t>(total_m) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, impl_->compute_stream));

    GgufEngineImpl::BatchRunArgs bargs{};
    bargs.n_seqs = n_seqs;
    bargs.max_seq_toks = max_seq_toks;
    bargs.max_prefix_len = max_prefix_len;
    bargs.d_seqs_swa = impl_->d_batch_seqs_swa;
    bargs.d_seqs_glob = impl_->d_batch_seqs_glob;
    bargs.h_seqs_swa = impl_->h_batch_seqs_swa_pin;
    bargs.h_seqs_glob = impl_->h_batch_seqs_glob_pin;
    bargs.d_tok_seq_id = impl_->d_tok_seq_id;
    bargs.d_bt_swa = impl_->use_paged_kv ? impl_->d_block_tables_swa : nullptr;
    bargs.d_bt_glob = impl_->use_paged_kv ? impl_->d_block_tables_glob : nullptr;
    bargs.bt_stride = impl_->use_paged_kv ? impl_->bt_stride : 0;

    const bool want_top20 = (impl_->stage.is_last && top20_out != nullptr);
    if (impl_->has_engram_adapter && impl_->engram_adapter) {
      int n_act = 0;
      int off_m = 0;
      for (int s = 0; s < n_seqs; ++s) {
        const auto& w = windows[static_cast<size_t>(s)];
        const int mc = static_cast<int>(w.tokens.size());
        float* c_dst =
            impl_->h_engram_c_stage.data() + static_cast<size_t>(off_m) * static_cast<size_t>(impl_->engram_concat_dim);
        uint8_t* a_dst = impl_->h_engram_active_stage.data() + off_m;
        const auto& hist = impl_->slot_tok_history[static_cast<size_t>(w.slot_id)];
        if (w.parent.empty()) {
          n_act += impl_->engram_adapter->gather_linear(hist, w.tokens.data(), mc, c_dst, a_dst);
        } else {
          n_act += impl_->engram_adapter->gather_tree(hist, w.tokens.data(), w.parent.data(), mc, c_dst, a_dst);
        }
        off_m += mc;
      }
      impl_->upload_engram_staged(total_m, n_act);
    } else {
      impl_->engram_step_active = false;
    }
    impl_->forward_body(flat_tokens.data(), total_m, max_prefix_len,
                        flat_pos.data(), flat_slots_swa.data(), flat_slots_glob.data(),
                        (max_seq_toks == 1) ? nullptr : flat_mask.data(),
                        /*is_prefill_chunk=*/false, /*last_token_logits_only=*/false,
                        /*need_host_logits=*/false, want_top20,
                        /*skip_lm_head=*/(!impl_->stage.is_last), {}, &bargs,
                        nullptr, nullptr, h_in_hidden, h_out_hidden, keep_device_logits);

    if (impl_->stage.is_last && argmax_out) {
      AXD_CU_CK(cudaMemcpyAsync(impl_->h_argmax_pin, impl_->d_argmax,
                                static_cast<size_t>(total_m) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, impl_->compute_stream));
    }
    if (want_top20) {
      const size_t k_cnt = static_cast<size_t>(total_m) * kern::gpu::kTopK20;
      AXD_CU_CK(cudaMemcpyAsync(impl_->h_top20_val_pin, impl_->d_top20_val,
                                k_cnt * sizeof(float), cudaMemcpyDeviceToHost, impl_->compute_stream));
      AXD_CU_CK(cudaMemcpyAsync(impl_->h_top20_idx_pin, impl_->d_top20_idx,
                                k_cnt * sizeof(int32_t), cudaMemcpyDeviceToHost, impl_->compute_stream));
    }
    AXD_CU_CK(cudaStreamSynchronize(impl_->compute_stream));
    impl_->embd_raw_pending = false;
    if (impl_->stage.is_last && argmax_out) {
      std::memcpy(argmax_out, impl_->h_argmax_pin, static_cast<size_t>(total_m) * sizeof(int32_t));
    }
    if (want_top20) {
      for (int m = 0; m < total_m; ++m) {
        std::memcpy(top20_out[m].vals, impl_->h_top20_val_pin + static_cast<size_t>(m) * Top20Row::kK,
                    Top20Row::kK * sizeof(float));
        std::memcpy(top20_out[m].ids, impl_->h_top20_idx_pin + static_cast<size_t>(m) * Top20Row::kK,
                    Top20Row::kK * sizeof(int32_t));
      }
    }
    const auto t1 = std::chrono::steady_clock::now();
    impl_->stats.decode_steps += 1;
    impl_->stats.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
  }

  void commit_batch_paths(std::span<const BatchSlotCommit> commits) override {
    if (commits.empty()) return;
    if (impl_->stage.is_first && impl_->stage.is_last && impl_->max_slots == 1 && commits.size() == 1 && commits[0].slot_id == 0 && impl_->last_batch_recs.empty()) {
      commit_tree_path(commits[0].accepted_nodes);
      return;
    }
    AXD_CU_CK(cudaSetDevice(impl_->cfg.device));
    const int swa_ring = (impl_->uniform_swa_ring_cap > 0) ? impl_->uniform_swa_ring_cap : std::max(1024, kPrefillChunkSize);
    const int swa_stride = impl_->uniform_swa_slot_stride;
    const int glob_stride = impl_->uniform_glob_slot_stride;

    std::vector<int32_t> src_swa, dst_swa, src_glob, dst_glob;
    size_t total_accepted = 0;

    for (const auto& c : commits) {
      if (c.accepted_nodes.empty()) continue;
      validate_slot(c.slot_id);
      const GgufEngineImpl::LastBatchRec* rec = nullptr;
      for (const auto& r : impl_->last_batch_recs) {
        if (r.slot_id == c.slot_id) { rec = &r; break; }
      }
      if (!rec) vx::fail("commit_batch_paths: slot {} not in last evaluate_batch()", c.slot_id);
      const int K = static_cast<int>(c.accepted_nodes.size());
      int& sl = impl_->slot_seq_len[static_cast<size_t>(c.slot_id)];
      if (sl + K > impl_->cfg.max_context) {
        vx::fail("commit_batch_paths: slot {} seq_len {} + K {} exceeds max_context {}",
                 c.slot_id, sl, K, impl_->cfg.max_context);
      }
      const int base_swa = c.slot_id * swa_stride;
      const int base_glob = c.slot_id * glob_stride;
      if (impl_->use_paged_kv) {
        std::vector<std::pair<int32_t, int32_t>> cow_glob, cow_swa;
        if (!impl_->paged_glob.prepare_write_range(c.slot_id, sl, K, cow_glob)) {
          vx::fail("commit_batch_paths: paged global pool exhausted");
        }
        if (impl_->has_swa_layers && !impl_->paged_swa.prepare_write_range(c.slot_id, sl, K, cow_swa)) {
          vx::fail("commit_batch_paths: paged SWA pool exhausted");
        }
        impl_->exec_paged_cow_copies(cow_swa, cow_glob);
      }
      for (int step = 0; step < K; ++step) {
        const int node = c.accepted_nodes[static_cast<size_t>(step)];
        if (node < 0 || node >= rec->tok_count) {
          vx::fail("commit_batch_paths: slot {} node {} out of [0, {})", c.slot_id, node, rec->tok_count);
        }
        const int s_swa = rec->slots_swa[static_cast<size_t>(node)];
        const int d_swa = impl_->use_paged_kv
                              ? (impl_->has_swa_layers ? impl_->paged_swa.physical_row(c.slot_id, sl + step) : 0)
                              : (base_swa + ((sl + step) % swa_ring));
        if ((!impl_->use_paged_kv || impl_->has_swa_layers) && s_swa != d_swa) {
          src_swa.push_back(s_swa);
          dst_swa.push_back(d_swa);
        }
        const int s_glob = rec->slots_glob[static_cast<size_t>(node)];
        const int d_glob = impl_->use_paged_kv ? impl_->paged_glob.physical_row(c.slot_id, sl + step)
                                               : (base_glob + (sl + step));
        if (s_glob != d_glob) {
          src_glob.push_back(s_glob);
          dst_glob.push_back(d_glob);
        }
      }
      if (impl_->has_engram_adapter) {
        auto& hist = impl_->slot_tok_history[static_cast<size_t>(c.slot_id)];
        if (hist.size() > static_cast<size_t>(sl)) hist.resize(static_cast<size_t>(sl));
        for (int step = 0; step < K; ++step) {
          const int node = c.accepted_nodes[static_cast<size_t>(step)];
          hist.push_back((static_cast<size_t>(node) < rec->tokens.size())
                             ? rec->tokens[static_cast<size_t>(node)]
                             : 0);
        }
      }
      sl += K;
      impl_->slot_max_seq[static_cast<size_t>(c.slot_id)] =
          std::max(impl_->slot_max_seq[static_cast<size_t>(c.slot_id)], sl);
      if (impl_->use_paged_kv && impl_->has_swa_layers && sl > impl_->uniform_swa_win + impl_->max_batch) {
        impl_->paged_swa.trim_swa_prefix(c.slot_id, sl - impl_->uniform_swa_win);
      }
      if (impl_->use_paged_kv) {
        impl_->upload_slot_block_table(c.slot_id);
      }
      if (c.slot_id == 0) {
        impl_->seq_len = sl;
        impl_->max_seq_since_reset = impl_->slot_max_seq[0];
      }
      total_accepted += static_cast<size_t>(K);
    }

    const int n_swa = static_cast<int>(src_swa.size());
    const int n_glob = static_cast<int>(src_glob.size());
    if (n_swa > 0 || n_glob > 0) {
      if (impl_->embd_raw_pending && impl_->ev_embd_raw_copied) {
        host_spin_wait_event(impl_->ev_embd_raw_copied);
        impl_->embd_raw_pending = false;
      }
      if (n_swa > 0) {
        std::memcpy(impl_->h_batch_commit_src_swa_pin, src_swa.data(), static_cast<size_t>(n_swa) * sizeof(int32_t));
        std::memcpy(impl_->h_batch_commit_dst_swa_pin, dst_swa.data(), static_cast<size_t>(n_swa) * sizeof(int32_t));
        AXD_CU_CK(cudaMemcpyAsync(impl_->d_batch_commit_src_swa, impl_->h_batch_commit_src_swa_pin,
                                  static_cast<size_t>(n_swa) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, impl_->compute_stream));
        AXD_CU_CK(cudaMemcpyAsync(impl_->d_batch_commit_dst_swa, impl_->h_batch_commit_dst_swa_pin,
                                  static_cast<size_t>(n_swa) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, impl_->compute_stream));
      }
      if (n_glob > 0) {
        std::memcpy(impl_->h_batch_commit_src_glob_pin, src_glob.data(), static_cast<size_t>(n_glob) * sizeof(int32_t));
        std::memcpy(impl_->h_batch_commit_dst_glob_pin, dst_glob.data(), static_cast<size_t>(n_glob) * sizeof(int32_t));
        AXD_CU_CK(cudaMemcpyAsync(impl_->d_batch_commit_src_glob, impl_->h_batch_commit_src_glob_pin,
                                  static_cast<size_t>(n_glob) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, impl_->compute_stream));
        AXD_CU_CK(cudaMemcpyAsync(impl_->d_batch_commit_dst_glob, impl_->h_batch_commit_dst_glob_pin,
                                  static_cast<size_t>(n_glob) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, impl_->compute_stream));
      }
      if (impl_->ev_embd_raw_copied) {
        AXD_CU_CK(cudaEventRecord(impl_->ev_embd_raw_copied, impl_->compute_stream));
        impl_->embd_raw_pending = true;
      }
      const int max_kv_blocks = (impl_->max_kv_dim + 255) / 256;
      const dim3 grid(static_cast<unsigned>(std::max(1, max_kv_blocks)),
                      static_cast<unsigned>(impl_->stage.l_end - impl_->stage.l_begin));
      if (impl_->kv_xq_bits > 0) {
        k_commit_kv_batch_all_layers<3><<<grid, 256, 0, impl_->compute_stream>>>(
            impl_->d_kv_commit_descs, impl_->d_batch_commit_src_swa, impl_->d_batch_commit_dst_swa, n_swa,
            impl_->d_batch_commit_src_glob, impl_->d_batch_commit_dst_glob, n_glob);
      } else if (impl_->kv_fp4) {
        k_commit_kv_batch_all_layers<2><<<grid, 256, 0, impl_->compute_stream>>>(
            impl_->d_kv_commit_descs, impl_->d_batch_commit_src_swa, impl_->d_batch_commit_dst_swa, n_swa,
            impl_->d_batch_commit_src_glob, impl_->d_batch_commit_dst_glob, n_glob);
      } else if (impl_->kv_int8) {
        k_commit_kv_batch_all_layers<1><<<grid, 256, 0, impl_->compute_stream>>>(
            impl_->d_kv_commit_descs, impl_->d_batch_commit_src_swa, impl_->d_batch_commit_dst_swa, n_swa,
            impl_->d_batch_commit_src_glob, impl_->d_batch_commit_dst_glob, n_glob);
      } else {
        k_commit_kv_batch_all_layers<0><<<grid, 256, 0, impl_->compute_stream>>>(
            impl_->d_kv_commit_descs, impl_->d_batch_commit_src_swa, impl_->d_batch_commit_dst_swa, n_swa,
            impl_->d_batch_commit_src_glob, impl_->d_batch_commit_dst_glob, n_glob);
      }
    }
    impl_->last_batch_recs.clear();
    impl_->stats.decode_tokens += total_accepted;
  }

  void prefetch_layer0_dma() override {
    if (impl_->layer0_dma_prefetched) return;
    if (impl_->layers.empty() || impl_->layers[0].n_dma <= 0) return;
    AXD_CU_CK(cudaSetDevice(impl_->cfg.device));
    if (impl_->dma_pp_in_use[0]) {
      AXD_CU_CK(cudaStreamWaitEvent(impl_->dma_stream, impl_->ev_dma_consumed[0], 0));
    }
    const auto& rt0 = impl_->layers[0];
    AXD_CU_CK(cudaMemcpyAsync(impl_->d_dma_pingpong[0], rt0.h_dma_slab, rt0.dma_total_bytes,
                              cudaMemcpyHostToDevice, impl_->dma_stream));
    AXD_CU_CK(cudaEventRecord(impl_->ev_dma_ready[0], impl_->dma_stream));
    (void)cudaStreamQuery(impl_->dma_stream);
    impl_->dma_pp_in_use[0] = true;
    impl_->layer0_dma_prefetched = true;
  }

  void configure_target_taps(std::span<const int32_t> layer_ids,
                             PrefillTapCallback on_prefill_chunk,
                             int min_prefill_tap_pos = 0) override {
    AXD_CU_CK(cudaSetDevice(impl_->cfg.device));
    const bool same_layers =
        (layer_ids.size() == impl_->tap_layer_ids.size()) &&
        std::equal(layer_ids.begin(), layer_ids.end(), impl_->tap_layer_ids.begin());
    impl_->on_prefill_tap_chunk = std::move(on_prefill_chunk);
    impl_->on_slot_prefill_tap_chunk = nullptr;
    impl_->prefill_tap_min_pos = std::max(0, min_prefill_tap_pos);
    impl_->prefill_tap_min_pos_per_slot.assign(
        static_cast<size_t>(impl_->max_slots), impl_->prefill_tap_min_pos);
    if (same_layers && (layer_ids.empty() || impl_->d_tap_bf16 != nullptr)) {
      return;
    }
    impl_->clear_decode_graphs();
    impl_->tap_layer_ids.assign(layer_ids.begin(), layer_ids.end());
    if (impl_->tap_layer_ids.empty()) return;

    for (int32_t lid : impl_->tap_layer_ids) {
      if (lid < 0 || lid >= impl_->spec.n_layer) {
        vx::fail("HybridDenseEngine::configure_target_taps: layer_id {} out of [0, {})", lid, impl_->spec.n_layer);
      }
    }
    const size_t need_bytes = static_cast<size_t>(impl_->max_batch) *
                              impl_->tap_layer_ids.size() *
                              static_cast<size_t>(impl_->spec.n_embd) *
                              sizeof(uint16_t);
    if (need_bytes > impl_->d_tap_alloc_bytes) {
      if (impl_->d_tap_bf16) AXD_CU_CK(cudaFree(impl_->d_tap_bf16));
      impl_->d_tap_bf16 = nullptr;
      AXD_CU_CK(cudaMalloc(&impl_->d_tap_bf16, need_bytes));
      impl_->d_tap_alloc_bytes = need_bytes;
    }
  }

  void set_slot_prefill_tap_callback(SlotPrefillTapCallback on_slot_prefill_chunk) override {
    impl_->on_slot_prefill_tap_chunk = std::move(on_slot_prefill_chunk);
    if (impl_->on_slot_prefill_tap_chunk) impl_->on_prefill_tap_chunk = nullptr;
  }

  void set_slot_prefill_tap_min_pos(int slot_id, int min_prefill_tap_pos) override {
    validate_slot(slot_id);
    if (static_cast<size_t>(slot_id) >= impl_->prefill_tap_min_pos_per_slot.size()) {
      impl_->prefill_tap_min_pos_per_slot.resize(static_cast<size_t>(impl_->max_slots), impl_->prefill_tap_min_pos);
    }
    impl_->prefill_tap_min_pos_per_slot[static_cast<size_t>(slot_id)] = std::max(0, min_prefill_tap_pos);
  }

  const uint16_t* tap_buffer_bf16() const override { return impl_->d_tap_bf16; }
  int tap_concat_dim() const override { return static_cast<int>(impl_->tap_layer_ids.size()) * impl_->spec.n_embd; }

  bool supports_dflash() const override { return true; }

  SharedHeadView shared_output_head() const override {
    SharedHeadView v;
    v.device = impl_->cfg.device;
    v.d_weight = impl_->d_output_head;
    v.type = impl_->head_type;
    v.row_bytes = impl_->head_rb;
    v.n_vocab = impl_->spec.n_vocab;
    v.n_embd = impl_->spec.n_embd;
    v.fitq_sp = impl_->head_is_sp;
    v.adapair_s8 = impl_->head_is_sp && impl_->allow_adapair_mode &&
                   vx::arch::ada::device_uses_adapair_s8(impl_->cfg.device);
    v.scale2 = impl_->head_scale2;
    v.d_row_scales = impl_->d_head_row_scales;
    return v;
  }

  void dequant_token_embedding(int32_t token_id, float* out_f32, float scale) const override {
    if (token_id < 0 || token_id >= impl_->spec.n_vocab) {
      vx::fail("HybridDenseEngine::dequant_token_embedding: token_id {} out of [0, {})", token_id, impl_->spec.n_vocab);
    }
    vx::quant::dequant_row_scaled(impl_->embd_type,
                                  impl_->h_token_embd.data() + static_cast<size_t>(token_id) * impl_->embd_rb,
                                  impl_->spec.n_embd, impl_->embd_scale2, out_f32);
    if (scale != 1.0f) {
      for (int i = 0; i < impl_->spec.n_embd; ++i) out_f32[i] *= scale;
    }
  }

 private:
  std::unique_ptr<GgufEngineImpl> impl_;
};

void configure_engine_slot_target_taps(HybridDenseEngine& engine,
                                       std::span<const int32_t> layer_ids,
                                       SlotPrefillTapCallback on_slot_prefill_chunk,
                                       int default_min_prefill_tap_pos) {
  if (EngineBackend* be = engine.raw_backend()) {
    be->configure_slot_target_taps(layer_ids, std::move(on_slot_prefill_chunk), default_min_prefill_tap_pos);
    return;
  }
  PrefillTapCallback fallback;
  if (on_slot_prefill_chunk) {
    fallback = [cb = std::move(on_slot_prefill_chunk)](const uint16_t* d_taps, int start_pos, int n_tok) {
      cb(0, d_taps, start_pos, n_tok);
    };
  }
  engine.configure_target_taps(layer_ids, std::move(fallback), default_min_prefill_tap_pos);
}

void set_engine_slot_prefill_tap_callback(HybridDenseEngine& engine,
                                          SlotPrefillTapCallback on_slot_prefill_chunk) {
  if (EngineBackend* be = engine.raw_backend()) {
    be->set_slot_prefill_tap_callback(std::move(on_slot_prefill_chunk));
  }
}

void set_engine_slot_prefill_tap_min_pos(HybridDenseEngine& engine,
                                         int slot_id,
                                         int min_prefill_tap_pos) {
  if (EngineBackend* be = engine.raw_backend()) {
    be->set_slot_prefill_tap_min_pos(slot_id, min_prefill_tap_pos);
  }
}

HybridDenseEngine::HybridDenseEngine(const ref::RawDenseWeights& weights,
                                     const plan::SplitPlan& split_plan,
                                     const EngineConfig& cfg) {
  plan::validate_parallel_devices(cfg.parallel_pref, cfg.devices, "HybridDenseEngine");
  const bool want_tp =
      (cfg.devices.size() == 2 || cfg.devices.size() == 4) &&
      cfg.parallel_pref != plan::ParallelPref::Pipeline &&
      (cfg.parallel_pref == plan::ParallelPref::TensorParallel || split_plan.tp_world == static_cast<int>(cfg.devices.size()));
  if (want_tp) {
    std::string why_not;
    if (can_use_gguf_tp(weights, split_plan, cfg, &why_not)) {
      backend_ = make_gguf_tp_engine_backend(weights, split_plan, cfg);
      return;
    }
    if (cfg.parallel_pref == plan::ParallelPref::TensorParallel) {
      vx::fail(
          "HybridDenseEngine: --parallel tp requested for GGUF model '{}', but TP={} sharding "
          "preconditions were not met ({}); use --parallel pp (Pipeline Parallelism) instead",
          weights.spec.name, cfg.devices.size(), why_not.empty() ? "unknown reason" : why_not);
    }
    std::fprintf(stderr,
                 "[Multi-GPU] Auto-switching GGUF model '%s' from TP=%zu to Pipeline Parallelism (--parallel pp): %s\n",
                 weights.spec.name.c_str(), cfg.devices.size(),
                 why_not.empty() ? "TP preconditions not met" : why_not.c_str());
  }
  if (cfg.devices.size() > 1) {
    auto stage_specs = compute_pipeline_stages(weights.spec.n_layer, split_plan, cfg);
    std::vector<std::unique_ptr<EngineBackend>> stages;
    stages.reserve(stage_specs.size());
    for (const auto& [dev, sl] : stage_specs) {
      EngineConfig sc = cfg;
      sc.device = dev;
      sc.devices.clear();
      stages.push_back(std::make_unique<GgufEngineBackend>(weights, split_plan, sc, sl));
    }
    backend_ = make_pipeline_engine_backend(std::move(stages), split_plan);
  } else {
    backend_ = std::make_unique<GgufEngineBackend>(weights, split_plan, cfg);
  }
}

HybridDenseEngine::HybridDenseEngine(const fitq::Fitq1DenseWeights& weights,
                                     const plan::SplitPlan& split_plan,
                                     const EngineConfig& cfg) {
  plan::validate_parallel_devices(cfg.parallel_pref, cfg.devices, "HybridDenseEngine");
  if (cfg.devices.size() == 2 && cfg.parallel_pref != plan::ParallelPref::Pipeline) {
    std::string why_not;
    if (can_use_fitq1_tp2(weights, split_plan, cfg, &why_not)) {
      backend_ = make_fitq1_tp2_engine_backend(weights, split_plan, cfg);
      return;
    }
    if (cfg.parallel_pref == plan::ParallelPref::TensorParallel) {
      vx::fail(
          "HybridDenseEngine: --parallel tp requested for FITQ 1.0 model '{}', but 2-GPU TP=2 sharding "
          "preconditions were not met ({})",
          weights.spec.name, why_not.empty() ? "unknown reason" : why_not);
    }
  }
  if (cfg.devices.size() > 1) {
    auto stage_specs = compute_pipeline_stages(weights.spec.n_layer, split_plan, cfg);
    std::vector<std::unique_ptr<EngineBackend>> stages;
    stages.reserve(stage_specs.size());
    for (const auto& [dev, sl] : stage_specs) {
      EngineConfig sc = cfg;
      sc.device = dev;
      sc.devices.clear();
      stages.push_back(make_fitq1_engine_backend(weights, split_plan, sc, sl));
    }
    backend_ = make_pipeline_engine_backend(std::move(stages), split_plan);
  } else {
    backend_ = make_fitq1_engine_backend(weights, split_plan, cfg);
  }
}

HybridDenseEngine::HybridDenseEngine(std::unique_ptr<EngineBackend> backend) {
  if (!backend) vx::fail("HybridDenseEngine: null backend");
  backend_ = std::move(backend);
}

HybridDenseEngine::~HybridDenseEngine() = default;

void HybridDenseEngine::reset_kv() { backend_->reset_kv(); }
void HybridDenseEngine::truncate_kv(int new_seq_len) { backend_->truncate_kv(new_seq_len); }
bool HybridDenseEngine::can_reuse_kv_prefix(int prefix_len) const { return backend_->can_reuse_kv_prefix(prefix_len); }
int HybridDenseEngine::seq_len() const { return backend_->seq_len(); }
int HybridDenseEngine::max_slots() const { return backend_->max_slots(); }
void HybridDenseEngine::reset_slot_kv(int slot_id) { backend_->reset_slot_kv(slot_id); }
void HybridDenseEngine::truncate_slot_kv(int slot_id, int new_seq_len) { backend_->truncate_slot_kv(slot_id, new_seq_len); }
bool HybridDenseEngine::can_reuse_slot_kv_prefix(int slot_id, int prefix_len) const {
  return backend_->can_reuse_slot_kv_prefix(slot_id, prefix_len);
}
int HybridDenseEngine::slot_seq_len(int slot_id) const { return backend_->slot_seq_len(slot_id); }
int HybridDenseEngine::device() const { return backend_->device(); }
bool HybridDenseEngine::uses_int8_kv() const { return backend_->uses_int8_kv(); }
bool HybridDenseEngine::uses_fp4_kv() const { return backend_->uses_fp4_kv(); }
int HybridDenseEngine::kv_xq_bits() const { return backend_->kv_xq_bits(); }
bool HybridDenseEngine::uses_paged_kv() const { return backend_->uses_paged_kv(); }
PagedKvStats HybridDenseEngine::paged_kv_stats() const { return backend_->paged_kv_stats(); }
int HybridDenseEngine::slot_allocated_kv_blocks(int slot_id) const { return backend_->slot_allocated_kv_blocks(slot_id); }
int HybridDenseEngine::prepare_slot_prefix(int slot_id, std::span<const int32_t> prompt_tokens, bool allow_prefix_share) {
  return backend_->prepare_slot_prefix(slot_id, prompt_tokens, allow_prefix_share);
}
void HybridDenseEngine::commit_slot_prefix_tokens(int slot_id, std::span<const int32_t> tokens, bool cacheable) {
  backend_->commit_slot_prefix_tokens(slot_id, tokens, cacheable);
}
void HybridDenseEngine::release_slot_kv(int slot_id) { backend_->release_slot_kv(slot_id); }
void HybridDenseEngine::extract_embedding(std::span<const int32_t> tokens, float* out_embd,
                                          bool mean_pool, bool l2_normalize) {
  backend_->extract_embedding(tokens, out_embd, mean_pool, l2_normalize);
}
const model::DenseModelSpec& HybridDenseEngine::spec() const { return backend_->spec(); }
const plan::SplitPlan& HybridDenseEngine::split_plan() const { return backend_->split_plan(); }
const EngineStats& HybridDenseEngine::stats() const { return backend_->stats(); }

int32_t HybridDenseEngine::prefill(std::span<const int32_t> prompt_tokens,
                                   float* last_logits_out,
                                   std::span<const MultimodalEmbedSpan> mm_spans,
                                   bool keep_device_logits) {
  return backend_->prefill(prompt_tokens, last_logits_out, mm_spans, keep_device_logits);
}

int32_t HybridDenseEngine::prefill_slot(int slot_id,
                                        std::span<const int32_t> prompt_tokens,
                                        float* last_logits_out,
                                        std::span<const MultimodalEmbedSpan> mm_spans,
                                        bool keep_device_logits) {
  return backend_->prefill_slot(slot_id, prompt_tokens, last_logits_out, mm_spans, keep_device_logits);
}

int HybridDenseEngine::prefill_batch(std::span<const BatchPrefillSlice> slices,
                                     int32_t* argmax_out,
                                     bool keep_device_logits) {
  return backend_->prefill_batch(slices, argmax_out, keep_device_logits);
}

int HybridDenseEngine::max_batch_tokens() const { return backend_->max_batch_tokens(); }
bool HybridDenseEngine::supports_batched_prefill() const { return backend_->supports_batched_prefill(); }

int32_t HybridDenseEngine::decode_one(int32_t token_id, float* logits_out, bool keep_device_logits) {
  return backend_->decode_one(token_id, logits_out, keep_device_logits);
}

void HybridDenseEngine::evaluate_tree(const TreeWindow& tree,
                                      int32_t* argmax_per_node,
                                      float* logits_out,
                                      Top20Row* top20_out,
                                      bool keep_device_logits) {
  backend_->evaluate_tree(tree, argmax_per_node, logits_out, top20_out, keep_device_logits);
}

void HybridDenseEngine::evaluate_batch(std::span<const BatchSeqWindow> windows,
                                       int32_t* argmax_out,
                                       bool keep_device_logits) {
  backend_->evaluate_batch(windows, argmax_out, keep_device_logits);
}

void HybridDenseEngine::commit_batch_paths(std::span<const BatchSlotCommit> commits) {
  backend_->commit_batch_paths(commits);
}

int HybridDenseEngine::max_logit_rows() const { return backend_->max_logit_rows(); }

int HybridDenseEngine::max_eval_batch_tokens() const { return backend_->max_eval_batch_tokens(); }

void HybridDenseEngine::query_gpu_tree_probs_offset(int row_offset, int M, float temperature, float min_p,
                                                    const GpuLogitQuery& q, GpuRowProbStats& out,
                                                    const uint64_t* const* row_masks, int mask_words) {
  backend_->query_gpu_tree_probs_offset(row_offset, M, temperature, min_p, q, out, row_masks, mask_words);
}

void HybridDenseEngine::copy_logit_row(int row, float* dst_host) {
  backend_->copy_logit_row(row, dst_host);
}

RowLogprobsResult HybridDenseEngine::query_gpu_row_top_logprobs(int row, int32_t chosen_tok, int top_k) {
  return backend_->query_gpu_row_top_logprobs(row, chosen_tok, top_k);
}

void HybridDenseEngine::query_gpu_tree_probs(int M, float temperature, float min_p,
                                             const GpuLogitQuery& q, GpuRowProbStats& out,
                                             const uint64_t* const* row_masks, int mask_words) {
  backend_->query_gpu_tree_probs(M, temperature, min_p, q, out, row_masks, mask_words);
}

void HybridDenseEngine::query_gpu_row_tok_probs(int row, float temperature, float min_p,
                                                float row_max, double row_Z,
                                                const int32_t* tok_ids, int n_toks, float* probs_out,
                                                const uint64_t* row_mask, int mask_words) {
  backend_->query_gpu_row_tok_probs(row, temperature, min_p, row_max, row_Z,
                                    tok_ids, n_toks, probs_out, row_mask, mask_words);
}

int32_t HybridDenseEngine::sample_gpu_residual_row(int row, float temperature, float min_p,
                                                   float row_max, double row_Z,
                                                   const GpuSparseSub& sub, double u_rand,
                                                   const uint64_t* row_mask, int mask_words) {
  return backend_->sample_gpu_residual_row(row, temperature, min_p, row_max, row_Z,
                                           sub, u_rand, row_mask, mask_words);
}

bool HybridDenseEngine::supports_gpu_dense_residual(int draft_device) const {
  return backend_->supports_gpu_dense_residual(draft_device);
}

int32_t HybridDenseEngine::sample_gpu_dense_residual_row(int row, const float* d_draft_row,
                                                         float draft_mult, float draft_softcap,
                                                         float draft_row_max, double draft_row_Z,
                                                         float temperature, float min_p,
                                                         float target_row_max, double target_row_Z,
                                                         double u_rand,
                                                         const uint64_t* row_mask, int mask_words) {
  return backend_->sample_gpu_dense_residual_row(row, d_draft_row, draft_mult, draft_softcap,
                                                 draft_row_max, draft_row_Z, temperature, min_p,
                                                 target_row_max, target_row_Z, u_rand, row_mask, mask_words);
}

void HybridDenseEngine::commit_tree_path(std::span<const int32_t> accepted_nodes) {
  backend_->commit_tree_path(accepted_nodes);
}

void HybridDenseEngine::prefetch_layer0_dma() { backend_->prefetch_layer0_dma(); }

void HybridDenseEngine::configure_target_taps(std::span<const int32_t> layer_ids,
                                              PrefillTapCallback on_prefill_chunk,
                                              int min_prefill_tap_pos) {
  backend_->configure_target_taps(layer_ids, std::move(on_prefill_chunk), min_prefill_tap_pos);
}

const uint16_t* HybridDenseEngine::tap_buffer_bf16() const { return backend_->tap_buffer_bf16(); }
const uint16_t* HybridDenseEngine::tap_buffer_bf16_rank(int rank) const { return backend_->tap_buffer_bf16_rank(rank); }
int HybridDenseEngine::tap_concat_dim() const { return backend_->tap_concat_dim(); }
SharedHeadView HybridDenseEngine::shared_output_head() const { return backend_->shared_output_head(); }
SharedHeadView HybridDenseEngine::shared_output_head_rank(int rank) const { return backend_->shared_output_head_rank(rank); }
SharedHeadView HybridDenseEngine::shared_output_head_shard(int rank, int* out_v0) const {
  return backend_->shared_output_head_shard(rank, out_v0);
}
int HybridDenseEngine::tp_world() const { return backend_->tp_world(); }
int HybridDenseEngine::tp_device(int rank) const { return backend_->tp_device(rank); }
bool HybridDenseEngine::tp_p2p_active() const { return backend_->tp_p2p_active(); }
std::string HybridDenseEngine::tp_link_label() const { return backend_->tp_link_label(); }
DualRankExecutor* HybridDenseEngine::tp2_executor() const { return backend_->tp2_executor(); }
bool HybridDenseEngine::supports_dflash() const { return backend_->supports_dflash(); }

void HybridDenseEngine::dequant_token_embedding(int32_t token_id, float* out_f32, float scale) const {
  backend_->dequant_token_embedding(token_id, out_f32, scale);
}

}  // namespace axd::engine
