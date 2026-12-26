#include "ds41/ds41_gpu_sampler.cuh"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "spec/philox.h"

namespace vx::ds41::kern {

namespace {

constexpr int kTopK = 128;
constexpr int kMergeCap = 512;  // 4 shards * 128
constexpr int kMaxRows = Config::kMaxSpecWindow;
constexpr int kMaxPen = 256;
constexpr int kPenHashCap = 512;
constexpr int kBlockThreads = 256;

// RAII guard restoring the caller's active CUDA device on scope exit.
struct CudaDevGuard {
  int prev = -1;
  CudaDevGuard() {
    if (cudaGetDevice(&prev) != cudaSuccess) {
      prev = -1;
      (void)cudaGetLastError();
    }
  }
  ~CudaDevGuard() {
    if (prev >= 0) {
      (void)cudaSetDevice(prev);
    }
  }
  CudaDevGuard(const CudaDevGuard&) = delete;
  CudaDevGuard& operator=(const CudaDevGuard&) = delete;
};

// ---- Bit-exact order-preserving float <-> uint32 key helpers (matches src/spec/dsampler.h) ----
__device__ __forceinline__ uint32_t fkey_dev(float f) {
  uint32_t u = __float_as_uint(f);
  if (u == 0x80000000u) u = 0u;  // normalize -0.0f to +0.0f
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float funkey_dev(uint32_t k) {
  return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}

// Larger packed key <=> strictly higher logit value, tie-broken by LOWER global token ID.
__device__ __forceinline__ uint64_t pack_key_dev(float val, int32_t tok_id) {
  return (static_cast<uint64_t>(fkey_dev(val)) << 32) |
         static_cast<uint64_t>(0xffffffffu - static_cast<uint32_t>(tok_id));
}

__device__ __forceinline__ float unpack_val_dev(uint64_t key) {
  return funkey_dev(static_cast<uint32_t>(key >> 32));
}

__device__ __forceinline__ int32_t unpack_tok_dev(uint64_t key) {
  return static_cast<int32_t>(0xffffffffu - static_cast<uint32_t>(key));
}

// ---- Block-level Bitonic Sorts in Shared Memory (256 threads) ----
__device__ __forceinline__ void block_bitonic_sort_desc_1024(uint64_t* s_buf, int tid) {
  for (int k = 2; k <= 1024; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      const int low_mask = j - 1;
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int pair = tid + p * 256;
        const int i = ((pair & ~low_mask) << 1) | (pair & low_mask);
        const int ixj = i | j;
        const bool want_desc = ((i & k) == 0);
        const uint64_t a = s_buf[i];
        const uint64_t b = s_buf[ixj];
        if (want_desc ? (a < b) : (a > b)) {
          s_buf[i] = b;
          s_buf[ixj] = a;
        }
      }
      __syncthreads();
    }
  }
}

__device__ __forceinline__ void block_bitonic_sort_desc_512(uint64_t* s_buf, int tid) {
  for (int k = 2; k <= 512; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      const int low_mask = j - 1;
      const int i = ((tid & ~low_mask) << 1) | (tid & low_mask);
      const int ixj = i | j;
      const bool want_desc = ((i & k) == 0);
      const uint64_t a = s_buf[i];
      const uint64_t b = s_buf[ixj];
      if (want_desc ? (a < b) : (a > b)) {
        s_buf[i] = b;
        s_buf[ixj] = a;
      }
      __syncthreads();
    }
  }
}

__device__ __forceinline__ void block_bitonic_sort_asc_512(uint64_t* s_buf, int tid) {
  for (int k = 2; k <= 512; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      const int low_mask = j - 1;
      const int i = ((tid & ~low_mask) << 1) | (tid & low_mask);
      const int ixj = i | j;
      const bool want_asc = ((i & k) == 0);
      const uint64_t a = s_buf[i];
      const uint64_t b = s_buf[ixj];
      if (want_asc ? (a > b) : (a < b)) {
        s_buf[i] = b;
        s_buf[ixj] = a;
      }
      __syncthreads();
    }
  }
}

// ---- Device-side POD transfer structs ----
struct alignas(16) ShardRowTopK {
  uint64_t keys[kTopK];
  double sum_exp;
  float max_s;
  uint32_t n_fin;
  uint32_t count;
  uint32_t overflow;
  uint32_t scaled_inf;
};

struct alignas(16) MergedRowDist {
  int32_t toks[kMergeCap];
  double probs[kMergeCap];
  int32_t top20_toks[20];
  double top20_logits[20];
  int32_t count;
  int32_t top20_count;
  int32_t argmax_tok;
  uint8_t fallback;
};

struct SampleOut {
  int32_t toks[kMaxRows];
  uint8_t row_fb[kMaxRows];
};

struct VerifyWalkOut {
  int32_t accepted[kMaxRows];
  int8_t acc_nodes[kMaxRows];
  int32_t n_acc;
  int32_t relaxed_cnt;
  int32_t fallback_node;
  uint8_t need_fallback;
  uint8_t pad[3];
};

struct ShardMaskArgs {
  const uint32_t* d_lang_mask;
  const uint32_t* d_lang_soft_mask;
  const uint32_t* d_gram_masks;
  uint32_t gram_row_mask;
  uint32_t valid_row_mask;
  int mask_words;
  int mask_uses_local_idx;
  int lang_hard;
  float lang_bias;
  float lang_soft_bias;
};

struct ShardPenArgs {
  const int32_t* d_pen_ids;
  const uint16_t* d_pen_cnts;
  int16_t row_n_pen[kMaxRows];
  int per_row;
  float repeat_penalty;
  float freq_penalty;
  float pres_penalty;
};

struct MergeSampleArgs {
  uint64_t base_seed;
  int start_pos;
  int is_tree;
  int8_t tree_depth[kMaxRows];
  TreeChildrenMeta relax_children;
  int32_t special_lo;
  int32_t special_hi;
  int mtp3_runner_up;
};

struct WalkTreeArgs {
  uint64_t base_seed;
  int32_t root_pos;
  int32_t is_greedy;
  float relax_r;
  int32_t special_lo;
  int32_t special_hi;
  int32_t mtp3_runner_up;
  int32_t node_tok[kMaxRows];
  int8_t node_depth[kMaxRows];
  int8_t node_n_child[kMaxRows];
  int8_t node_child[kMaxRows][kMaxRows];
};

// ---- Pure-Temperature (top_k<=0, top_p>=1, min_p<=0) Full-Vocab Exact Shard-Prefix CDF Structs ----
struct alignas(16) ShardPureTempRow {
  double sum_exp;              // FP64 online softmax sum(exp(double(s) - double(max_s))) in this shard
  float max_s;                 // exact max(fl(z * inv_t)) in this shard (-INF if n_fin == 0)
  uint32_t n_fin;              // finite token count in this shard
  uint32_t scaled_inf;         // 1 iff any finite z produced !isfinite(z * inv_t)
  uint32_t pad;
  float child_s[kMaxRows];     // O(1) pre-gathered transformed s for child j if owned by this shard, else -INF
};

struct ChildTokMeta {
  int32_t tok[kMaxRows][kMaxRows];
  int8_t n_child[kMaxRows];
};

struct alignas(16) PureTempCdfPlan {
  double rem_target;           // u * Z_rem - cum_before_win_shard
  float global_mx;             // exact max(s) across all shards
  int32_t row;                 // target row index [0..n_eval-1]
  int32_t win_shard;           // bracketing shard r* in [0..n_shards-1]
  int32_t bonus_slot;          // verify mode: index in out_walk->accepted[] for bonus token
  int32_t n_excl;              // rejected deterministic draft tokens excluded from residual
  int32_t excl[kMaxRows];
  uint8_t is_last_pos_shard;   // 1 iff win_shard is the last shard with positive remaining mass
  uint8_t need_fallback;       // 1 iff degenerate (n_fin==0 / scaled_inf / Z_rem<=0)
  uint8_t pad[2];
};

struct CdfPtr4 {
  const float* logits[4];
  const uint32_t* lang_mask[4];
  const uint32_t* lang_soft_mask[4];
  const uint32_t* gram_masks[4];
};

struct SingleCdfOut {
  int32_t tok;
  uint8_t fb;
  uint8_t pad[3];
};

// ---- Stage 1 Device Helpers (Shared by Argmax-Only and Top-128 Shard Kernels) ----
__device__ __forceinline__ int build_pen_table_dev(int row, int tid, int g_base, int v_loc, int vocab,
                                                   const ShardPenArgs& pen_args,
                                                   int32_t* s_pen_tok, uint16_t* s_pen_cnt,
                                                   int& s_has_local_pen) {
  if (tid == 0) s_has_local_pen = 0;
  const int n_pen_row = static_cast<int>(pen_args.row_n_pen[row]);
  if (n_pen_row > 0 && pen_args.d_pen_ids != nullptr && pen_args.d_pen_cnts != nullptr) {
    s_pen_tok[tid] = -1;
    s_pen_tok[tid + 256] = -1;
    s_pen_cnt[tid] = 0u;
    s_pen_cnt[tid + 256] = 0u;
    __syncthreads();
    if (tid == 0) {
      const int off = (pen_args.per_row != 0) ? (row * kMaxPen) : 0;
      const int32_t* pids = pen_args.d_pen_ids + off;
      const uint16_t* pcnts = pen_args.d_pen_cnts + off;
      const int lim = (n_pen_row > kMaxPen) ? kMaxPen : n_pen_row;
      const int shard_hi = (g_base + v_loc < vocab) ? (g_base + v_loc) : vocab;
      int local_added = 0;
      for (int i = 0; i < lim; ++i) {
        const int32_t tk = pids[i];
        if (tk < g_base || tk >= shard_hi) continue;
        const uint32_t h = (static_cast<uint32_t>(tk) * 2654435761u) >> 23;
        for (int probe = 0; probe < kPenHashCap; ++probe) {
          const uint32_t slot = (h + static_cast<uint32_t>(probe)) & (kPenHashCap - 1u);
          if (s_pen_tok[slot] == -1) {
            s_pen_tok[slot] = tk;
            s_pen_cnt[slot] = pcnts[i];
            ++local_added;
            break;
          }
          if (s_pen_tok[slot] == tk) {
            const uint32_t sum_c = static_cast<uint32_t>(s_pen_cnt[slot]) + static_cast<uint32_t>(pcnts[i]);
            s_pen_cnt[slot] = static_cast<uint16_t>((sum_c > 65535u) ? 65535u : sum_c);
            break;
          }
        }
      }
      s_has_local_pen = local_added;
    }
    __syncthreads();
  } else {
    __syncthreads();
  }
  return s_has_local_pen;
}

__device__ __forceinline__ float apply_masks_and_pen_dev(float z, int loc, int gid,
                                                         const ShardMaskArgs& mask_args,
                                                         const uint32_t* gram_row,
                                                         const ShardPenArgs& pen_args,
                                                         bool do_pen,
                                                         const int32_t* s_pen_tok,
                                                         const uint16_t* s_pen_cnt) {
  const int m_idx = (mask_args.mask_uses_local_idx != 0) ? loc : gid;
  const int m_word = m_idx >> 5;
  const uint32_t m_bit = 1u << (m_idx & 31);

  // Transform order matches ds41_backend.cpp + spec::apply_mask_and_penalties:
  //   1. Language guard (hard ban -> -INF, or soft bias)
  //   2. Optional secondary soft language guard (when hard + soft are both active)
  //   3. Grammar bitmask (bit == 0 -> -INF)
  //   4. Repetition / frequency / presence penalties
  if (mask_args.d_lang_mask != nullptr) {
    if ((mask_args.d_lang_mask[m_word] & m_bit) == 0u) {
      if (mask_args.lang_hard != 0) {
        z = -CUDART_INF_F;
      } else if (isfinite(z)) {
        z = __fadd_rn(z, mask_args.lang_bias);
      }
    }
  }
  if (mask_args.d_lang_soft_mask != nullptr && isfinite(z)) {
    if ((mask_args.d_lang_soft_mask[m_word] & m_bit) == 0u) {
      z = __fadd_rn(z, mask_args.lang_soft_bias);
    }
  }
  if (gram_row != nullptr) {
    if ((gram_row[m_word] & m_bit) == 0u) {
      z = -CUDART_INF_F;
    }
  }
  if (do_pen && isfinite(z)) {
    const uint32_t h = (static_cast<uint32_t>(gid) * 2654435761u) >> 23;
    uint16_t cnt = 0u;
    for (int probe = 0; probe < kPenHashCap; ++probe) {
      const uint32_t slot = (h + static_cast<uint32_t>(probe)) & (kPenHashCap - 1u);
      const int32_t key = s_pen_tok[slot];
      if (key == -1) break;
      if (key == gid) {
        cnt = s_pen_cnt[slot];
        break;
      }
    }
    if (cnt > 0u) {
      z = (z > 0.0f) ? __fdiv_rn(z, pen_args.repeat_penalty)
                     : __fmul_rn(z, pen_args.repeat_penalty);
      z = __fsub_rn(z, __fadd_rn(__fmul_rn(static_cast<float>(cnt), pen_args.freq_penalty),
                                 pen_args.pres_penalty));
    }
  }
  return z;
}

// ---- Stage 1A: Fast Single-Pass Masked/Penalized Greedy Argmax Kernel (~3.2 KB smem) ----
__global__ void __launch_bounds__(kBlockThreads) k_shard_argmax_sm70(
    const float* __restrict__ d_logits, int v_loc, int g_base, int vocab,
    ShardMaskArgs mask_args, ShardPenArgs pen_args,
    ShardRowTopK* __restrict__ out_shard) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  if (((mask_args.valid_row_mask >> row) & 1u) == 0u) {
    if (tid == 0) {
      out_shard[row].sum_exp = 0.0;
      out_shard[row].max_s = -CUDART_INF_F;
      out_shard[row].n_fin = 0u;
      out_shard[row].count = 0u;
      out_shard[row].overflow = 0u;
      out_shard[row].scaled_inf = 0u;
      out_shard[row].keys[0] = 0ULL;
    }
    return;
  }

  __shared__ int32_t s_pen_tok[kPenHashCap];
  __shared__ uint16_t s_pen_cnt[kPenHashCap];
  __shared__ int s_has_local_pen;
  __shared__ uint32_t s_wnfin[8];
  __shared__ uint64_t s_wbest[8];

  const bool do_pen =
      (build_pen_table_dev(row, tid, g_base, v_loc, vocab, pen_args, s_pen_tok, s_pen_cnt, s_has_local_pen) > 0);
  const float* row_logits = d_logits + static_cast<size_t>(row) * static_cast<size_t>(v_loc);
  const uint32_t* gram_row =
      (mask_args.d_gram_masks != nullptr && ((mask_args.gram_row_mask >> row) & 1u) != 0u)
          ? (mask_args.d_gram_masks + static_cast<size_t>(row) * static_cast<size_t>(mask_args.mask_words))
          : nullptr;

  uint32_t th_nfin = 0u;
  uint64_t th_best_key = 0ULL;
  const int n_tiles = (v_loc + kBlockThreads - 1) / kBlockThreads;
  for (int tile = 0; tile < n_tiles; ++tile) {
    const int loc = tile * kBlockThreads + tid;
    const int gid = g_base + loc;
    if (loc < v_loc && gid < vocab) {
      const float z = apply_masks_and_pen_dev(row_logits[loc], loc, gid, mask_args, gram_row,
                                              pen_args, do_pen, s_pen_tok, s_pen_cnt);
      if (isfinite(z)) {
        ++th_nfin;
        const uint64_t k = pack_key_dev(z, gid);
        if (k > th_best_key) th_best_key = k;
      }
    }
  }

  uint32_t wnfin = th_nfin;
  unsigned long long wbest = static_cast<unsigned long long>(th_best_key);
  for (int off = 16; off > 0; off >>= 1) {
    wnfin += __shfl_xor_sync(0xffffffffu, wnfin, off);
    const unsigned long long ob = __shfl_xor_sync(0xffffffffu, wbest, off);
    if (ob > wbest) wbest = ob;
  }
  if (lane == 0) {
    s_wnfin[warp] = wnfin;
    s_wbest[warp] = static_cast<uint64_t>(wbest);
  }
  __syncthreads();
  if (tid == 0) {
    uint32_t tot_nfin = 0u;
    uint64_t bkey = 0ULL;
    for (int w = 0; w < 8; ++w) {
      tot_nfin += s_wnfin[w];
      if (s_wbest[w] > bkey) bkey = s_wbest[w];
    }
    out_shard[row].keys[0] = bkey;
    out_shard[row].max_s = (tot_nfin > 0u) ? unpack_val_dev(bkey) : -CUDART_INF_F;
    out_shard[row].sum_exp = 0.0;
    out_shard[row].n_fin = tot_nfin;
    out_shard[row].count = (tot_nfin > 0u) ? 1u : 0u;
    out_shard[row].overflow = (tot_nfin > 1u) ? 1u : 0u;
    out_shard[row].scaled_inf = 0u;
  }
}

// ---- Stage 1B: Per-Shard Single-Pass CTA-per-Row Exact Top-128 + Online Softmax Kernel (~11.5 KB smem) ----
__global__ void __launch_bounds__(kBlockThreads) k_shard_topk_sm70(
    const float* __restrict__ d_logits, int v_loc, int g_base, int vocab,
    float inv_t, int is_temp, ShardMaskArgs mask_args, ShardPenArgs pen_args,
    ShardRowTopK* __restrict__ out_shard) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  if (((mask_args.valid_row_mask >> row) & 1u) == 0u) {
    if (tid == 0) {
      out_shard[row].sum_exp = 0.0;
      out_shard[row].max_s = -CUDART_INF_F;
      out_shard[row].n_fin = 0u;
      out_shard[row].count = 0u;
      out_shard[row].overflow = 0u;
      out_shard[row].scaled_inf = 0u;
      out_shard[row].keys[0] = 0ULL;
    }
    return;
  }

  __shared__ uint64_t s_buf[1024];
  __shared__ int32_t s_pen_tok[kPenHashCap];
  __shared__ uint16_t s_pen_cnt[kPenHashCap];
  __shared__ int s_has_local_pen;
  __shared__ uint32_t s_cnt;
  __shared__ uint64_t s_thresh;
  __shared__ float s_wmax[8];
  __shared__ double s_wsum[8];
  __shared__ uint32_t s_wnfin[8];
  __shared__ uint32_t s_wsinf[8];
  __shared__ float s_block_max;

  if (tid == 0) {
    s_cnt = 0u;
    s_thresh = 0ULL;
  }
  const bool do_pen =
      (build_pen_table_dev(row, tid, g_base, v_loc, vocab, pen_args, s_pen_tok, s_pen_cnt, s_has_local_pen) > 0);
  const float* row_logits = d_logits + static_cast<size_t>(row) * static_cast<size_t>(v_loc);
  const uint32_t* gram_row =
      (mask_args.d_gram_masks != nullptr && ((mask_args.gram_row_mask >> row) & 1u) != 0u)
          ? (mask_args.d_gram_masks + static_cast<size_t>(row) * static_cast<size_t>(mask_args.mask_words))
          : nullptr;

  float th_max = -CUDART_INF_F;
  double th_sum = 0.0;
  uint32_t th_nfin = 0u;
  uint32_t th_sinf = 0u;

  const int n_tiles = (v_loc + kBlockThreads - 1) / kBlockThreads;
  for (int tile = 0; tile < n_tiles; ++tile) {
    const int loc = tile * kBlockThreads + tid;
    const int gid = g_base + loc;
    uint64_t my_key = 0ULL;

    if (loc < v_loc && gid < vocab) {
      const float z = apply_masks_and_pen_dev(row_logits[loc], loc, gid, mask_args, gram_row,
                                              pen_args, do_pen, s_pen_tok, s_pen_cnt);
      if (isfinite(z)) {
        ++th_nfin;
        float s = z;
        if (is_temp != 0) {
          s = __fmul_rn(z, inv_t);
          if (!isfinite(s)) {
            th_sinf = 1u;
            s = 0.0f;
          } else {
            // Online softmax in FP64 (1 pass over HBM2, zero overflow/underflow)
            if (s > th_max) {
              if (th_sum > 0.0) {
                const double diff = static_cast<double>(th_max) - static_cast<double>(s);
                th_sum = (diff < -745.2) ? 0.0 : (th_sum * ::exp(diff));
              }
              th_max = s;
              th_sum += 1.0;
            } else {
              const double diff = static_cast<double>(s) - static_cast<double>(th_max);
              if (diff > -55.0) {
                th_sum += ::exp(diff);
              }
            }
          }
        }
        my_key = pack_key_dev(s, gid);
      }
    }

    const bool pass = (my_key > s_thresh);
    const uint32_t mask = __ballot_sync(0xffffffffu, pass);
    if (mask != 0u) {
      const int w_cnt = __popc(mask);
      const int w_off = __popc(mask & ((1u << lane) - 1u));
      uint32_t base_slot = 0u;
      if (lane == 0) {
        base_slot = atomicAdd(&s_cnt, static_cast<uint32_t>(w_cnt));
      }
      base_slot = __shfl_sync(0xffffffffu, base_slot, 0);
      if (pass) {
        s_buf[base_slot + static_cast<uint32_t>(w_off)] = my_key;
      }
    }
    __syncthreads();
    if (s_cnt >= 768u) {
      const uint32_t cur_cnt = s_cnt;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int idx = tid + p * 256;
        if (static_cast<uint32_t>(idx) >= cur_cnt) s_buf[idx] = 0ULL;
      }
      __syncthreads();
      block_bitonic_sort_desc_1024(s_buf, tid);
      if (tid == 0) {
        s_cnt = static_cast<uint32_t>(kTopK);
        s_thresh = s_buf[kTopK - 1];
      }
      __syncthreads();
    }
  }

  // Reduce n_fin & scaled_inf across the CTA
  uint32_t wnfin = th_nfin;
  uint32_t wsinf = th_sinf;
  for (int off = 16; off > 0; off >>= 1) {
    wnfin += __shfl_xor_sync(0xffffffffu, wnfin, off);
    wsinf |= __shfl_xor_sync(0xffffffffu, wsinf, off);
  }
  if (lane == 0) {
    s_wnfin[warp] = wnfin;
    s_wsinf[warp] = wsinf;
  }

  // Final sort of exact Top-128 candidates in s_buf[0..1023]
  const uint32_t final_cnt = s_cnt;
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int idx = tid + p * 256;
    if (static_cast<uint32_t>(idx) >= final_cnt) s_buf[idx] = 0ULL;
  }
  __syncthreads();
  block_bitonic_sort_desc_1024(s_buf, tid);

  // Coalesced write of exact Top-128 keys to out_shard[row]
  if (tid < kTopK) {
    out_shard[row].keys[tid] = s_buf[tid];
  }

  // Block-wide online softmax reduction (when is_temp != 0)
  if (is_temp != 0) {
    float wmax = th_max;
    for (int off = 16; off > 0; off >>= 1) {
      const float om = __shfl_xor_sync(0xffffffffu, wmax, off);
      if (om > wmax) wmax = om;
    }
    if (lane == 0) s_wmax[warp] = wmax;
    __syncthreads();
    if (tid == 0) {
      float bmax = -CUDART_INF_F;
      for (int w = 0; w < 8; ++w) {
        if (s_wmax[w] > bmax) bmax = s_wmax[w];
      }
      s_block_max = bmax;
    }
    __syncthreads();

    const float bmax = s_block_max;
    double my_sum = 0.0;
    if (th_sum > 0.0 && isfinite(bmax)) {
      const double diff = static_cast<double>(th_max) - static_cast<double>(bmax);
      if (diff > -745.2) my_sum = th_sum * ::exp(diff);
    }
    for (int off = 16; off > 0; off >>= 1) {
      my_sum += __shfl_xor_sync(0xffffffffu, my_sum, off);
    }
    if (lane == 0) s_wsum[warp] = my_sum;
    __syncthreads();
  }

  if (tid == 0) {
    uint32_t tot_nfin = 0u;
    uint32_t any_sinf = 0u;
    double tot_sum = 0.0;
    for (int w = 0; w < 8; ++w) {
      tot_nfin += s_wnfin[w];
      any_sinf |= s_wsinf[w];
      if (is_temp != 0) tot_sum += s_wsum[w];
    }
    out_shard[row].n_fin = tot_nfin;
    out_shard[row].count = (tot_nfin < static_cast<uint32_t>(kTopK)) ? tot_nfin : static_cast<uint32_t>(kTopK);
    out_shard[row].overflow = (tot_nfin > static_cast<uint32_t>(kTopK)) ? 1u : 0u;
    out_shard[row].scaled_inf = any_sinf;
    if (is_temp != 0) {
      out_shard[row].max_s = (tot_nfin > 0u) ? s_block_max : -CUDART_INF_F;
      out_shard[row].sum_exp = tot_sum;
    } else {
      out_shard[row].max_s = (tot_nfin > 0u) ? unpack_val_dev(s_buf[0]) : -CUDART_INF_F;
      out_shard[row].sum_exp = 0.0;
    }
  }
}

// ---- Stage 2: GPU-0 Merge + Exact top_k / top_p / min_p Cutoff + Direct Sample or Dist Export ----
__global__ void __launch_bounds__(kBlockThreads) k_merge_rows_sm70(
    const ShardRowTopK* __restrict__ p0,
    const ShardRowTopK* __restrict__ p1,
    const ShardRowTopK* __restrict__ p2,
    const ShardRowTopK* __restrict__ p3,
    int n_shards, uint32_t valid_row_mask,
    float temperature, float top_p, int top_k, float min_p, float relax_r,
    MergeSampleArgs sargs,
    MergedRowDist* __restrict__ out_dists,
    SampleOut* __restrict__ out_sample) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;

  if (((valid_row_mask >> row) & 1u) == 0u) {
    if (tid == 0) {
      if (out_dists != nullptr) {
        out_dists[row].count = 0;
        out_dists[row].top20_count = 0;
        out_dists[row].argmax_tok = -1;
        out_dists[row].fallback = 1u;
      }
      if (out_sample != nullptr) {
        out_sample->toks[row] = 0;
        out_sample->row_fb[row] = 0u;
      }
    }
    return;
  }

  __shared__ uint64_t s_keys[kMergeCap];
  __shared__ double s_ev[kMergeCap];
  __shared__ float s_meta_max[4];
  __shared__ double s_meta_sum[4];
  __shared__ uint32_t s_meta_nfin[4];
  __shared__ uint32_t s_meta_cnt[4];
  __shared__ uint32_t s_meta_ovf[4];
  __shared__ uint32_t s_meta_sinf[4];
  __shared__ uint64_t s_meta_tail[4];
  __shared__ float s_global_mx;
  __shared__ double s_global_sum;
  __shared__ int s_v_exact;
  __shared__ float s_delta_drop;
  __shared__ uint32_t s_total_nfin;
  __shared__ uint32_t s_any_ovf;
  __shared__ uint32_t s_any_sinf;
  __shared__ int s_keep_m;
  __shared__ int32_t s_best_tok;
  __shared__ uint8_t s_row_fb;
  __shared__ double s_ks;

  const ShardRowTopK* ptrs[4] = {p0, p1, p2, p3};
  if (tid < 4) {
    if (tid < n_shards && ptrs[tid] != nullptr) {
      const ShardRowTopK* sp = ptrs[tid] + row;
      const uint32_t cnt = sp->count;
      s_meta_max[tid] = sp->max_s;
      s_meta_sum[tid] = sp->sum_exp;
      s_meta_nfin[tid] = sp->n_fin;
      s_meta_cnt[tid] = cnt;
      s_meta_ovf[tid] = sp->overflow;
      s_meta_sinf[tid] = sp->scaled_inf;
      s_meta_tail[tid] = (cnt > 0u) ? sp->keys[cnt - 1u] : 0ULL;
    } else {
      s_meta_max[tid] = -CUDART_INF_F;
      s_meta_sum[tid] = 0.0;
      s_meta_nfin[tid] = 0u;
      s_meta_cnt[tid] = 0u;
      s_meta_ovf[tid] = 0u;
      s_meta_sinf[tid] = 0u;
      s_meta_tail[tid] = 0ULL;
    }
  }
  __syncthreads();

  if (tid == 0) {
    uint32_t tn = 0u;
    uint32_t ao = 0u;
    uint32_t as = 0u;
    for (int s = 0; s < n_shards; ++s) {
      tn += s_meta_nfin[s];
      ao |= s_meta_ovf[s];
      as |= s_meta_sinf[s];
    }
    s_total_nfin = tn;
    s_any_ovf = ao;
    s_any_sinf = as;
  }
  __syncthreads();

  if (s_total_nfin == 0u || s_any_sinf != 0u) {
    if (tid == 0) {
      if (out_dists != nullptr) {
        out_dists[row].count = 0;
        out_dists[row].top20_count = 0;
        out_dists[row].argmax_tok = -1;
        out_dists[row].fallback = 1u;
      }
      if (out_sample != nullptr) {
        out_sample->toks[row] = 0;
        out_sample->row_fb[row] = 1u;
      }
    }
    return;
  }

  // ---- Branch A: Greedy (temperature <= 0.0f) ----
  if (temperature <= 0.0f) {
    if (!(relax_r > 0.0f)) {
      if (tid == 0) {
        uint64_t best = 0ULL;
        for (int s = 0; s < n_shards; ++s) {
          if (s_meta_cnt[s] > 0u) {
            const uint64_t k0 = ptrs[s][row].keys[0];
            if (k0 > best) best = k0;
          }
        }
        const int32_t am = unpack_tok_dev(best);
        if (out_dists != nullptr) {
          out_dists[row].count = 1;
          out_dists[row].top20_count = 1;
          out_dists[row].top20_toks[0] = am;
          out_dists[row].top20_logits[0] = static_cast<double>(unpack_val_dev(best));
          out_dists[row].argmax_tok = am;
          out_dists[row].toks[0] = am;
          out_dists[row].probs[0] = 1.0;
          out_dists[row].fallback = 0u;
        }
        if (out_sample != nullptr) {
          out_sample->toks[row] = am;
          out_sample->row_fb[row] = 0u;
        }
      }
      return;
    }

    // Relaxed greedy: merge all shard top-128 keys -> exact global top-20!
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int idx = tid + p * 256;
      const int s = idx >> 7;
      const int k = idx & 127;
      s_keys[idx] = (s < n_shards && static_cast<uint32_t>(k) < s_meta_cnt[s]) ? ptrs[s][row].keys[k] : 0ULL;
    }
    __syncthreads();
    block_bitonic_sort_desc_512(s_keys, tid);

    if (tid == 0) {
      const int top_n = (s_total_nfin < 20u) ? static_cast<int>(s_total_nfin) : 20;
      const int32_t am = unpack_tok_dev(s_keys[0]);
      const double zmax = static_cast<double>(unpack_val_dev(s_keys[0]));
      if (out_dists != nullptr) {
        out_dists[row].count = 1;
        out_dists[row].top20_count = top_n;
        out_dists[row].argmax_tok = am;
        out_dists[row].toks[0] = am;
        out_dists[row].probs[0] = 1.0;
        for (int k = 0; k < top_n; ++k) {
          out_dists[row].top20_toks[k] = unpack_tok_dev(s_keys[k]);
          out_dists[row].top20_logits[k] = static_cast<double>(unpack_val_dev(s_keys[k]));
        }
        out_dists[row].fallback = 0u;
      }
      if (out_sample != nullptr) {
        int32_t picked = am;
        const int n_ch = static_cast<int>(sargs.relax_children.n_child[row]);
        bool exact_hit = false;
        for (int c = 0; c < n_ch && c < Config::kMaxSpecWindow; ++c) {
          if (sargs.relax_children.child[row][c] == am) {
            exact_hit = true;
            break;
          }
        }
        if (!exact_hit && !(am <= sargs.special_lo || am >= sargs.special_hi)) {
          const double r_min = (sargs.mtp3_runner_up != 0) ? (0.65 * static_cast<double>(relax_r))
                                                           : static_cast<double>(relax_r);
          for (int c = 0; c < n_ch && c < Config::kMaxSpecWindow; ++c) {
            const int32_t tk = sargs.relax_children.child[row][c];
            if (tk <= sargs.special_lo || tk >= sargs.special_hi) continue;
            bool accepted = false;
            for (int r = 0; r < top_n; ++r) {
              if (unpack_tok_dev(s_keys[r]) == tk) {
                const double zt = static_cast<double>(unpack_val_dev(s_keys[r]));
                const double rel = ::exp(zt - zmax);
                if ((rel >= static_cast<double>(relax_r) && r < 20) ||
                    (sargs.mtp3_runner_up != 0 && r == 1 && rel >= r_min)) {
                  picked = tk;
                  accepted = true;
                }
                break;
              }
            }
            if (accepted) break;
          }
        }
        out_sample->toks[row] = picked;
        out_sample->row_fb[row] = 0u;
      }
    }
    return;
  }

  // ---- Branch B: Stochastic Sampling (temperature > 0.0f) ----
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int idx = tid + p * 256;
    const int s = idx >> 7;
    const int k = idx & 127;
    s_keys[idx] = (s < n_shards && static_cast<uint32_t>(k) < s_meta_cnt[s]) ? ptrs[s][row].keys[k] : 0ULL;
  }
  __syncthreads();
  block_bitonic_sort_desc_512(s_keys, tid);

  if (tid == 0) {
    float gmx = -CUDART_INF_F;
    int mtot = 0;
    uint64_t dbound = 0ULL;
    for (int s = 0; s < n_shards; ++s) {
      mtot += static_cast<int>(s_meta_cnt[s]);
      if (s_meta_nfin[s] > 0u && s_meta_max[s] > gmx) gmx = s_meta_max[s];
      if (s_meta_ovf[s] != 0u && s_meta_tail[s] > dbound) dbound = s_meta_tail[s];
    }
    double gsum = 0.0;
    for (int s = 0; s < n_shards; ++s) {
      if (s_meta_nfin[s] > 0u && s_meta_sum[s] > 0.0) {
        const double diff = static_cast<double>(s_meta_max[s]) - static_cast<double>(gmx);
        if (diff > -745.2) gsum += s_meta_sum[s] * ::exp(diff);
      }
    }
    int ve = mtot;
    float ddrop = -CUDART_INF_F;
    if (dbound != 0ULL) {
      ddrop = __fsub_rn(unpack_val_dev(dbound), gmx);
      if (ddrop == 0.0f) ddrop = 0.0f;
      int k = 0;
      while (k < mtot && s_keys[k] >= dbound) ++k;
      ve = k;
    }
    s_global_mx = gmx;
    s_global_sum = gsum;
    s_v_exact = ve;
    s_delta_drop = ddrop;
  }
  __syncthreads();

  if (!isfinite(s_global_mx) || !(s_global_sum > 0.0) || s_v_exact <= 0) {
    if (tid == 0) {
      if (out_dists != nullptr) {
        out_dists[row].count = 0;
        out_dists[row].fallback = 1u;
      }
      if (out_sample != nullptr) {
        out_sample->toks[row] = 0;
        out_sample->row_fb[row] = 1u;
      }
    }
    return;
  }

  // Repack exact prefix [0..s_v_exact) with float32 delta = fl(s - global_mx) so ties match spec::truncate_softmax exactly.
  const float gmx = s_global_mx;
  const int ve = s_v_exact;
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int idx = tid + p * 256;
    if (idx < ve) {
      const uint64_t kv = s_keys[idx];
      float delta = __fsub_rn(unpack_val_dev(kv), gmx);
      if (delta == 0.0f) delta = 0.0f;
      s_keys[idx] = pack_key_dev(delta, unpack_tok_dev(kv));
    } else {
      s_keys[idx] = 0ULL;
    }
  }
  __syncthreads();
  block_bitonic_sort_desc_512(s_keys, tid);

  // Compute exact double exp(delta) in parallel
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int idx = tid + p * 256;
    if (idx < ve) {
      const float d = unpack_val_dev(s_keys[idx]);
      s_ev[idx] = (d < -745.2f) ? 0.0 : ::exp(static_cast<double>(d));
    } else {
      s_ev[idx] = 0.0;
    }
  }
  __syncthreads();

  // Thread 0 applies exact top_k -> top_p -> min_p with zero-approximation exactness guard.
  if (tid == 0) {
    uint8_t fb = 0u;
    int keep_n = 0;
    const bool any_ovf = (s_any_ovf != 0u);
    const float ddrop = s_delta_drop;

    if (top_k > 0) {
      const int k_eff = (static_cast<uint32_t>(top_k) < s_total_nfin) ? top_k : static_cast<int>(s_total_nfin);
      if (any_ovf && (k_eff > ve || (k_eff == ve && unpack_val_dev(s_keys[k_eff - 1]) <= ddrop))) {
        fb = 1u;
      } else if (top_p < 1.0f) {
        double s_k = 0.0;
        for (int j = 0; j < k_eff; ++j) s_k += s_ev[j];
        const double thr = static_cast<double>(top_p) * s_k;
        double cum = 0.0;
        for (int j = 0; j < k_eff; ++j) {
          cum += s_ev[j];
          keep_n = j + 1;
          if (cum >= thr) break;
        }
      } else {
        keep_n = k_eff;
      }
    } else if (top_p < 1.0f) {
      const double thr = static_cast<double>(top_p) * s_global_sum;
      double cum = 0.0;
      bool reached = false;
      for (int j = 0; j < ve; ++j) {
        cum += s_ev[j];
        keep_n = j + 1;
        if (cum >= thr) {
          reached = true;
          break;
        }
      }
      if (any_ovf && (!reached || unpack_val_dev(s_keys[keep_n - 1]) <= ddrop)) {
        fb = 1u;
      }
    } else {
      // top_k <= 0 and top_p >= 1.0f
      if (min_p > 0.0f) {
        const double min_thr = static_cast<double>(min_p) * s_ev[0];
        const double drop_ev = (ddrop < -745.2f) ? 0.0 : ::exp(static_cast<double>(ddrop));
        if (any_ovf && drop_ev >= min_thr) {
          fb = 1u;
        } else {
          keep_n = ve;
        }
      } else {
        if (any_ovf) {
          fb = 1u;
        } else {
          keep_n = ve;
        }
      }
    }

    s_row_fb = fb;
    s_best_tok = unpack_tok_dev(s_keys[0]);

    if (fb == 0u) {
      const double min_thr = (min_p > 0.0f) ? (static_cast<double>(min_p) * s_ev[0]) : 0.0;
      int keep_m = 0;
      for (int j = 0; j < keep_n; ++j) {
        if (min_p > 0.0f && s_ev[j] < min_thr) continue;
        const uint32_t tk = static_cast<uint32_t>(unpack_tok_dev(s_keys[j]));
        s_keys[keep_m++] = (static_cast<uint64_t>(tk) << 32) | static_cast<uint64_t>(static_cast<uint32_t>(j));
      }
      s_keep_m = keep_m;
    } else {
      s_keep_m = 0;
    }
  }
  __syncthreads();

  if (s_row_fb != 0u) {
    if (tid == 0) {
      if (out_dists != nullptr) {
        out_dists[row].count = 0;
        out_dists[row].fallback = 1u;
      }
      if (out_sample != nullptr) {
        out_sample->toks[row] = 0;
        out_sample->row_fb[row] = 1u;
      }
    }
    return;
  }

  // Pad unused slots and sort surviving tokens in STRICTLY ASCENDING token-ID order
  const int keep_m = s_keep_m;
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int idx = tid + p * 256;
    if (idx >= keep_m) s_keys[idx] = 0xffffffffffffffffULL;
  }
  __syncthreads();
  block_bitonic_sort_asc_512(s_keys, tid);

  if (tid == 0) {
    double ks = 0.0;
    for (int i = 0; i < keep_m; ++i) {
      ks += s_ev[static_cast<int>(s_keys[i] & 0xffffffffu)];
    }
    s_ks = ks;
  }
  __syncthreads();

  const double ks = s_ks;
  if (out_dists != nullptr) {
    if (!(ks > 0.0) || keep_m <= 0) {
      if (tid == 0) {
        out_dists[row].count = 1;
        out_dists[row].toks[0] = s_best_tok;
        out_dists[row].probs[0] = 1.0;
        out_dists[row].argmax_tok = s_best_tok;
        out_dists[row].fallback = 0u;
      }
    } else {
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int i = tid + p * 256;
        if (i < keep_m) {
          const uint64_t kv = s_keys[i];
          out_dists[row].toks[i] = static_cast<int32_t>(kv >> 32);
          out_dists[row].probs[i] = s_ev[static_cast<int>(kv & 0xffffffffu)] / ks;
        }
      }
      if (tid == 0) {
        out_dists[row].count = keep_m;
        out_dists[row].argmax_tok = s_best_tok;
        out_dists[row].fallback = 0u;
      }
    }
  }

  if (out_sample != nullptr && tid == 0) {
    int32_t picked = s_best_tok;
    if (ks > 0.0 && keep_m > 0) {
      const int pos_i = sargs.start_pos + ((sargs.is_tree != 0) ? static_cast<int>(sargs.tree_depth[row]) : row);
      const double u = vx::spec::uniform(sargs.base_seed, pos_i, row, 0, vx::spec::Draw::Plain);
      double cum = 0.0;
      int32_t last_pos = static_cast<int32_t>(s_keys[keep_m - 1] >> 32);
      bool found = false;
      for (int i = 0; i < keep_m; ++i) {
        const uint64_t kv = s_keys[i];
        const int32_t ti = static_cast<int32_t>(kv >> 32);
        const double pi = s_ev[static_cast<int>(kv & 0xffffffffu)] / ks;
        if (pi > 0.0) last_pos = ti;
        cum += pi;
        if (u < cum) {
          picked = ti;
          found = true;
          break;
        }
      }
      if (!found) picked = last_pos;
    }
    out_sample->toks[row] = picked;
    out_sample->row_fb[row] = 0u;
  }
}

// ---- Stage 3 (Verify Mode): Exact spec::verify_tree / spec::verify_relaxed Walk on GPU 0 ----
__device__ __forceinline__ double lookup_dist_prob_dev(const MergedRowDist& row, int32_t tk) {
  int lo = 0;
  int hi = row.count;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (row.toks[mid] < tk) lo = mid + 1;
    else hi = mid;
  }
  return (lo < row.count && row.toks[lo] == tk) ? row.probs[lo] : 0.0;
}

__global__ void k_verify_walk_sm70(const MergedRowDist* __restrict__ dists, int n_eval,
                                   WalkTreeArgs wargs, VerifyWalkOut* __restrict__ out) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;

  int v = 0;
  int n_acc = 0;
  int relaxed_cnt = 0;

  while (v >= 0 && v < n_eval && n_acc < kMaxRows) {
    const MergedRowDist& row = dists[v];
    if (row.fallback != 0u || row.count <= 0) {
      // Pillar 3: Preserve already-verified prefix [0..n_acc-1] and report exact visited fallback_node v
      // so caller D2Hs ONLY row v (517 KB) instead of the entire speculative tree (8.27 MB)!
      out->n_acc = n_acc;
      out->relaxed_cnt = relaxed_cnt;
      out->fallback_node = v;
      out->need_fallback = 1u;
      return;
    }

    out->acc_nodes[n_acc] = static_cast<int8_t>(v);
    const int n_ch = static_cast<int>(wargs.node_n_child[v]);

    if (wargs.is_greedy != 0) {
      const int32_t am = row.argmax_tok;
      int accepted_child = -1;
      for (int j = 0; j < n_ch && j < kMaxRows; ++j) {
        const int c = static_cast<int>(wargs.node_child[v][j]);
        if (c > 0 && c < n_eval && wargs.node_tok[c] == am) {
          accepted_child = c;
          break;
        }
      }
      if (accepted_child < 0 && wargs.relax_r > 0.0f &&
          !(am <= wargs.special_lo || am >= wargs.special_hi)) {
        const double zmax = row.top20_logits[0];
        const double r_min = (wargs.mtp3_runner_up != 0) ? (0.65 * static_cast<double>(wargs.relax_r))
                                                         : static_cast<double>(wargs.relax_r);
        for (int j = 0; j < n_ch && j < kMaxRows; ++j) {
          const int c = static_cast<int>(wargs.node_child[v][j]);
          if (c <= 0 || c >= n_eval) continue;
          const int32_t tk = wargs.node_tok[c];
          if (tk <= wargs.special_lo || tk >= wargs.special_hi) continue;
          const int top_n = row.top20_count;
          for (int rank = 0; rank < top_n; ++rank) {
            if (row.top20_toks[rank] == tk) {
              const double rel = ::exp(row.top20_logits[rank] - zmax);
              if ((rel >= static_cast<double>(wargs.relax_r) && rank < 20) ||
                  (wargs.mtp3_runner_up != 0 && rank == 1 && rel >= r_min)) {
                accepted_child = c;
                ++relaxed_cnt;
              }
              break;
            }
          }
          if (accepted_child >= 0) break;
        }
      }

      if (accepted_child >= 0) {
        out->accepted[n_acc++] = wargs.node_tok[accepted_child];
        v = accepted_child;
        continue;
      }
      out->accepted[n_acc++] = am;
      break;
    } else {
      // Exact lossless spec::verify_tree (Deterministic Rule-3 + Philox4x32-10)
      const int32_t pos = wargs.root_pos + static_cast<int32_t>(wargs.node_depth[v]) + 1;
      int accepted_child = -1;
      int tries = 0;
      int32_t excl[kMaxRows];
      int n_excl = 0;
      double rem_mass = 1.0;

      for (int j = 0; j < n_ch && j < kMaxRows; ++j) {
        const int c = static_cast<int>(wargs.node_child[v][j]);
        if (c <= 0 || c >= n_eval) continue;
        const int32_t tk = wargs.node_tok[c];
        double p_tk = lookup_dist_prob_dev(row, tk);
        for (int e = 0; e < n_excl; ++e) {
          if (excl[e] == tk) {
            p_tk = 0.0;
            break;
          }
        }
        const double a = (rem_mass > 0.0) ? (p_tk / rem_mass) : 0.0;
        const bool ok = (a >= 1.0) ? true
                                   : ((a <= 0.0) ? false
                                                 : (vx::spec::uniform(wargs.base_seed, pos, v, j,
                                                                      vx::spec::Draw::Accept) < a));
        if (ok) {
          accepted_child = c;
          break;
        }
        ++tries;
        if (n_excl < kMaxRows) excl[n_excl++] = tk;
        double s_rem = 0.0;
        for (int i = 0; i < row.count; ++i) {
          const int32_t ti = row.toks[i];
          bool is_ex = false;
          for (int e = 0; e < n_excl; ++e) {
            if (excl[e] == ti) {
              is_ex = true;
              break;
            }
          }
          if (!is_ex) s_rem += row.probs[i];
        }
        if (!(s_rem > 0.0)) {
          out->n_acc = n_acc;
          out->relaxed_cnt = relaxed_cnt;
          out->fallback_node = v;
          out->need_fallback = 1u;
          return;
        }
        rem_mass = s_rem;
      }

      if (accepted_child >= 0) {
        out->accepted[n_acc++] = wargs.node_tok[accepted_child];
        v = accepted_child;
        continue;
      }

      const double u = vx::spec::uniform(wargs.base_seed, pos, v, tries, vx::spec::Draw::Residual);
      double cum = 0.0;
      int32_t picked = -1;
      int32_t last_pos_tok = row.toks[row.count - 1];
      for (int i = 0; i < row.count; ++i) {
        const int32_t ti = row.toks[i];
        bool is_ex = false;
        for (int e = 0; e < n_excl; ++e) {
          if (excl[e] == ti) {
            is_ex = true;
            break;
          }
        }
        if (is_ex) continue;
        const double pi = row.probs[i] / rem_mass;
        if (pi > 0.0) last_pos_tok = ti;
        cum += pi;
        if (u < cum) {
          picked = ti;
          break;
        }
      }
      if (picked < 0) picked = last_pos_tok;
      out->accepted[n_acc++] = picked;
      break;
    }
  }

  out->n_acc = n_acc;
  out->relaxed_cnt = relaxed_cnt;
  out->fallback_node = -1;
  out->need_fallback = 0u;
}

// ====================================================================================================
// Pure-Temperature (T > 0, top_k <= 0, top_p >= 1, min_p <= 0) 100% Zero-Approximation Full-Vocab Path
//   Stage 1: k_shard_pure_temp_sm70       — 1-pass FP64 online softmax + O(1) child draft logit gather (~12-15 us)
//   Stage 2: k_pure_temp_walk_sm70        — exact Rule-3 Deterministic Philox walk + bracketing shard r* (~2 us)
//            k_pure_temp_sample_plan_sm70 — per-row Philox Plain draw + bracketing shard r* (sample_* API)
//   Stage 3: k_full_vocab_cdf_draw_*_sm70 — 256-thread FP64 ascending-ID prefix-sum CDF on winning shard r* (~10-15 us)
// ====================================================================================================
__global__ void __launch_bounds__(kBlockThreads) k_shard_pure_temp_sm70(
    const float* __restrict__ d_logits, int v_loc, int g_base, int vocab,
    float inv_t, ShardMaskArgs mask_args, ShardPenArgs pen_args,
    ChildTokMeta ch_meta, int gather_children,
    ShardPureTempRow* __restrict__ out_pure) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  if (((mask_args.valid_row_mask >> row) & 1u) == 0u) {
    if (tid < kMaxRows) out_pure[row].child_s[tid] = -CUDART_INF_F;
    if (tid == 0) {
      out_pure[row].sum_exp = 0.0;
      out_pure[row].max_s = -CUDART_INF_F;
      out_pure[row].n_fin = 0u;
      out_pure[row].scaled_inf = 0u;
      out_pure[row].pad = 0u;
    }
    return;
  }

  __shared__ int32_t s_pen_tok[kPenHashCap];
  __shared__ uint16_t s_pen_cnt[kPenHashCap];
  __shared__ int s_has_local_pen;
  __shared__ float s_wmax[8];
  __shared__ double s_wsum[8];
  __shared__ uint32_t s_wnfin[8];
  __shared__ uint32_t s_wsinf[8];
  __shared__ float s_block_max;

  const bool do_pen =
      (build_pen_table_dev(row, tid, g_base, v_loc, vocab, pen_args, s_pen_tok, s_pen_cnt, s_has_local_pen) > 0);
  const float* row_logits = d_logits + static_cast<size_t>(row) * static_cast<size_t>(v_loc);
  const uint32_t* gram_row =
      (mask_args.d_gram_masks != nullptr && ((mask_args.gram_row_mask >> row) & 1u) != 0u)
          ? (mask_args.d_gram_masks + static_cast<size_t>(row) * static_cast<size_t>(mask_args.mask_words))
          : nullptr;

  // O(1) direct gather of transformed child draft logits owned by this shard (zero checks in main loop!).
  if (tid < kMaxRows) {
    float cs = -CUDART_INF_F;
    if (gather_children != 0 && tid < static_cast<int>(ch_meta.n_child[row])) {
      const int32_t tk = ch_meta.tok[row][tid];
      if (tk >= g_base && tk < g_base + v_loc && tk < vocab) {
        const int loc = tk - g_base;
        const float z = apply_masks_and_pen_dev(row_logits[loc], loc, tk, mask_args, gram_row,
                                                pen_args, do_pen, s_pen_tok, s_pen_cnt);
        if (isfinite(z)) {
          const float s = __fmul_rn(z, inv_t);
          if (isfinite(s)) cs = s;
        }
      }
    }
    out_pure[row].child_s[tid] = cs;
  }

  float th_max = -CUDART_INF_F;
  double th_sum = 0.0;
  uint32_t th_nfin = 0u;
  uint32_t th_sinf = 0u;

  const int n_tiles = (v_loc + kBlockThreads - 1) / kBlockThreads;
  for (int tile = 0; tile < n_tiles; ++tile) {
    const int loc = tile * kBlockThreads + tid;
    const int gid = g_base + loc;
    if (loc < v_loc && gid < vocab) {
      const float z = apply_masks_and_pen_dev(row_logits[loc], loc, gid, mask_args, gram_row,
                                              pen_args, do_pen, s_pen_tok, s_pen_cnt);
      if (isfinite(z)) {
        ++th_nfin;
        const float s = __fmul_rn(z, inv_t);
        if (!isfinite(s)) {
          th_sinf = 1u;
        } else if (s > th_max) {
          if (th_sum > 0.0) {
            const double diff = static_cast<double>(th_max) - static_cast<double>(s);
            th_sum = (diff < -745.2) ? 0.0 : (th_sum * ::exp(diff));
          }
          th_max = s;
          th_sum += 1.0;
        } else {
          const double diff = static_cast<double>(s) - static_cast<double>(th_max);
          if (diff > -55.0) {
            th_sum += ::exp(diff);
          }
        }
      }
    }
  }

  // Block-wide reduction of n_fin, scaled_inf, max_s, and rescaled FP64 sum_exp
  uint32_t wnfin = th_nfin;
  uint32_t wsinf = th_sinf;
  float wmax = th_max;
  for (int off = 16; off > 0; off >>= 1) {
    wnfin += __shfl_xor_sync(0xffffffffu, wnfin, off);
    wsinf |= __shfl_xor_sync(0xffffffffu, wsinf, off);
    const float om = __shfl_xor_sync(0xffffffffu, wmax, off);
    if (om > wmax) wmax = om;
  }
  if (lane == 0) {
    s_wnfin[warp] = wnfin;
    s_wsinf[warp] = wsinf;
    s_wmax[warp] = wmax;
  }
  __syncthreads();

  if (tid == 0) {
    float bmax = -CUDART_INF_F;
    for (int w = 0; w < 8; ++w) {
      if (s_wmax[w] > bmax) bmax = s_wmax[w];
    }
    s_block_max = bmax;
  }
  __syncthreads();

  const float bmax = s_block_max;
  double my_sum = 0.0;
  if (th_sum > 0.0 && isfinite(bmax)) {
    const double diff = static_cast<double>(th_max) - static_cast<double>(bmax);
    if (diff > -745.2) my_sum = th_sum * ::exp(diff);
  }
  for (int off = 16; off > 0; off >>= 1) {
    my_sum += __shfl_xor_sync(0xffffffffu, my_sum, off);
  }
  if (lane == 0) s_wsum[warp] = my_sum;
  __syncthreads();

  if (tid == 0) {
    uint32_t tot_nfin = 0u;
    uint32_t any_sinf = 0u;
    double tot_sum = 0.0;
    for (int w = 0; w < 8; ++w) {
      tot_nfin += s_wnfin[w];
      any_sinf |= s_wsinf[w];
      tot_sum += s_wsum[w];
    }
    out_pure[row].n_fin = tot_nfin;
    out_pure[row].scaled_inf = any_sinf;
    out_pure[row].max_s = (tot_nfin > 0u) ? bmax : -CUDART_INF_F;
    out_pure[row].sum_exp = tot_sum;
    out_pure[row].pad = 0u;
  }
}

__device__ __forceinline__ bool compute_pure_shard_sums_dev(
    const ShardPureTempRow* const ptrs[4], int n_shards, int row,
    float& out_global_mx, double out_shard_sum[4], double& out_Z) {
  float gmx = -CUDART_INF_F;
  uint32_t tot_nfin = 0u;
  uint32_t any_sinf = 0u;
  for (int r = 0; r < n_shards; ++r) {
    const ShardPureTempRow& sp = ptrs[r][row];
    tot_nfin += sp.n_fin;
    any_sinf |= sp.scaled_inf;
    if (sp.n_fin > 0u && sp.max_s > gmx) gmx = sp.max_s;
  }
  if (tot_nfin == 0u || any_sinf != 0u || !isfinite(gmx)) {
    out_global_mx = -CUDART_INF_F;
    out_Z = 0.0;
    return false;
  }
  double Z = 0.0;
  for (int r = 0; r < n_shards; ++r) {
    const ShardPureTempRow& sp = ptrs[r][row];
    double sr = 0.0;
    if (sp.n_fin > 0u && sp.sum_exp > 0.0) {
      const double diff = static_cast<double>(sp.max_s) - static_cast<double>(gmx);
      if (diff > -745.2) sr = sp.sum_exp * ::exp(diff);
    }
    out_shard_sum[r] = sr;
    Z += sr;
  }
  for (int r = n_shards; r < 4; ++r) out_shard_sum[r] = 0.0;
  out_global_mx = gmx;
  out_Z = Z;
  return (Z > 0.0);
}

__device__ __forceinline__ bool select_bracketing_shard_dev(
    const double shard_sum[4], int n_shards, double target,
    int32_t& out_win_shard, double& out_rem_target, uint8_t& out_is_last_pos) {
  int win_shard = -1;
  double rem_target = target;
  int last_pos_shard = -1;
  double cum_s = 0.0;
  for (int r = 0; r < n_shards; ++r) {
    if (shard_sum[r] > 0.0) {
      last_pos_shard = r;
      if (win_shard < 0 && target < cum_s + shard_sum[r]) {
        win_shard = r;
        rem_target = target - cum_s;
      }
      cum_s += shard_sum[r];
    }
  }
  if (last_pos_shard < 0) return false;
  if (win_shard < 0) {
    win_shard = last_pos_shard;
    rem_target = shard_sum[win_shard];
  }
  if (rem_target < 0.0) rem_target = 0.0;
  out_win_shard = win_shard;
  out_rem_target = rem_target;
  out_is_last_pos = (win_shard == last_pos_shard) ? 1u : 0u;
  return true;
}

__global__ void k_pure_temp_walk_sm70(
    const ShardPureTempRow* __restrict__ p0,
    const ShardPureTempRow* __restrict__ p1,
    const ShardPureTempRow* __restrict__ p2,
    const ShardPureTempRow* __restrict__ p3,
    int n_shards, int n_eval, int v_loc, int vocab,
    WalkTreeArgs wargs,
    VerifyWalkOut* __restrict__ out_walk,
    PureTempCdfPlan* __restrict__ out_plan) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;

  const ShardPureTempRow* ptrs[4] = {p0, p1, p2, p3};
  int v = 0;
  int n_acc = 0;

  while (v >= 0 && v < n_eval && n_acc < kMaxRows) {
    float gmx = -CUDART_INF_F;
    double shard_sum_rem[4] = {0.0, 0.0, 0.0, 0.0};
    double Z_rem = 0.0;
    if (!compute_pure_shard_sums_dev(ptrs, n_shards, v, gmx, shard_sum_rem, Z_rem)) {
      out_walk->n_acc = n_acc;
      out_walk->relaxed_cnt = 0;
      out_walk->fallback_node = v;
      out_walk->need_fallback = 1u;
      out_plan->need_fallback = 1u;
      return;
    }

    const int n_ch = static_cast<int>(wargs.node_n_child[v]);
    const int32_t pos = wargs.root_pos + static_cast<int32_t>(wargs.node_depth[v]) + 1;
    int accepted_child = -1;
    int tries = 0;
    int32_t excl[kMaxRows];
    int n_excl = 0;

    for (int j = 0; j < n_ch && j < kMaxRows; ++j) {
      const int c = static_cast<int>(wargs.node_child[v][j]);
      if (c <= 0 || c >= n_eval) continue;
      const int32_t tk = wargs.node_tok[c];
      bool already_excl = false;
      for (int e = 0; e < n_excl; ++e) {
        if (excl[e] == tk) {
          already_excl = true;
          break;
        }
      }
      int owner = 0;
      double e_tk = 0.0;
      if (!already_excl && tk >= 0 && tk < vocab) {
        owner = (n_shards == 1) ? 0 : (tk / v_loc);
        if (owner >= 0 && owner < n_shards) {
          const float s_tk = ptrs[owner][v].child_s[j];
          if (isfinite(s_tk)) {
            const double delta = static_cast<double>(s_tk) - static_cast<double>(gmx);
            e_tk = (delta < -745.2) ? 0.0 : ::exp(delta);
          }
        }
      }

      const double a = (Z_rem > 0.0) ? (e_tk / Z_rem) : 0.0;
      const bool ok = (a >= 1.0) ? true
                                 : ((a <= 0.0) ? false
                                               : (vx::spec::uniform(wargs.base_seed, pos, v, j,
                                                                    vx::spec::Draw::Accept) < a));
      if (ok) {
        accepted_child = c;
        break;
      }

      ++tries;
      if (n_excl < kMaxRows) excl[n_excl++] = tk;
      if (e_tk > 0.0 && owner >= 0 && owner < n_shards) {
        const double rem_o = shard_sum_rem[owner] - e_tk;
        shard_sum_rem[owner] = (rem_o > 0.0) ? rem_o : 0.0;
        double new_Z = 0.0;
        for (int r = 0; r < n_shards; ++r) new_Z += shard_sum_rem[r];
        Z_rem = new_Z;
      }
      if (!(Z_rem > 0.0)) {
        out_walk->n_acc = n_acc;
        out_walk->relaxed_cnt = 0;
        out_walk->fallback_node = v;
        out_walk->need_fallback = 1u;
        out_plan->need_fallback = 1u;
        return;
      }
    }

    out_walk->acc_nodes[n_acc] = static_cast<int8_t>(v);
    if (accepted_child >= 0) {
      out_walk->accepted[n_acc++] = wargs.node_tok[accepted_child];
      v = accepted_child;
      continue;
    }

    // Reached final node (leaf or rejection): plan exact full-vocab CDF draw on the single winning shard r*.
    const double u_res = vx::spec::uniform(wargs.base_seed, pos, v, tries, vx::spec::Draw::Residual);
    const double target = u_res * Z_rem;
    int32_t win_shard = 0;
    double rem_target = 0.0;
    uint8_t is_last_pos = 0u;
    if (!select_bracketing_shard_dev(shard_sum_rem, n_shards, target, win_shard, rem_target, is_last_pos)) {
      out_walk->n_acc = n_acc;
      out_walk->relaxed_cnt = 0;
      out_walk->fallback_node = v;
      out_walk->need_fallback = 1u;
      out_plan->need_fallback = 1u;
      return;
    }

    out_walk->accepted[n_acc] = 0;  // filled by Stage 3 (k_full_vocab_cdf_draw_*)
    out_walk->n_acc = n_acc + 1;
    out_walk->relaxed_cnt = 0;
    out_walk->fallback_node = -1;
    out_walk->need_fallback = 0u;

    out_plan->rem_target = rem_target;
    out_plan->global_mx = gmx;
    out_plan->row = v;
    out_plan->win_shard = win_shard;
    out_plan->bonus_slot = n_acc;
    out_plan->n_excl = n_excl;
    for (int e = 0; e < n_excl; ++e) out_plan->excl[e] = excl[e];
    out_plan->is_last_pos_shard = is_last_pos;
    out_plan->need_fallback = 0u;
    return;
  }

  out_walk->n_acc = 0;
  out_walk->relaxed_cnt = 0;
  out_walk->fallback_node = -1;
  out_walk->need_fallback = 1u;
  out_plan->need_fallback = 1u;
}

__global__ void k_pure_temp_sample_plan_sm70(
    const ShardPureTempRow* __restrict__ p0,
    const ShardPureTempRow* __restrict__ p1,
    const ShardPureTempRow* __restrict__ p2,
    const ShardPureTempRow* __restrict__ p3,
    int n_shards, MergeSampleArgs sargs,
    PureTempCdfPlan* __restrict__ out_plans) {
  const int row = blockIdx.x;
  if (threadIdx.x != 0) return;

  const ShardPureTempRow* ptrs[4] = {p0, p1, p2, p3};
  PureTempCdfPlan& pl = out_plans[row];
  float gmx = -CUDART_INF_F;
  double shard_sum[4] = {0.0, 0.0, 0.0, 0.0};
  double Z = 0.0;
  if (!compute_pure_shard_sums_dev(ptrs, n_shards, row, gmx, shard_sum, Z)) {
    pl.need_fallback = 1u;
    return;
  }

  const int pos_i = sargs.start_pos + ((sargs.is_tree != 0) ? static_cast<int>(sargs.tree_depth[row]) : row);
  const double u = vx::spec::uniform(sargs.base_seed, pos_i, row, 0, vx::spec::Draw::Plain);
  const double target = u * Z;
  int32_t win_shard = 0;
  double rem_target = 0.0;
  uint8_t is_last_pos = 0u;
  if (!select_bracketing_shard_dev(shard_sum, n_shards, target, win_shard, rem_target, is_last_pos)) {
    pl.need_fallback = 1u;
    return;
  }

  pl.rem_target = rem_target;
  pl.global_mx = gmx;
  pl.row = row;
  pl.win_shard = win_shard;
  pl.bonus_slot = row;
  pl.n_excl = 0;
  pl.is_last_pos_shard = is_last_pos;
  pl.need_fallback = 0u;
}

// 256-thread ascending-token-ID FP64 block prefix-sum CDF draw over a single shard row [g_base .. g_base + v_loc).
__device__ __forceinline__ void cdf_scan_shard_row_dev(
    const float* __restrict__ shard_logits, int v_loc, int g_base, int vocab, float inv_t,
    const ShardMaskArgs& mask_args, const ShardPenArgs& pen_args, const PureTempCdfPlan& plan,
    int32_t& out_tok, uint8_t& out_fb) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int row = plan.row;

  __shared__ int32_t s_pen_tok[kPenHashCap];
  __shared__ uint16_t s_pen_cnt[kPenHashCap];
  __shared__ int s_has_local_pen;
  __shared__ double s_wsum[8];
  __shared__ double s_wbase[8];
  __shared__ double s_tile_sum;
  __shared__ int s_whit[8];
  __shared__ int s_wlast[8];
  __shared__ int32_t s_found_tok;
  __shared__ int32_t s_last_pos_tok;

  if (tid == 0) {
    s_found_tok = -1;
    s_last_pos_tok = -1;
  }

  const bool do_pen =
      (build_pen_table_dev(row, tid, g_base, v_loc, vocab, pen_args, s_pen_tok, s_pen_cnt, s_has_local_pen) > 0);
  const float* row_logits = shard_logits + static_cast<size_t>(row) * static_cast<size_t>(v_loc);
  const uint32_t* gram_row =
      (mask_args.d_gram_masks != nullptr && ((mask_args.gram_row_mask >> row) & 1u) != 0u)
          ? (mask_args.d_gram_masks + static_cast<size_t>(row) * static_cast<size_t>(mask_args.mask_words))
          : nullptr;

  double running_prefix = 0.0;
  const float gmx = plan.global_mx;
  const double rem_target = plan.rem_target;
  const int n_excl = plan.n_excl;
  const int n_tiles = (v_loc + kBlockThreads - 1) / kBlockThreads;

  for (int tile = 0; tile < n_tiles; ++tile) {
    const int loc = tile * kBlockThreads + tid;
    const int gid = g_base + loc;
    double ev = 0.0;

    if (loc < v_loc && gid < vocab) {
      bool is_ex = false;
      for (int e = 0; e < n_excl; ++e) {
        if (plan.excl[e] == gid) {
          is_ex = true;
          break;
        }
      }
      if (!is_ex) {
        const float z = apply_masks_and_pen_dev(row_logits[loc], loc, gid, mask_args, gram_row,
                                                pen_args, do_pen, s_pen_tok, s_pen_cnt);
        if (isfinite(z)) {
          const float s = __fmul_rn(z, inv_t);
          if (isfinite(s)) {
            const double delta = static_cast<double>(s) - static_cast<double>(gmx);
            ev = (delta < -745.2) ? 0.0 : ::exp(delta);
          }
        }
      }
    }

    // Track highest positive-mass token in this tile (for rounding boundary fallback on last positive shard)
    const uint32_t pos_mask = __ballot_sync(0xffffffffu, ev > 0.0);
    if (lane == 0) {
      s_wlast[warp] = (pos_mask != 0u) ? ((warp << 5) + (31 - __clz(static_cast<int>(pos_mask)))) : -1;
    }

    // Warp inclusive prefix sum in FP64
    double wscan = ev;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const double prev = __shfl_up_sync(0xffffffffu, wscan, static_cast<unsigned>(off));
      if (lane >= off) wscan += prev;
    }
    if (lane == 31) s_wsum[warp] = wscan;
    __syncthreads();

    if (tid == 0) {
      double acc = 0.0;
      for (int w = 0; w < 8; ++w) {
        s_wbase[w] = acc;
        acc += s_wsum[w];
      }
      s_tile_sum = acc;
      for (int w = 7; w >= 0; --w) {
        if (s_wlast[w] >= 0) {
          s_last_pos_tok = g_base + tile * kBlockThreads + s_wlast[w];
          break;
        }
      }
    }
    __syncthreads();

    const double tile_sum = s_tile_sum;
    if (running_prefix + tile_sum > rem_target) {
      const double my_cum = running_prefix + (s_wbase[warp] + wscan);
      const bool hit = (ev > 0.0) && (my_cum > rem_target);
      const uint32_t hit_mask = __ballot_sync(0xffffffffu, hit);
      if (lane == 0) {
        s_whit[warp] = (hit_mask != 0u) ? ((warp << 5) + (__ffs(static_cast<int>(hit_mask)) - 1)) : 1024;
      }
      __syncthreads();
      if (tid == 0) {
        for (int w = 0; w < 8; ++w) {
          if (s_whit[w] < kBlockThreads) {
            s_found_tok = g_base + tile * kBlockThreads + s_whit[w];
            break;
          }
        }
      }
      __syncthreads();
      if (s_found_tok >= 0) break;
    }

    running_prefix += tile_sum;
  }

  if (tid == 0) {
    if (s_found_tok >= 0) {
      out_tok = s_found_tok;
      out_fb = 0u;
    } else if (plan.is_last_pos_shard != 0u && s_last_pos_tok >= 0) {
      out_tok = s_last_pos_tok;
      out_fb = 0u;
    } else {
      out_tok = 0;
      out_fb = 1u;
    }
  }
}

__global__ void __launch_bounds__(kBlockThreads) k_full_vocab_cdf_draw_verify_p2p_sm70(
    CdfPtr4 ptrs, int v_loc, int vocab, float inv_t,
    ShardMaskArgs base_margs, ShardPenArgs pen_args,
    const PureTempCdfPlan* __restrict__ d_plan,
    VerifyWalkOut* __restrict__ out_walk) {
  const PureTempCdfPlan plan = *d_plan;
  if (plan.need_fallback != 0u) return;

  const int ws = plan.win_shard;
  if (ws < 0 || ws >= 4 || plan.bonus_slot < 0 || plan.bonus_slot >= kMaxRows) {
    if (threadIdx.x == 0) {
      if (plan.row >= 0 && plan.row < kMaxRows && plan.bonus_slot >= 0 && plan.bonus_slot < kMaxRows) {
        out_walk->n_acc = plan.bonus_slot;
        out_walk->fallback_node = plan.row;
      } else {
        out_walk->n_acc = 0;
        out_walk->fallback_node = -1;
      }
      out_walk->relaxed_cnt = 0;
      out_walk->need_fallback = 1u;
    }
    return;
  }
  ShardMaskArgs margs = base_margs;
  margs.d_lang_mask = ptrs.lang_mask[ws];
  margs.d_lang_soft_mask = ptrs.lang_soft_mask[ws];
  margs.d_gram_masks = ptrs.gram_masks[ws];

  int32_t tok = 0;
  uint8_t fb = 1u;
  cdf_scan_shard_row_dev(ptrs.logits[ws], v_loc, ws * v_loc, vocab, inv_t, margs, pen_args, plan, tok, fb);
  if (threadIdx.x == 0) {
    if (fb != 0u) {
      out_walk->n_acc = plan.bonus_slot;
      out_walk->relaxed_cnt = 0;
      out_walk->fallback_node = (plan.row >= 0 && plan.row < kMaxRows) ? plan.row : -1;
      out_walk->need_fallback = 1u;
    } else {
      out_walk->accepted[plan.bonus_slot] = tok;
      out_walk->fallback_node = -1;
    }
  }
}

__global__ void __launch_bounds__(kBlockThreads) k_full_vocab_cdf_draw_sample_p2p_sm70(
    CdfPtr4 ptrs, int v_loc, int vocab, float inv_t,
    ShardMaskArgs base_margs, ShardPenArgs pen_args,
    const PureTempCdfPlan* __restrict__ d_plans,
    SampleOut* __restrict__ out_sample) {
  const int row = blockIdx.x;
  const PureTempCdfPlan plan = d_plans[row];
  if (plan.need_fallback != 0u) {
    if (threadIdx.x == 0) {
      out_sample->toks[row] = 0;
      out_sample->row_fb[row] = 1u;
    }
    return;
  }

  const int ws = plan.win_shard;
  if (ws < 0 || ws >= 4) {
    if (threadIdx.x == 0) {
      out_sample->toks[row] = 0;
      out_sample->row_fb[row] = 1u;
    }
    return;
  }
  ShardMaskArgs margs = base_margs;
  margs.d_lang_mask = ptrs.lang_mask[ws];
  margs.d_lang_soft_mask = ptrs.lang_soft_mask[ws];
  margs.d_gram_masks = ptrs.gram_masks[ws];

  int32_t tok = 0;
  uint8_t fb = 1u;
  cdf_scan_shard_row_dev(ptrs.logits[ws], v_loc, ws * v_loc, vocab, inv_t, margs, pen_args, plan, tok, fb);
  if (threadIdx.x == 0) {
    out_sample->toks[row] = tok;
    out_sample->row_fb[row] = fb;
  }
}

__global__ void __launch_bounds__(kBlockThreads) k_full_vocab_cdf_draw_single_sm70(
    const float* __restrict__ shard_logits, int v_loc, int g_base, int vocab, float inv_t,
    ShardMaskArgs margs, ShardPenArgs pen_args,
    const PureTempCdfPlan* __restrict__ d_plan,
    SingleCdfOut* __restrict__ out_single) {
  const PureTempCdfPlan plan = *d_plan;
  int32_t tok = 0;
  uint8_t fb = 1u;
  if (plan.need_fallback == 0u) {
    cdf_scan_shard_row_dev(shard_logits, v_loc, g_base, vocab, inv_t, margs, pen_args, plan, tok, fb);
  }
  if (threadIdx.x == 0) {
    out_single->tok = tok;
    out_single->fb = fb;
  }
}

bool is_pure_temperature(const GpuSampleParams& p) {
  return (p.temperature > 0.0f) && (p.top_k <= 0) && (p.top_p >= 1.0f) && (p.min_p <= 0.0f);
}

bool params_valid_for_gpu(const GpuSampleParams& p) {
  if (!std::isfinite(p.temperature)) return false;
  if (p.temperature > 0.0f) {
    if (!std::isfinite(p.top_p) || p.top_p < 0.0f || p.top_p > 1.0f) return false;
    if (!std::isfinite(p.min_p) || p.min_p < 0.0f || p.min_p > 1.0f) return false;
    const float inv_t = 1.0f / p.temperature;
    if (!std::isfinite(inv_t)) return false;
  }
  if (!std::isfinite(p.repeat_penalty) || !std::isfinite(p.freq_penalty) || !std::isfinite(p.pres_penalty)) {
    return false;
  }
  if (!std::isfinite(p.lang_bias) || !std::isfinite(p.relax_r)) return false;
  return true;
}

}  // namespace

// ---- Workspace Implementation ----
struct GpuSamplerWorkspace::Impl {
  struct RankBuf {
    int dev = -1;
    int mask_words_cap = 0;
    ShardRowTopK* d_shard = nullptr;
    ShardPureTempRow* d_pure = nullptr;
    PureTempCdfPlan* d_single_plan = nullptr;
    SingleCdfOut* d_single_out = nullptr;
    uint32_t* d_lang_mask = nullptr;
    uint32_t* d_lang_soft_mask = nullptr;
    uint32_t* d_gram_masks = nullptr;
    int32_t* d_pen_ids = nullptr;
    uint16_t* d_pen_cnts = nullptr;
    cudaEvent_t shard_ev = nullptr;
  };

  struct MergeBuf {
    int dev = -1;
    bool p2p_ok[4] = {false, false, false, false};
    ShardRowTopK* d_stage_shard[4] = {nullptr, nullptr, nullptr, nullptr};
    ShardPureTempRow* d_stage_pure[4] = {nullptr, nullptr, nullptr, nullptr};
    MergedRowDist* d_merged = nullptr;
    PureTempCdfPlan* d_cdf_plans = nullptr;
    SampleOut* d_sample_out = nullptr;
    VerifyWalkOut* d_walk_out = nullptr;
  };

  struct HostPin {
    int mask_words_cap = 0;
    uint32_t* h_lang = nullptr;
    uint32_t* h_lang_soft = nullptr;
    uint32_t* h_gram = nullptr;
    int32_t* h_pen_ids = nullptr;
    uint16_t* h_pen_cnts = nullptr;
    SampleOut* h_sample_out = nullptr;
    VerifyWalkOut* h_walk_out = nullptr;
    PureTempCdfPlan* h_cdf_plans = nullptr;
    SingleCdfOut* h_single_out = nullptr;
    ShardRowTopK* h_stage_shard[4] = {};
    ShardPureTempRow* h_stage_pure[4] = {};
  };

  struct UploadedStage1Meta {
    ShardMaskArgs rank_margs[4] = {};
    ShardPenArgs rank_pen[4] = {};
    CdfPtr4 cdf_ptrs = {};
    ShardMaskArgs base_margs = {};
    ShardPenArgs rank0_pen = {};
    bool all_p2p = true;
  };

  RankBuf ranks[4];
  MergeBuf merge;
  HostPin pin;
  int active_shards = 0;

  void free_rank(RankBuf& rb) {
    if (rb.dev >= 0) {
      (void)cudaSetDevice(rb.dev);
      if (rb.d_shard) cudaFree(rb.d_shard);
      if (rb.d_pure) cudaFree(rb.d_pure);
      if (rb.d_single_plan) cudaFree(rb.d_single_plan);
      if (rb.d_single_out) cudaFree(rb.d_single_out);
      if (rb.d_lang_mask) cudaFree(rb.d_lang_mask);
      if (rb.d_lang_soft_mask) cudaFree(rb.d_lang_soft_mask);
      if (rb.d_gram_masks) cudaFree(rb.d_gram_masks);
      if (rb.d_pen_ids) cudaFree(rb.d_pen_ids);
      if (rb.d_pen_cnts) cudaFree(rb.d_pen_cnts);
      if (rb.shard_ev) cudaEventDestroy(rb.shard_ev);
    }
    rb = RankBuf{};
  }

  void free_merge() {
    if (merge.dev >= 0) {
      (void)cudaSetDevice(merge.dev);
      for (int r = 0; r < 4; ++r) {
        if (merge.d_stage_shard[r]) cudaFree(merge.d_stage_shard[r]);
        if (merge.d_stage_pure[r]) cudaFree(merge.d_stage_pure[r]);
      }
      if (merge.d_merged) cudaFree(merge.d_merged);
      if (merge.d_cdf_plans) cudaFree(merge.d_cdf_plans);
      if (merge.d_sample_out) cudaFree(merge.d_sample_out);
      if (merge.d_walk_out) cudaFree(merge.d_walk_out);
    }
    merge = MergeBuf{};
  }

  void free_pin() {
    if (pin.h_lang) cudaFreeHost(pin.h_lang);
    if (pin.h_lang_soft) cudaFreeHost(pin.h_lang_soft);
    if (pin.h_gram) cudaFreeHost(pin.h_gram);
    if (pin.h_pen_ids) cudaFreeHost(pin.h_pen_ids);
    if (pin.h_pen_cnts) cudaFreeHost(pin.h_pen_cnts);
    if (pin.h_sample_out) cudaFreeHost(pin.h_sample_out);
    if (pin.h_walk_out) cudaFreeHost(pin.h_walk_out);
    if (pin.h_cdf_plans) cudaFreeHost(pin.h_cdf_plans);
    if (pin.h_single_out) cudaFreeHost(pin.h_single_out);
    for (int r = 0; r < 4; ++r) {
      if (pin.h_stage_shard[r]) cudaFreeHost(pin.h_stage_shard[r]);
      if (pin.h_stage_pure[r]) cudaFreeHost(pin.h_stage_pure[r]);
    }
    pin = HostPin{};
  }

  void destroy_all() {
    CudaDevGuard guard;
    for (int r = 0; r < 4; ++r) free_rank(ranks[r]);
    free_merge();
    free_pin();
    active_shards = 0;
  }

  bool ensure_ready(int n_shards, const int* devs, int req_mask_words) {
    if (n_shards != 1 && n_shards != 4) return false;
    bool dev_mismatch = (active_shards != n_shards) || (merge.dev != devs[0]);
    for (int r = 0; r < n_shards && !dev_mismatch; ++r) {
      if (ranks[r].dev != devs[r] || ranks[r].mask_words_cap < req_mask_words) dev_mismatch = true;
    }
    if (!dev_mismatch && pin.mask_words_cap >= req_mask_words && pin.h_sample_out != nullptr) {
      return true;
    }

    destroy_all();
    const int alloc_words = std::max(req_mask_words, 1);

    // Allocate pinned host staging buffers
    if (cudaHostAlloc(&pin.h_lang, static_cast<size_t>(n_shards) * alloc_words * sizeof(uint32_t),
                      cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&pin.h_lang_soft, static_cast<size_t>(n_shards) * alloc_words * sizeof(uint32_t),
                      cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&pin.h_gram, static_cast<size_t>(n_shards) * kMaxRows * alloc_words * sizeof(uint32_t),
                      cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&pin.h_pen_ids, static_cast<size_t>(kMaxRows) * kMaxPen * sizeof(int32_t),
                      cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&pin.h_pen_cnts, static_cast<size_t>(kMaxRows) * kMaxPen * sizeof(uint16_t),
                      cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&pin.h_sample_out, sizeof(SampleOut), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&pin.h_walk_out, sizeof(VerifyWalkOut), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&pin.h_cdf_plans, static_cast<size_t>(kMaxRows) * sizeof(PureTempCdfPlan),
                      cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&pin.h_single_out, sizeof(SingleCdfOut), cudaHostAllocDefault) != cudaSuccess) {
      (void)cudaGetLastError();
      destroy_all();
      return false;
    }
    pin.mask_words_cap = alloc_words;

    // Allocate per-shard device buffers
    for (int r = 0; r < n_shards; ++r) {
      auto& rb = ranks[r];
      rb.dev = devs[r];
      rb.mask_words_cap = alloc_words;
      if (cudaSetDevice(rb.dev) != cudaSuccess ||
          cudaMalloc(&rb.d_shard, static_cast<size_t>(kMaxRows) * sizeof(ShardRowTopK)) != cudaSuccess ||
          cudaMalloc(&rb.d_pure, static_cast<size_t>(kMaxRows) * sizeof(ShardPureTempRow)) != cudaSuccess ||
          cudaMalloc(&rb.d_single_plan, sizeof(PureTempCdfPlan)) != cudaSuccess ||
          cudaMalloc(&rb.d_single_out, sizeof(SingleCdfOut)) != cudaSuccess ||
          cudaMalloc(&rb.d_lang_mask, static_cast<size_t>(alloc_words) * sizeof(uint32_t)) != cudaSuccess ||
          cudaMalloc(&rb.d_lang_soft_mask, static_cast<size_t>(alloc_words) * sizeof(uint32_t)) != cudaSuccess ||
          cudaMalloc(&rb.d_gram_masks, static_cast<size_t>(kMaxRows) * alloc_words * sizeof(uint32_t)) != cudaSuccess ||
          cudaMalloc(&rb.d_pen_ids, static_cast<size_t>(kMaxRows) * kMaxPen * sizeof(int32_t)) != cudaSuccess ||
          cudaMalloc(&rb.d_pen_cnts, static_cast<size_t>(kMaxRows) * kMaxPen * sizeof(uint16_t)) != cudaSuccess ||
          cudaEventCreateWithFlags(&rb.shard_ev, cudaEventDisableTiming) != cudaSuccess) {
        (void)cudaGetLastError();
        destroy_all();
        return false;
      }
    }

    // Allocate GPU-0 merge/walk buffers and probe P2P access from devs[0] -> devs[r]
    merge.dev = devs[0];
    if (cudaSetDevice(merge.dev) != cudaSuccess ||
        cudaMalloc(&merge.d_merged, static_cast<size_t>(kMaxRows) * sizeof(MergedRowDist)) != cudaSuccess ||
        cudaMalloc(&merge.d_cdf_plans, static_cast<size_t>(kMaxRows) * sizeof(PureTempCdfPlan)) != cudaSuccess ||
        cudaMalloc(&merge.d_sample_out, sizeof(SampleOut)) != cudaSuccess ||
        cudaMalloc(&merge.d_walk_out, sizeof(VerifyWalkOut)) != cudaSuccess) {
      (void)cudaGetLastError();
      destroy_all();
      return false;
    }
    merge.p2p_ok[0] = true;
    const Ds41P2pPolicy p2p_policy = ds41_runtime_p2p_policy(/*is_handoff=*/false);
    const bool strict_iommu = ds41_host_iommu_strict_pcie();
    for (int r = 1; r < n_shards; ++r) {
      int can = 0;
      if (devs[r] == devs[0]) {
        can = 1;
      } else if (cudaDeviceCanAccessPeer(&can, devs[0], devs[r]) == cudaSuccess && can == 1) {
        int nat = 0;
        if (cudaDeviceGetP2PAttribute(&nat, cudaDevP2PAttrNativeAtomicSupported, devs[0], devs[r]) != cudaSuccess) {
          (void)cudaGetLastError();
          nat = 0;
        }
        if (ds41_p2p_pair_allowed(p2p_policy, strict_iommu, false, true, nat != 0)) {
          cudaError_t pe = cudaDeviceEnablePeerAccess(devs[r], 0);
          if (pe == cudaErrorPeerAccessAlreadyEnabled) {
            (void)cudaGetLastError();
          } else if (pe != cudaSuccess) {
            (void)cudaGetLastError();
            can = 0;
          }
        } else {
          can = 0;
        }
      } else {
        (void)cudaGetLastError();
        can = 0;
      }
      merge.p2p_ok[r] = (can == 1);
      if (!merge.p2p_ok[r]) {
        if (cudaMalloc(&merge.d_stage_shard[r], static_cast<size_t>(kMaxRows) * sizeof(ShardRowTopK)) != cudaSuccess ||
            cudaMalloc(&merge.d_stage_pure[r], static_cast<size_t>(kMaxRows) * sizeof(ShardPureTempRow)) != cudaSuccess ||
            cudaHostAlloc(&pin.h_stage_shard[r], static_cast<size_t>(kMaxRows) * sizeof(ShardRowTopK), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&pin.h_stage_pure[r], static_cast<size_t>(kMaxRows) * sizeof(ShardPureTempRow), cudaHostAllocDefault) != cudaSuccess) {
          (void)cudaGetLastError();
          destroy_all();
          return false;
        }
      }
    }

    active_shards = n_shards;
    return true;
  }

  // Shared Stage-1 H2D upload of lang_mask, lang_soft_mask, grammar masks, and recent-token penalties.
  bool upload_masks_and_penalties(int n_shards, const int* devs, const cudaStream_t* streams,
                                  const float* const* d_logits, int n_eval, int v_loc, int vocab,
                                  const GpuSampleParams& base,
                                  const uint32_t* h_lang_soft_mask, float lang_soft_bias,
                                  bool per_row_pen, const int* row_n_recent,
                                  const int32_t (*row_recent_ids)[kMaxPen],
                                  const uint16_t (*row_recent_cnts)[kMaxPen],
                                  uint32_t valid_row_mask,
                                  UploadedStage1Meta& out_meta) {
    const int total_mask_words = (vocab + 31) / 32;
    const bool slice_masks = (n_shards == 4) && ((v_loc & 31) == 0);
    const int rank_mask_words = slice_masks ? (v_loc / 32) : total_mask_words;

    if (!ensure_ready(n_shards, devs, rank_mask_words)) return false;

    uint32_t gram_row_mask = 0u;
    int max_gram_row = -1;
    for (int row = 0; row < n_eval; ++row) {
      if (((valid_row_mask >> row) & 1u) != 0u && base.h_grammar_masks[row] != nullptr) {
        gram_row_mask |= (1u << row);
        max_gram_row = row;
      }
    }

    const float rep_p = (std::isfinite(base.repeat_penalty) && base.repeat_penalty > 0.0f) ? base.repeat_penalty : 1.0f;
    const bool pen_active = (rep_p != 1.0f) || (base.freq_penalty != 0.0f) || (base.pres_penalty != 0.0f);
    ShardPenArgs pen_args {};
    pen_args.per_row = per_row_pen ? 1 : 0;
    pen_args.repeat_penalty = rep_p;
    pen_args.freq_penalty = base.freq_penalty;
    pen_args.pres_penalty = base.pres_penalty;
    bool any_pen_upload = false;
    int pen_upload_rows = 0;

    if (pen_active) {
      if (per_row_pen && row_n_recent != nullptr && row_recent_ids != nullptr && row_recent_cnts != nullptr) {
        for (int row = 0; row < n_eval; ++row) {
          if (((valid_row_mask >> row) & 1u) == 0u) continue;
          const int nr = std::clamp(row_n_recent[row], 0, kMaxPen);
          pen_args.row_n_pen[row] = static_cast<int16_t>(nr);
          if (nr > 0) {
            std::memcpy(pin.h_pen_ids + row * kMaxPen, row_recent_ids[row],
                        static_cast<size_t>(nr) * sizeof(int32_t));
            std::memcpy(pin.h_pen_cnts + row * kMaxPen, row_recent_cnts[row],
                        static_cast<size_t>(nr) * sizeof(uint16_t));
            any_pen_upload = true;
            pen_upload_rows = row + 1;
          }
        }
      } else {
        const int nr = std::clamp(base.n_recent, 0, kMaxPen);
        if (nr > 0) {
          std::memcpy(pin.h_pen_ids, base.recent_ids, static_cast<size_t>(nr) * sizeof(int32_t));
          std::memcpy(pin.h_pen_cnts, base.recent_counts, static_cast<size_t>(nr) * sizeof(uint16_t));
          for (int row = 0; row < n_eval; ++row) {
            if (((valid_row_mask >> row) & 1u) != 0u) pen_args.row_n_pen[row] = static_cast<int16_t>(nr);
          }
          any_pen_upload = true;
          pen_upload_rows = 1;
        }
      }
    }

    auto copy_mask_slice = [&](uint32_t* dst, const uint32_t* src, int r) {
      (void)vx::ds41::ds41_slice_vocab_bitmask_words(src, vocab, n_shards, v_loc, r, dst);
    };

    out_meta = UploadedStage1Meta{};
    out_meta.all_p2p = true;

    for (int r = 0; r < n_shards; ++r) {
      if (!merge.p2p_ok[r]) out_meta.all_p2p = false;
      auto& rb = ranks[r];
      cudaStream_t sm = streams[r];
      if (cudaSetDevice(rb.dev) != cudaSuccess) return false;

      ShardMaskArgs margs {};
      margs.gram_row_mask = gram_row_mask;
      margs.valid_row_mask = valid_row_mask;
      margs.mask_words = rank_mask_words;
      margs.mask_uses_local_idx = slice_masks ? 1 : 0;
      margs.lang_hard = base.lang_hard ? 1 : 0;
      margs.lang_bias = base.lang_bias;
      margs.lang_soft_bias = lang_soft_bias;

      if (base.h_lang_mask != nullptr) {
        uint32_t* h_dst = pin.h_lang + static_cast<size_t>(r) * rank_mask_words;
        copy_mask_slice(h_dst, base.h_lang_mask, r);
        if (cudaMemcpyAsync(rb.d_lang_mask, h_dst, static_cast<size_t>(rank_mask_words) * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, sm) != cudaSuccess) {
          return false;
        }
        margs.d_lang_mask = rb.d_lang_mask;
      }

      if (h_lang_soft_mask != nullptr) {
        uint32_t* h_dst = pin.h_lang_soft + static_cast<size_t>(r) * rank_mask_words;
        copy_mask_slice(h_dst, h_lang_soft_mask, r);
        if (cudaMemcpyAsync(rb.d_lang_soft_mask, h_dst, static_cast<size_t>(rank_mask_words) * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, sm) != cudaSuccess) {
          return false;
        }
        margs.d_lang_soft_mask = rb.d_lang_soft_mask;
      }

      if (max_gram_row >= 0) {
        const int n_gram_rows = max_gram_row + 1;
        uint32_t* h_base = pin.h_gram + static_cast<size_t>(r) * kMaxRows * rank_mask_words;
        for (int row = 0; row < n_gram_rows; ++row) {
          uint32_t* h_row = h_base + static_cast<size_t>(row) * rank_mask_words;
          if (((gram_row_mask >> row) & 1u) != 0u) {
            copy_mask_slice(h_row, base.h_grammar_masks[row], r);
          }
        }
        if (cudaMemcpyAsync(rb.d_gram_masks, h_base,
                            static_cast<size_t>(n_gram_rows) * rank_mask_words * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, sm) != cudaSuccess) {
          return false;
        }
        margs.d_gram_masks = rb.d_gram_masks;
      }

      ShardPenArgs rank_pen = pen_args;
      if (any_pen_upload) {
        const size_t n_elems = static_cast<size_t>(pen_upload_rows) * kMaxPen;
        if (cudaMemcpyAsync(rb.d_pen_ids, pin.h_pen_ids, n_elems * sizeof(int32_t),
                            cudaMemcpyHostToDevice, sm) != cudaSuccess ||
            cudaMemcpyAsync(rb.d_pen_cnts, pin.h_pen_cnts, n_elems * sizeof(uint16_t),
                            cudaMemcpyHostToDevice, sm) != cudaSuccess) {
          return false;
        }
        rank_pen.d_pen_ids = rb.d_pen_ids;
        rank_pen.d_pen_cnts = rb.d_pen_cnts;
      }

      out_meta.rank_margs[r] = margs;
      out_meta.rank_pen[r] = rank_pen;
      out_meta.cdf_ptrs.logits[r] = d_logits[r];
      out_meta.cdf_ptrs.lang_mask[r] = margs.d_lang_mask;
      out_meta.cdf_ptrs.lang_soft_mask[r] = margs.d_lang_soft_mask;
      out_meta.cdf_ptrs.gram_masks[r] = margs.d_gram_masks;
    }

    out_meta.base_margs = out_meta.rank_margs[0];
    out_meta.base_margs.d_lang_mask = nullptr;
    out_meta.base_margs.d_lang_soft_mask = nullptr;
    out_meta.base_margs.d_gram_masks = nullptr;
    out_meta.rank0_pen = out_meta.rank_pen[0];
    return true;
  }

  // Unified Stage-1 + Stage-2 launcher shared by greedy / truncated (top_k / top_p / min_p) sample_* and verify_*.
  bool run_stages_1_and_2(int n_shards, const int* devs, const cudaStream_t* streams,
                          const float* const* d_logits, int n_eval, int v_loc, int vocab,
                          const GpuSampleParams& base,
                          const uint32_t* h_lang_soft_mask, float lang_soft_bias,
                          bool per_row_pen, const int* row_n_recent,
                          const int32_t (*row_recent_ids)[kMaxPen],
                          const uint16_t (*row_recent_cnts)[kMaxPen],
                          uint32_t valid_row_mask,
                          int32_t special_lo, int32_t special_hi, bool mtp3_runner_up,
                          bool export_dists, bool direct_sample) {
    UploadedStage1Meta meta {};
    if (!upload_masks_and_penalties(n_shards, devs, streams, d_logits, n_eval, v_loc, vocab, base,
                                    h_lang_soft_mask, lang_soft_bias, per_row_pen, row_n_recent,
                                    row_recent_ids, row_recent_cnts, valid_row_mask, meta)) {
      return false;
    }

    const bool is_temp = (base.temperature > 0.0f);
    const float inv_t = is_temp ? (1.0f / base.temperature) : 1.0f;
    const bool only_argmax = (!is_temp) && (!(base.relax_r > 0.0f));

    for (int r = 0; r < n_shards; ++r) {
      auto& rb = ranks[r];
      cudaStream_t sm = streams[r];
      if (cudaSetDevice(rb.dev) != cudaSuccess) return false;
      const int g_base = r * v_loc;
      if (only_argmax) {
        k_shard_argmax_sm70<<<n_eval, kBlockThreads, 0, sm>>>(
            d_logits[r], v_loc, g_base, vocab, meta.rank_margs[r], meta.rank_pen[r], rb.d_shard);
      } else {
        k_shard_topk_sm70<<<n_eval, kBlockThreads, 0, sm>>>(
            d_logits[r], v_loc, g_base, vocab, inv_t, is_temp ? 1 : 0, meta.rank_margs[r], meta.rank_pen[r],
            rb.d_shard);
      }
      if (cudaGetLastError() != cudaSuccess) return false;
      if (r > 0) {
        if (cudaEventRecord(rb.shard_ev, sm) != cudaSuccess) return false;
      }
    }

    // Stage 2: GPU-0 waits on shards 1..3 and merges exact Top-K across all shards
    if (cudaSetDevice(devs[0]) != cudaSuccess) return false;
    cudaStream_t sm0 = streams[0];
    const ShardRowTopK* shard_ptrs[4] = {ranks[0].d_shard, nullptr, nullptr, nullptr};
    for (int r = 1; r < n_shards; ++r) {
      if (merge.p2p_ok[r]) {
        if (cudaStreamWaitEvent(sm0, ranks[r].shard_ev, 0) != cudaSuccess) return false;
        shard_ptrs[r] = ranks[r].d_shard;
      } else {
        const size_t bytes = static_cast<size_t>(n_eval) * sizeof(ShardRowTopK);
        if (cudaSetDevice(devs[r]) != cudaSuccess ||
            cudaMemcpyAsync(pin.h_stage_shard[r], ranks[r].d_shard, bytes, cudaMemcpyDeviceToHost, streams[r]) != cudaSuccess ||
            cudaStreamSynchronize(streams[r]) != cudaSuccess ||
            cudaSetDevice(devs[0]) != cudaSuccess ||
            cudaMemcpyAsync(merge.d_stage_shard[r], pin.h_stage_shard[r], bytes, cudaMemcpyHostToDevice, sm0) != cudaSuccess) {
          (void)cudaGetLastError();
          return false;
        }
        shard_ptrs[r] = merge.d_stage_shard[r];
      }
    }

    MergeSampleArgs sargs {};
    sargs.base_seed = base.base_seed;
    sargs.start_pos = base.start_pos;
    sargs.is_tree = base.is_tree ? 1 : 0;
    for (int i = 0; i < kMaxRows; ++i) sargs.tree_depth[i] = base.tree_depth[i];
    sargs.relax_children = base.relax_children;
    sargs.special_lo = special_lo;
    sargs.special_hi = special_hi;
    sargs.mtp3_runner_up = mtp3_runner_up ? 1 : 0;

    k_merge_rows_sm70<<<n_eval, kBlockThreads, 0, sm0>>>(
        shard_ptrs[0], shard_ptrs[1], shard_ptrs[2], shard_ptrs[3],
        n_shards, valid_row_mask,
        base.temperature, base.top_p, base.top_k, base.min_p, base.relax_r,
        sargs,
        export_dists ? merge.d_merged : nullptr,
        direct_sample ? merge.d_sample_out : nullptr);
    return (cudaGetLastError() == cudaSuccess);
  }

  // Zero-approximation full-vocab pure-temperature sample_* path (Stage 1 -> Stage 2 -> Stage 3 CDF).
  bool run_pure_temp_sample(int n_shards, const int* devs, const cudaStream_t* streams,
                            const float* const* d_logits, int n_eval, int v_loc, int vocab,
                            const GpuSampleParams& p, uint32_t valid_mask,
                            int32_t* out_toks, bool* out_fallback,
                            uint32_t* out_row_fb_mask = nullptr) {
    UploadedStage1Meta meta {};
    if (!upload_masks_and_penalties(n_shards, devs, streams, d_logits, n_eval, v_loc, vocab, p,
                                    /*h_lang_soft_mask=*/nullptr, /*lang_soft_bias=*/0.0f,
                                    /*per_row_pen=*/false, nullptr, nullptr, nullptr, valid_mask, meta)) {
      (void)cudaGetLastError();
      return false;
    }

    const float inv_t = 1.0f / p.temperature;
    ChildTokMeta empty_ch {};

    for (int r = 0; r < n_shards; ++r) {
      auto& rb = ranks[r];
      cudaStream_t sm = streams[r];
      if (cudaSetDevice(rb.dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
      k_shard_pure_temp_sm70<<<n_eval, kBlockThreads, 0, sm>>>(
          d_logits[r], v_loc, r * v_loc, vocab, inv_t, meta.rank_margs[r], meta.rank_pen[r],
          empty_ch, /*gather_children=*/0, rb.d_pure);
      if (cudaGetLastError() != cudaSuccess) return false;
      if (r > 0) {
        if (cudaEventRecord(rb.shard_ev, sm) != cudaSuccess) {
          (void)cudaGetLastError();
          return false;
        }
      }
    }

    if (cudaSetDevice(devs[0]) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    cudaStream_t sm0 = streams[0];
    const ShardPureTempRow* pure_ptrs[4] = {ranks[0].d_pure, nullptr, nullptr, nullptr};
    for (int r = 1; r < n_shards; ++r) {
      if (merge.p2p_ok[r]) {
        if (cudaStreamWaitEvent(sm0, ranks[r].shard_ev, 0) != cudaSuccess) {
          (void)cudaGetLastError();
          return false;
        }
        pure_ptrs[r] = ranks[r].d_pure;
      } else {
        const size_t bytes = static_cast<size_t>(n_eval) * sizeof(ShardPureTempRow);
        if (cudaSetDevice(devs[r]) != cudaSuccess ||
            cudaMemcpyAsync(pin.h_stage_pure[r], ranks[r].d_pure, bytes, cudaMemcpyDeviceToHost, streams[r]) != cudaSuccess ||
            cudaStreamSynchronize(streams[r]) != cudaSuccess ||
            cudaSetDevice(devs[0]) != cudaSuccess ||
            cudaMemcpyAsync(merge.d_stage_pure[r], pin.h_stage_pure[r], bytes, cudaMemcpyHostToDevice, sm0) != cudaSuccess) {
          (void)cudaGetLastError();
          return false;
        }
        pure_ptrs[r] = merge.d_stage_pure[r];
      }
    }

    MergeSampleArgs sargs {};
    sargs.base_seed = p.base_seed;
    sargs.start_pos = p.start_pos;
    sargs.is_tree = p.is_tree ? 1 : 0;
    for (int i = 0; i < kMaxRows; ++i) sargs.tree_depth[i] = p.tree_depth[i];

    k_pure_temp_sample_plan_sm70<<<n_eval, 1, 0, sm0>>>(
        pure_ptrs[0], pure_ptrs[1], pure_ptrs[2], pure_ptrs[3], n_shards, sargs, merge.d_cdf_plans);
    if (cudaGetLastError() != cudaSuccess) return false;

    if (meta.all_p2p) {
      // Zero intermediate host sync: Stage 3 runs directly on GPU 0 via local HBM2 / NVLink P2P!
      k_full_vocab_cdf_draw_sample_p2p_sm70<<<n_eval, kBlockThreads, 0, sm0>>>(
          meta.cdf_ptrs, v_loc, vocab, inv_t, meta.base_margs, meta.rank0_pen,
          merge.d_cdf_plans, merge.d_sample_out);
      if (cudaGetLastError() != cudaSuccess ||
          cudaMemcpyAsync(pin.h_sample_out, merge.d_sample_out, sizeof(SampleOut),
                          cudaMemcpyDeviceToHost, sm0) != cudaSuccess ||
          cudaStreamSynchronize(sm0) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
      uint32_t fb_mask = 0u;
      for (int r = 0; r < n_eval; ++r) {
        out_toks[r] = pin.h_sample_out->toks[r];
        if (pin.h_sample_out->row_fb[r] != 0u) fb_mask |= (1u << r);
      }
      if (out_row_fb_mask) *out_row_fb_mask = fb_mask;
      if (out_fallback) *out_fallback = (fb_mask != 0u);
      return true;
    }

    // Non-P2P fallback: copy tiny CDF plans to host and launch 1 CTA per row on its owning shard.
    if (cudaMemcpyAsync(pin.h_cdf_plans, merge.d_cdf_plans,
                        static_cast<size_t>(n_eval) * sizeof(PureTempCdfPlan),
                        cudaMemcpyDeviceToHost, sm0) != cudaSuccess ||
        cudaStreamSynchronize(sm0) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    uint32_t fb_mask = 0u;
    for (int row = 0; row < n_eval; ++row) {
      const PureTempCdfPlan& pl = pin.h_cdf_plans[row];
      if (pl.need_fallback != 0u || pl.win_shard < 0 || pl.win_shard >= n_shards) {
        fb_mask |= (1u << row);
        continue;
      }
      const int ws = pl.win_shard;
      if (cudaSetDevice(devs[ws]) != cudaSuccess ||
          cudaMemcpyAsync(ranks[ws].d_single_plan, &pl, sizeof(PureTempCdfPlan),
                          cudaMemcpyHostToDevice, streams[ws]) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
      k_full_vocab_cdf_draw_single_sm70<<<1, kBlockThreads, 0, streams[ws]>>>(
          d_logits[ws], v_loc, ws * v_loc, vocab, inv_t, meta.rank_margs[ws], meta.rank_pen[ws],
          ranks[ws].d_single_plan, ranks[ws].d_single_out);
      if (cudaGetLastError() != cudaSuccess ||
          cudaMemcpyAsync(pin.h_single_out, ranks[ws].d_single_out, sizeof(SingleCdfOut),
                          cudaMemcpyDeviceToHost, streams[ws]) != cudaSuccess ||
          cudaStreamSynchronize(streams[ws]) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
      if (pin.h_single_out->fb != 0u) {
        fb_mask |= (1u << row);
        continue;
      }
      out_toks[row] = pin.h_single_out->tok;
    }
    if (out_row_fb_mask) *out_row_fb_mask = fb_mask;
    if (out_fallback) *out_fallback = (fb_mask != 0u);
    return true;
  }

  // Zero-approximation full-vocab pure-temperature verify_* path (Stage 1 -> Stage 2 Walk -> Stage 3 Single-Shard CDF).
  int run_pure_temp_verify(int n_shards, const int* devs, const cudaStream_t* streams,
                           const float* const* d_logits, int n_eval, int v_loc, int vocab,
                           const GpuVerifyParams& vp, uint32_t valid_mask,
                           int32_t out_accepted[Config::kMaxSpecWindow],
                           int8_t out_accepted_nodes[Config::kMaxSpecWindow],
                           int* out_relaxed, bool* out_fallback,
                           int* out_fallback_node = nullptr) {
    UploadedStage1Meta meta {};
    if (!upload_masks_and_penalties(n_shards, devs, streams, d_logits, n_eval, v_loc, vocab, vp.base,
                                    vp.h_lang_soft_mask, vp.lang_soft_bias,
                                    vp.use_per_row_penalties, vp.row_n_recent,
                                    vp.row_recent_ids, vp.row_recent_counts, valid_mask, meta)) {
      (void)cudaGetLastError();
      return 0;
    }

    const float inv_t = 1.0f / vp.base.temperature;
    ChildTokMeta ch_meta {};
    WalkTreeArgs wargs {};
    wargs.base_seed = vp.base.base_seed;
    wargs.root_pos = vp.base.start_pos;
    wargs.is_greedy = 0;
    wargs.relax_r = 0.0f;
    wargs.special_lo = vp.special_lo;
    wargs.special_hi = vp.special_hi;
    wargs.mtp3_runner_up = 0;
    for (int u = 0; u < n_eval; ++u) {
      wargs.node_tok[u] = vp.node_tok[u];
      wargs.node_depth[u] = vp.node_depth[u];
      wargs.node_n_child[u] = vp.node_n_child[u];
      ch_meta.n_child[u] = vp.node_n_child[u];
      for (int j = 0; j < vp.node_n_child[u] && j < kMaxRows; ++j) {
        const int c = static_cast<int>(vp.node_child[u][j]);
        wargs.node_child[u][j] = vp.node_child[u][j];
        ch_meta.tok[u][j] = (c > 0 && c < n_eval) ? vp.node_tok[c] : -1;
      }
    }

    // Stage 1: Per-shard 1-pass FP64 online softmax + O(1) child draft logit gather
    for (int r = 0; r < n_shards; ++r) {
      auto& rb = ranks[r];
      cudaStream_t sm = streams[r];
      if (cudaSetDevice(rb.dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
      }
      k_shard_pure_temp_sm70<<<n_eval, kBlockThreads, 0, sm>>>(
          d_logits[r], v_loc, r * v_loc, vocab, inv_t, meta.rank_margs[r], meta.rank_pen[r],
          ch_meta, /*gather_children=*/1, rb.d_pure);
      if (cudaGetLastError() != cudaSuccess) return 0;
      if (r > 0) {
        if (cudaEventRecord(rb.shard_ev, sm) != cudaSuccess) {
          (void)cudaGetLastError();
          return 0;
        }
      }
    }

    // Stage 2: GPU-0 waits on shards 1..3 and runs exact Rule-3 Deterministic Philox walk
    if (cudaSetDevice(devs[0]) != cudaSuccess) {
      (void)cudaGetLastError();
      return 0;
    }
    cudaStream_t sm0 = streams[0];
    const ShardPureTempRow* pure_ptrs[4] = {ranks[0].d_pure, nullptr, nullptr, nullptr};
    for (int r = 1; r < n_shards; ++r) {
      if (merge.p2p_ok[r]) {
        if (cudaStreamWaitEvent(sm0, ranks[r].shard_ev, 0) != cudaSuccess) {
          (void)cudaGetLastError();
          return 0;
        }
        pure_ptrs[r] = ranks[r].d_pure;
      } else {
        const size_t bytes = static_cast<size_t>(n_eval) * sizeof(ShardPureTempRow);
        if (cudaSetDevice(devs[r]) != cudaSuccess ||
            cudaMemcpyAsync(pin.h_stage_pure[r], ranks[r].d_pure, bytes, cudaMemcpyDeviceToHost, streams[r]) != cudaSuccess ||
            cudaStreamSynchronize(streams[r]) != cudaSuccess ||
            cudaSetDevice(devs[0]) != cudaSuccess ||
            cudaMemcpyAsync(merge.d_stage_pure[r], pin.h_stage_pure[r], bytes, cudaMemcpyHostToDevice, sm0) != cudaSuccess) {
          (void)cudaGetLastError();
          return 0;
        }
        pure_ptrs[r] = merge.d_stage_pure[r];
      }
    }

    k_pure_temp_walk_sm70<<<1, 1, 0, sm0>>>(
        pure_ptrs[0], pure_ptrs[1], pure_ptrs[2], pure_ptrs[3],
        n_shards, n_eval, v_loc, vocab, wargs, merge.d_walk_out, merge.d_cdf_plans);
    if (cudaGetLastError() != cudaSuccess) return 0;

    if (meta.all_p2p) {
      // Stage 3 (Zero-Sync NVLink P2P / Single-GPU): 1 CTA draws exact ascending-ID CDF bonus/residual token
      k_full_vocab_cdf_draw_verify_p2p_sm70<<<1, kBlockThreads, 0, sm0>>>(
          meta.cdf_ptrs, v_loc, vocab, inv_t, meta.base_margs, meta.rank0_pen,
          merge.d_cdf_plans, merge.d_walk_out);
      if (cudaGetLastError() != cudaSuccess ||
          cudaMemcpyAsync(pin.h_walk_out, merge.d_walk_out, sizeof(VerifyWalkOut),
                          cudaMemcpyDeviceToHost, sm0) != cudaSuccess ||
          cudaStreamSynchronize(sm0) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
      }
      const VerifyWalkOut& wo = *pin.h_walk_out;
      if (wo.need_fallback != 0u) {
        if (out_fallback_node != nullptr && wo.fallback_node >= 0 && wo.fallback_node < n_eval &&
            wo.n_acc >= 0 && wo.n_acc < n_eval) {
          for (int i = 0; i < wo.n_acc; ++i) {
            out_accepted[i] = wo.accepted[i];
            out_accepted_nodes[i] = wo.acc_nodes[i];
          }
          if (out_relaxed) *out_relaxed = wo.relaxed_cnt;
          *out_fallback_node = wo.fallback_node;
          if (out_fallback) *out_fallback = true;
          return wo.n_acc;
        }
        return 0;
      }
      if (wo.n_acc <= 0 || wo.n_acc > kMaxRows) {
        return 0;
      }
      for (int i = 0; i < wo.n_acc; ++i) {
        out_accepted[i] = wo.accepted[i];
        out_accepted_nodes[i] = wo.acc_nodes[i];
      }
      if (out_relaxed) *out_relaxed = 0;
      if (out_fallback_node) *out_fallback_node = -1;
      if (out_fallback) *out_fallback = false;
      return wo.n_acc;
    }

    // Stage 3 (Non-P2P fallback): copy walk + plan to host and launch 1 CTA on winning shard r*.
    if (cudaMemcpyAsync(pin.h_walk_out, merge.d_walk_out, sizeof(VerifyWalkOut),
                        cudaMemcpyDeviceToHost, sm0) != cudaSuccess ||
        cudaMemcpyAsync(pin.h_cdf_plans, merge.d_cdf_plans, sizeof(PureTempCdfPlan),
                        cudaMemcpyDeviceToHost, sm0) != cudaSuccess ||
        cudaStreamSynchronize(sm0) != cudaSuccess) {
      (void)cudaGetLastError();
      return 0;
    }
    const VerifyWalkOut& wo = *pin.h_walk_out;
    const PureTempCdfPlan& pl = pin.h_cdf_plans[0];
    if (wo.need_fallback != 0u || pl.need_fallback != 0u || wo.n_acc <= 0 || wo.n_acc > kMaxRows ||
        pl.win_shard < 0 || pl.win_shard >= n_shards ||
        pl.bonus_slot < 0 || pl.bonus_slot >= wo.n_acc) {
      if (out_fallback_node != nullptr && wo.fallback_node >= 0 && wo.fallback_node < n_eval &&
          wo.n_acc >= 0 && wo.n_acc < n_eval) {
        for (int i = 0; i < wo.n_acc; ++i) {
          out_accepted[i] = wo.accepted[i];
          out_accepted_nodes[i] = wo.acc_nodes[i];
        }
        if (out_relaxed) *out_relaxed = wo.relaxed_cnt;
        *out_fallback_node = wo.fallback_node;
        if (out_fallback) *out_fallback = true;
        return wo.n_acc;
      }
      return 0;
    }

    const int ws = pl.win_shard;
    if (cudaSetDevice(devs[ws]) != cudaSuccess ||
        cudaMemcpyAsync(ranks[ws].d_single_plan, &pl, sizeof(PureTempCdfPlan),
                        cudaMemcpyHostToDevice, streams[ws]) != cudaSuccess) {
      (void)cudaGetLastError();
      return 0;
    }
    k_full_vocab_cdf_draw_single_sm70<<<1, kBlockThreads, 0, streams[ws]>>>(
        d_logits[ws], v_loc, ws * v_loc, vocab, inv_t, meta.rank_margs[ws], meta.rank_pen[ws],
        ranks[ws].d_single_plan, ranks[ws].d_single_out);
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpyAsync(pin.h_single_out, ranks[ws].d_single_out, sizeof(SingleCdfOut),
                        cudaMemcpyDeviceToHost, streams[ws]) != cudaSuccess ||
        cudaStreamSynchronize(streams[ws]) != cudaSuccess) {
      (void)cudaGetLastError();
      return 0;
    }
    if (pin.h_single_out->fb != 0u) {
      if (out_fallback_node != nullptr && pl.row >= 0 && pl.row < n_eval &&
          pl.bonus_slot >= 0 && pl.bonus_slot < n_eval) {
        for (int i = 0; i < pl.bonus_slot; ++i) {
          out_accepted[i] = wo.accepted[i];
          out_accepted_nodes[i] = wo.acc_nodes[i];
        }
        if (out_relaxed) *out_relaxed = 0;
        *out_fallback_node = pl.row;
        if (out_fallback) *out_fallback = true;
        return pl.bonus_slot;
      }
      return 0;
    }

    for (int i = 0; i < wo.n_acc; ++i) {
      out_accepted[i] = (i == pl.bonus_slot) ? pin.h_single_out->tok : wo.accepted[i];
      out_accepted_nodes[i] = wo.acc_nodes[i];
    }
    if (out_relaxed) *out_relaxed = 0;
    if (out_fallback_node) *out_fallback_node = -1;
    if (out_fallback) *out_fallback = false;
    return wo.n_acc;
  }
};

GpuSamplerWorkspace::~GpuSamplerWorkspace() {
  destroy();
  delete impl_;
  impl_ = nullptr;
}

void GpuSamplerWorkspace::destroy() {
  if (impl_ != nullptr) {
    impl_->destroy_all();
  }
}

bool GpuSamplerWorkspace::sample_single(int dev, cudaStream_t stream, const float* d_logits,
                                        int n_eval, int vocab, const GpuSampleParams& p,
                                        int32_t* out_toks, bool* out_fallback,
                                        uint32_t* out_row_fb_mask) {
  const uint32_t valid_mask = (n_eval > 0 && n_eval <= kMaxRows)
                                  ? ((n_eval >= 32) ? 0xffffffffu : ((1u << n_eval) - 1u))
                                  : 0xffffffffu;
  if (out_fallback) *out_fallback = true;
  if (out_row_fb_mask) *out_row_fb_mask = valid_mask;
  if (!d_logits || !out_toks || n_eval <= 0 || n_eval > kMaxRows || vocab <= 0) return false;
  if (!params_valid_for_gpu(p)) return true;

  CudaDevGuard guard;
  if (impl_ == nullptr) impl_ = new Impl();
  const int devs[1] = {dev};
  const cudaStream_t streams[1] = {stream};
  const float* logits_arr[1] = {d_logits};

  if (is_pure_temperature(p)) {
    return impl_->run_pure_temp_sample(1, devs, streams, logits_arr, n_eval, vocab, vocab, p,
                                       valid_mask, out_toks, out_fallback, out_row_fb_mask);
  }

  if (!impl_->run_stages_1_and_2(1, devs, streams, logits_arr, n_eval, vocab, vocab, p,
                                 /*h_lang_soft_mask=*/nullptr, /*lang_soft_bias=*/0.0f,
                                 /*per_row_pen=*/false, nullptr, nullptr, nullptr,
                                 valid_mask, Config::kPadTokenId, 128000, /*mtp3_runner_up=*/false,
                                 /*export_dists=*/false, /*direct_sample=*/true)) {
    (void)cudaGetLastError();
    return false;
  }

  if (cudaSetDevice(dev) != cudaSuccess ||
      cudaMemcpyAsync(impl_->pin.h_sample_out, impl_->merge.d_sample_out, sizeof(SampleOut),
                      cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
      cudaStreamSynchronize(stream) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }

  uint32_t fb_mask = 0u;
  for (int r = 0; r < n_eval; ++r) {
    out_toks[r] = impl_->pin.h_sample_out->toks[r];
    if (impl_->pin.h_sample_out->row_fb[r] != 0u) fb_mask |= (1u << r);
  }
  if (out_row_fb_mask) *out_row_fb_mask = fb_mask;
  if (out_fallback) *out_fallback = (fb_mask != 0u);
  return true;
}

bool GpuSamplerWorkspace::sample_tp4(const int devs[4], const cudaStream_t streams[4],
                                     const float* const d_logits[4], int n_eval, int v_loc,
                                     int vocab, const GpuSampleParams& p,
                                     int32_t* out_toks, bool* out_fallback,
                                     uint32_t* out_row_fb_mask) {
  const uint32_t valid_mask = (n_eval > 0 && n_eval <= kMaxRows)
                                  ? ((n_eval >= 32) ? 0xffffffffu : ((1u << n_eval) - 1u))
                                  : 0xffffffffu;
  if (out_fallback) *out_fallback = true;
  if (out_row_fb_mask) *out_row_fb_mask = valid_mask;
  if (!devs || !streams || !d_logits || !out_toks || n_eval <= 0 || n_eval > kMaxRows ||
      v_loc <= 0 || vocab <= 0) {
    return false;
  }
  for (int r = 0; r < 4; ++r) {
    if (!d_logits[r]) return false;
  }
  if (!params_valid_for_gpu(p)) return true;

  CudaDevGuard guard;
  if (impl_ == nullptr) impl_ = new Impl();

  if (is_pure_temperature(p)) {
    return impl_->run_pure_temp_sample(4, devs, streams, d_logits, n_eval, v_loc, vocab, p,
                                       valid_mask, out_toks, out_fallback, out_row_fb_mask);
  }

  if (!impl_->run_stages_1_and_2(4, devs, streams, d_logits, n_eval, v_loc, vocab, p,
                                 /*h_lang_soft_mask=*/nullptr, /*lang_soft_bias=*/0.0f,
                                 /*per_row_pen=*/false, nullptr, nullptr, nullptr,
                                 valid_mask, Config::kPadTokenId, 128000, /*mtp3_runner_up=*/false,
                                 /*export_dists=*/false, /*direct_sample=*/true)) {
    (void)cudaGetLastError();
    return false;
  }

  if (cudaSetDevice(devs[0]) != cudaSuccess ||
      cudaMemcpyAsync(impl_->pin.h_sample_out, impl_->merge.d_sample_out, sizeof(SampleOut),
                      cudaMemcpyDeviceToHost, streams[0]) != cudaSuccess ||
      cudaStreamSynchronize(streams[0]) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }

  uint32_t fb_mask = 0u;
  for (int r = 0; r < n_eval; ++r) {
    out_toks[r] = impl_->pin.h_sample_out->toks[r];
    if (impl_->pin.h_sample_out->row_fb[r] != 0u) fb_mask |= (1u << r);
  }
  if (out_row_fb_mask) *out_row_fb_mask = fb_mask;
  if (out_fallback) *out_fallback = (fb_mask != 0u);
  return true;
}

int GpuSamplerWorkspace::verify_single(int dev, cudaStream_t stream, const float* d_logits,
                                       int n_eval, int vocab, const GpuVerifyParams& vp,
                                       int32_t out_accepted[Config::kMaxSpecWindow],
                                       int8_t out_accepted_nodes[Config::kMaxSpecWindow],
                                       int* out_relaxed, bool* out_fallback,
                                       int* out_fallback_node) {
  if (out_fallback) *out_fallback = true;
  if (out_fallback_node) *out_fallback_node = -1;
  if (out_relaxed) *out_relaxed = 0;
  if (!d_logits || !out_accepted || !out_accepted_nodes || n_eval <= 0 || n_eval > kMaxRows || vocab <= 0) {
    return 0;
  }
  if (!params_valid_for_gpu(vp.base) || !std::isfinite(vp.lang_soft_bias)) return 0;

  CudaDevGuard guard;
  if (impl_ == nullptr) impl_ = new Impl();
  const int devs[1] = {dev};
  const cudaStream_t streams[1] = {stream};
  const float* logits_arr[1] = {d_logits};
  uint32_t valid_mask = 0u;
  for (int r = 0; r < n_eval; ++r) {
    if (vp.row_valid[r] != 0u) valid_mask |= (1u << r);
  }
  if ((valid_mask & 1u) == 0u) return 0;

  if (is_pure_temperature(vp.base)) {
    return impl_->run_pure_temp_verify(1, devs, streams, logits_arr, n_eval, vocab, vocab, vp,
                                       valid_mask, out_accepted, out_accepted_nodes, out_relaxed,
                                       out_fallback, out_fallback_node);
  }

  if (!impl_->run_stages_1_and_2(1, devs, streams, logits_arr, n_eval, vocab, vocab, vp.base,
                                 vp.h_lang_soft_mask, vp.lang_soft_bias,
                                 vp.use_per_row_penalties, vp.row_n_recent,
                                 vp.row_recent_ids, vp.row_recent_counts,
                                 valid_mask, vp.special_lo, vp.special_hi, vp.mtp3_runner_up,
                                 /*export_dists=*/true, /*direct_sample=*/false)) {
    (void)cudaGetLastError();
    return 0;
  }

  WalkTreeArgs wargs {};
  wargs.base_seed = vp.base.base_seed;
  wargs.root_pos = vp.base.start_pos;
  wargs.is_greedy = (vp.base.temperature <= 0.0f) ? 1 : 0;
  wargs.relax_r = vp.base.relax_r;
  wargs.special_lo = vp.special_lo;
  wargs.special_hi = vp.special_hi;
  wargs.mtp3_runner_up = vp.mtp3_runner_up ? 1 : 0;
  for (int u = 0; u < n_eval; ++u) {
    wargs.node_tok[u] = vp.node_tok[u];
    wargs.node_depth[u] = vp.node_depth[u];
    wargs.node_n_child[u] = vp.node_n_child[u];
    for (int j = 0; j < vp.node_n_child[u] && j < kMaxRows; ++j) {
      wargs.node_child[u][j] = vp.node_child[u][j];
    }
  }

  if (cudaSetDevice(dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  k_verify_walk_sm70<<<1, 1, 0, stream>>>(impl_->merge.d_merged, n_eval, wargs, impl_->merge.d_walk_out);
  if (cudaGetLastError() != cudaSuccess ||
      cudaMemcpyAsync(impl_->pin.h_walk_out, impl_->merge.d_walk_out, sizeof(VerifyWalkOut),
                      cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
      cudaStreamSynchronize(stream) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }

  const VerifyWalkOut& wo = *impl_->pin.h_walk_out;
  if (wo.need_fallback != 0u) {
    if (out_fallback_node != nullptr && wo.fallback_node >= 0 && wo.fallback_node < n_eval &&
        wo.n_acc >= 0 && wo.n_acc < n_eval) {
      for (int i = 0; i < wo.n_acc; ++i) {
        out_accepted[i] = wo.accepted[i];
        out_accepted_nodes[i] = wo.acc_nodes[i];
      }
      if (out_relaxed) *out_relaxed = wo.relaxed_cnt;
      *out_fallback_node = wo.fallback_node;
      if (out_fallback) *out_fallback = true;
      return wo.n_acc;
    }
    return 0;
  }
  if (wo.n_acc <= 0 || wo.n_acc > kMaxRows) {
    return 0;
  }
  for (int i = 0; i < wo.n_acc; ++i) {
    out_accepted[i] = wo.accepted[i];
    out_accepted_nodes[i] = wo.acc_nodes[i];
  }
  if (out_relaxed) *out_relaxed = wo.relaxed_cnt;
  if (out_fallback_node) *out_fallback_node = -1;
  if (out_fallback) *out_fallback = false;
  return wo.n_acc;
}

int GpuSamplerWorkspace::verify_tp4(const int devs[4], const cudaStream_t streams[4],
                                    const float* const d_logits[4], int n_eval, int v_loc,
                                    int vocab, const GpuVerifyParams& vp,
                                    int32_t out_accepted[Config::kMaxSpecWindow],
                                    int8_t out_accepted_nodes[Config::kMaxSpecWindow],
                                    int* out_relaxed, bool* out_fallback,
                                    int* out_fallback_node) {
  if (out_fallback) *out_fallback = true;
  if (out_fallback_node) *out_fallback_node = -1;
  if (out_relaxed) *out_relaxed = 0;
  if (!devs || !streams || !d_logits || !out_accepted || !out_accepted_nodes ||
      n_eval <= 0 || n_eval > kMaxRows || v_loc <= 0 || vocab <= 0) {
    return 0;
  }
  for (int r = 0; r < 4; ++r) {
    if (!d_logits[r]) return 0;
  }
  if (!params_valid_for_gpu(vp.base) || !std::isfinite(vp.lang_soft_bias)) return 0;

  CudaDevGuard guard;
  if (impl_ == nullptr) impl_ = new Impl();
  uint32_t valid_mask = 0u;
  for (int r = 0; r < n_eval; ++r) {
    if (vp.row_valid[r] != 0u) valid_mask |= (1u << r);
  }
  if ((valid_mask & 1u) == 0u) return 0;

  if (is_pure_temperature(vp.base)) {
    return impl_->run_pure_temp_verify(4, devs, streams, d_logits, n_eval, v_loc, vocab, vp,
                                       valid_mask, out_accepted, out_accepted_nodes, out_relaxed,
                                       out_fallback, out_fallback_node);
  }

  if (!impl_->run_stages_1_and_2(4, devs, streams, d_logits, n_eval, v_loc, vocab, vp.base,
                                 vp.h_lang_soft_mask, vp.lang_soft_bias,
                                 vp.use_per_row_penalties, vp.row_n_recent,
                                 vp.row_recent_ids, vp.row_recent_counts,
                                 valid_mask, vp.special_lo, vp.special_hi, vp.mtp3_runner_up,
                                 /*export_dists=*/true, /*direct_sample=*/false)) {
    (void)cudaGetLastError();
    return 0;
  }

  WalkTreeArgs wargs {};
  wargs.base_seed = vp.base.base_seed;
  wargs.root_pos = vp.base.start_pos;
  wargs.is_greedy = (vp.base.temperature <= 0.0f) ? 1 : 0;
  wargs.relax_r = vp.base.relax_r;
  wargs.special_lo = vp.special_lo;
  wargs.special_hi = vp.special_hi;
  wargs.mtp3_runner_up = vp.mtp3_runner_up ? 1 : 0;
  for (int u = 0; u < n_eval; ++u) {
    wargs.node_tok[u] = vp.node_tok[u];
    wargs.node_depth[u] = vp.node_depth[u];
    wargs.node_n_child[u] = vp.node_n_child[u];
    for (int j = 0; j < vp.node_n_child[u] && j < kMaxRows; ++j) {
      wargs.node_child[u][j] = vp.node_child[u][j];
    }
  }

  if (cudaSetDevice(devs[0]) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  k_verify_walk_sm70<<<1, 1, 0, streams[0]>>>(impl_->merge.d_merged, n_eval, wargs, impl_->merge.d_walk_out);
  if (cudaGetLastError() != cudaSuccess ||
      cudaMemcpyAsync(impl_->pin.h_walk_out, impl_->merge.d_walk_out, sizeof(VerifyWalkOut),
                      cudaMemcpyDeviceToHost, streams[0]) != cudaSuccess ||
      cudaStreamSynchronize(streams[0]) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }

  const VerifyWalkOut& wo = *impl_->pin.h_walk_out;
  if (wo.need_fallback != 0u) {
    if (out_fallback_node != nullptr && wo.fallback_node >= 0 && wo.fallback_node < n_eval &&
        wo.n_acc >= 0 && wo.n_acc < n_eval) {
      for (int i = 0; i < wo.n_acc; ++i) {
        out_accepted[i] = wo.accepted[i];
        out_accepted_nodes[i] = wo.acc_nodes[i];
      }
      if (out_relaxed) *out_relaxed = wo.relaxed_cnt;
      *out_fallback_node = wo.fallback_node;
      if (out_fallback) *out_fallback = true;
      return wo.n_acc;
    }
    return 0;
  }
  if (wo.n_acc <= 0 || wo.n_acc > kMaxRows) {
    return 0;
  }
  for (int i = 0; i < wo.n_acc; ++i) {
    out_accepted[i] = wo.accepted[i];
    out_accepted_nodes[i] = wo.acc_nodes[i];
  }
  if (out_relaxed) *out_relaxed = wo.relaxed_cnt;
  if (out_fallback_node) *out_fallback_node = -1;
  if (out_fallback) *out_fallback = false;
  return wo.n_acc;
}

}  // namespace vx::ds41::kern
