#pragma once
// tree_ops.cuh tree_qsa_scores_kernel with kern/qsa_fast.cuh's capped grid (MIT (VoltaXceed)):
// grid (min(max_blocks / 8, kern::qsa_score_cap(R)), R), warp w of CTA c scores blocks c * 8 + w + k * (8 * gridDim.x),
// U at a time (the U key pointers, then the U keys, before any arithmetic), indexer queries in registers. Each cell =
// tree_qsa_scores_kernel's.
#include <algorithm>
#include <climits>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include "kern/qsa_fast.cuh"
#include "spec/tree_ops.cuh"

namespace vx::spec::dev {

template <int U>
__global__ void __launch_bounds__(256) tree_qsa_scores_fast_kernel(const WindowHeader* hdr, const Row* rows, const RequestSlot* slots,
                                                                   const TreeRow* trows, const int32_t* anc, Pools p, int ql,
                                                                   const float* iq, Dims d, float* scores, Scratch sc) {
  const int r = blockIdx.y;
  if (r >= hdr->n_rows) return;
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const Row row = rows[r];
  const int n_blocks = (row.pos + 1) / d.ix_ratio;
  const int b_min = (p.window_blocks > 0 && n_blocks > p.window_blocks) ? (n_blocks - p.window_blocks) : 0;
  const int stride = gridDim.x * 8;
  int b0 = blockIdx.x * 8 + w;
  if (b0 >= n_blocks) return;
  const RequestSlot rs = slots[row.req];
  const TreeRow tr = trows[r];
  float4 q[4];  // ix_heads == 4 (the caller checks)
#pragma unroll
  for (int h = 0; h < 4; ++h) q[h] = *reinterpret_cast<const float4*>(iq + (static_cast<int64_t>(r) * 4 + h) * d.ix_dim + 4 * lane);
  const float inv = sqrtf(static_cast<float>(d.ix_dim));
  const float bias = b_min > 0 ? 1e-30f : 0.f;
  for (; b0 < n_blocks; b0 += stride * U) {
    const float* kp[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int b = b0 + u * stride;
      kp[u] = (b >= b_min && b < n_blocks) ? pooled_of(rows, trows, anc, tr, p, rs, ql, b, d, sc) : nullptr;
    }
    float4 k4[U];
#pragma unroll
    for (int u = 0; u < U; ++u)
      if (kp[u]) k4[u] = *reinterpret_cast<const float4*>(kp[u] + 4 * lane);
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int b = b0 + u * stride;
      if (b >= n_blocks) break;
      if (!kp[u]) {
        if (lane == 0) scores[static_cast<int64_t>(r) * d.max_blocks + b] = 0.f;
        continue;
      }
      float s = 0.f;
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        float t = q[h].x * k4[u].x;
        t = fmaf(q[h].y, k4[u].y, t);
        t = fmaf(q[h].z, k4[u].z, t);
        t = fmaf(q[h].w, k4[u].w, t);
        t = kern::group_sum<32>(t);
        s += fmaxf(0.f, t);
      }
      if (lane == 0) scores[static_cast<int64_t>(r) * d.max_blocks + b] = s / inv + bias;
    }
  }
}

// ---- long-context class: rows of a request share the committed prefix -----------------------------------------------
// Structure borrowed from GeulPUv2 (github.com/wwoosshh/GeulPUv2, MIT, commit 9680de93,
// 커널/생성줄128.gl: one KV tile load serves query heads x consecutive rows); structure only, no code copied.

// Sums the S x 4 cells of one block with one reduce-scatter butterfly: at each level o = 16, 8, .. a lane keeps the half of
// its cells picked by lane bit o and adds the partner's copy of the same cells. For every cell that is own + partner over the
// same lane pairs in the same level order as group_sum<32> (FADD commutes): each cell is the original's bit for bit. After
// the scatter lane l holds cell c with c's bits = lane bits 4, 3, .. and lanes l, l ^ 1 (S = 4) or l .. l ^ 3 (S = 2) agree.
template <int NC>
__device__ __forceinline__ float qsa_reduce_scatter(float (&v)[NC], int lane) {
  static_assert(NC == 8 || NC == 16, "S x 4 cells, S = 2 or 4");
  int n = NC;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    if (n > 1) {
      const bool hi = (lane & o) != 0;
#pragma unroll
      for (int i = 0; i < NC / 2; ++i) {
        if (i < n / 2) {
          const float send = hi ? v[i] : v[i + n / 2];
          const float keep = hi ? v[i + n / 2] : v[i];
          v[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
        }
      }
      n >>= 1;
    } else {
      v[0] += __shfl_xor_sync(0xffffffffu, v[0], o);
    }
  }
  return v[0];
}

// tree_qsa_scores_kernel for the rows of one request at once. grid (cap, max_req * groups), y = request * groups + group,
// a group = S rows of the request (their 4 heads' queries in registers). A request's rows are consecutive (TreeReq) with one
// TreeRow.base, so every block b < P = base / ix_ratio is the same page pooled key for all of them (pooled_of's page branch).
// Warp w of CTA c takes blocks b = c * 8 + w + k * (8 * gridDim.x): (A) below P one key per block, the next key in flight;
// (B) from P on each row its own key through pooled_of. Every block goes to exactly one warp, same cells, same order.
// A warp without blocks leaves before its query loads.
template <int S>
__global__ void __launch_bounds__(256) tree_qsa_scores_share3_kernel(const TreeHdr* th, const TreeReq* treqs, const WindowHeader* hdr,
                                                                     const Row* rows, const RequestSlot* slots, const TreeRow* trows,
                                                                     const int32_t* anc, Pools p, int ql, const float* iq, Dims d,
                                                                     float* scores, Scratch sc, int groups) {
  static_assert(S == 2 || S == 4, "rows per group");
  constexpr int NC = S * 4;
  constexpr int HSH = S == 4 ? 1 : 2, JSH = S == 4 ? 3 : 4;
  const int qi = blockIdx.y / groups, j0 = (blockIdx.y % groups) * S;
  const TreeReq tq = treqs[qi];  // the table holds max_req entries; checked against n_req below
  if (qi >= th->n_req || j0 >= tq.count) return;
  const int r0 = tq.first + j0, nr = min(S, min(tq.count - j0, hdr->n_rows - r0));
  if (nr <= 0) return;
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  int nb[S], nbmax = 0;
#pragma unroll
  for (int j = 0; j < S; ++j) {
    nb[j] = j < nr ? (rows[r0 + j].pos + 1) / d.ix_ratio : 0;
    nbmax = max(nbmax, nb[j]);
  }
  if (blockIdx.x * 8 + w >= nbmax) return;
  TreeRow tr[S];
  float4 q[S][4];
#pragma unroll
  for (int j = 0; j < S; ++j) {
    tr[j] = TreeRow{0, 0, -1, -1};
    q[j][0] = q[j][1] = q[j][2] = q[j][3] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (j < nr) {
      tr[j] = trows[r0 + j];
#pragma unroll
      for (int h = 0; h < 4; ++h)
        q[j][h] = *reinterpret_cast<const float4*>(iq + (static_cast<int64_t>(r0 + j) * 4 + h) * d.ix_dim + 4 * lane);
    }
  }
  const RequestSlot rs = slots[rows[r0].req];
  const int P = tr[0].base / d.ix_ratio, per_page = d.page / d.ix_ratio, stride = gridDim.x * 8;
  const float inv = sqrtf(static_cast<float>(d.ix_dim));
  const int my_j = (lane >> JSH) & (S - 1);
  const bool writer = (lane & ((4 << HSH) - 1)) == 0;  // head bits and the lower bits all 0
  auto key = [&](int b) {
    const int page_id = kern::page_of(p.block_table[rs.kv_table + ql * d.max_pages + (b * d.ix_ratio) / d.page]);
    return *reinterpret_cast<const float4*>(p.pooled + ((static_cast<int64_t>(ql) * p.n_pages_total + page_id) * per_page + b % per_page) * d.ix_dim + 4 * lane);
  };
  auto cells = [&](const float4 (&kk)[S], int b, bool all) {
    float t[NC];
#pragma unroll
    for (int j = 0; j < S; ++j)
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        float x = q[j][h].x * kk[j].x;
        x = fmaf(q[j][h].y, kk[j].y, x);
        x = fmaf(q[j][h].z, kk[j].z, x);
        x = fmaf(q[j][h].w, kk[j].w, x);
        t[j * 4 + h] = x;
      }
    const float c = qsa_reduce_scatter<NC>(t, lane);
    const float c1 = __shfl_down_sync(0xffffffffu, c, 1 << HSH);
    const float c2 = __shfl_down_sync(0xffffffffu, c, 2 << HSH);
    const float c3 = __shfl_down_sync(0xffffffffu, c, 3 << HSH);
    if (writer && my_j < nr && (all || b < nb[my_j])) {
      float s = 0.f;
      s += fmaxf(0.f, c);
      s += fmaxf(0.f, c1);
      s += fmaxf(0.f, c2);
      s += fmaxf(0.f, c3);
      scores[static_cast<int64_t>(r0 + my_j) * d.max_blocks + b] = s / inv;
    }
  };
  int b = blockIdx.x * 8 + w;
  if (b < P) {
    float4 kn = key(b);
    for (; b < P; b += stride) {
      float4 kk[S];
#pragma unroll
      for (int j = 0; j < S; ++j) kk[j] = kn;
      if (b + stride < P) kn = key(b + stride);
      cells(kk, b, true);
    }
  }
  for (; b < nbmax; b += stride) {
    float4 kk[S];
#pragma unroll
    for (int j = 0; j < S; ++j) {
      kk[j] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (j < nr && b < nb[j]) kk[j] = *reinterpret_cast<const float4*>(pooled_of(rows, trows, anc, tr[j], p, rs, ql, b, d, sc) + 4 * lane);
    }
    cells(kk, b, false);
  }
}

// Launchers: v3 = today's pick (capped grid-stride above the cap, else the original grid); long = share3, 2-row groups for
// the 2-row bucket and 4-row groups above, with per-group CTA caps (240 for S=2, 160 for S=4).
inline int tree_qsa_long_rows(int R) { return R <= 2 ? 2 : 4; }
inline int tree_qsa_long_cap(int R) { return R <= 2 ? 240 : 160; }

// ---- Prefrontal AI LSA 2-stage Hierarchical Super-Block Indexer (VX_QSA_LSA=1 exact upper-bound, =2 coarse-to-fine top-Kc) ----
inline int vx_qsa_lsa_mode() {
  static const int m = [] {
    const char* s = std::getenv("VX_QSA_LSA");
    return (s && *s) ? std::atoi(s) : 0;
  }();
  return m;
}
inline int vx_qsa_lsa_kc() {
  static const int kc = [] {
    const char* s = std::getenv("VX_QSA_LSA_KC");
    return (s && *s) ? std::atoi(s) : 128;
  }();
  return kc;
}

inline constexpr int kLsaMaxLayers = 17;  // 0..15 main QSA layers, 16 reserved for MTP QSA layer
inline constexpr int kLsaMaxSb = 2048;      // up to 2048 super-blocks * 16 blocks * 4 tokens = 131,072 tokens
inline constexpr int kLsaMaxGroups = 16;

struct LsaDevState {
  int dev = -1;
  float* mu = nullptr;                 // [kLsaMaxLayers][kLsaMaxSb][128]
  float* rad = nullptr;                // [kLsaMaxLayers][kLsaMaxSb]
  int32_t* built_nc = nullptr;         // [2 * kLsaMaxLayers]: [0..N-1]=built_nc, [N..2N-1]=req_sig
  uint8_t* keep_mask = nullptr;        // [kLsaMaxGroups][kLsaMaxSb]
  unsigned long long* stats = nullptr; // [0]=total_sb, [1]=pruned_sb, [2]=exact_pruned_sb, [3]=windows

  LsaDevState() = default;
  LsaDevState(const LsaDevState&) = delete;
  LsaDevState& operator=(const LsaDevState&) = delete;
  ~LsaDevState() { release(); }

  void init() {
    if (vx_qsa_lsa_mode() <= 0 || mu) return;
    int cur = 0;
    VX_CK(cudaGetDevice(&cur));
    dev = cur;
    auto cleanup = [&]() {
      if (mu) { (void)cudaFree(mu); mu = nullptr; }
      if (rad) { (void)cudaFree(rad); rad = nullptr; }
      if (built_nc) { (void)cudaFree(built_nc); built_nc = nullptr; }
      if (keep_mask) { (void)cudaFree(keep_mask); keep_mask = nullptr; }
      if (stats) { (void)cudaFree(stats); stats = nullptr; }
      dev = -1;
    };
    try {
      VX_CK(cudaMalloc(&mu, static_cast<size_t>(kLsaMaxLayers) * kLsaMaxSb * 128 * sizeof(float)));
      VX_CK(cudaMalloc(&rad, static_cast<size_t>(kLsaMaxLayers) * kLsaMaxSb * sizeof(float)));
      VX_CK(cudaMalloc(&built_nc, static_cast<size_t>(kLsaMaxLayers) * 2 * sizeof(int32_t)));
      VX_CK(cudaMalloc(&keep_mask, static_cast<size_t>(kLsaMaxGroups) * kLsaMaxSb * sizeof(uint8_t)));
      VX_CK(cudaMalloc(&stats, 4 * sizeof(unsigned long long)));
      VX_CK(cudaMemset(built_nc, 0, static_cast<size_t>(kLsaMaxLayers) * 2 * sizeof(int32_t)));
      VX_CK(cudaMemset(keep_mask, 1, static_cast<size_t>(kLsaMaxGroups) * kLsaMaxSb * sizeof(uint8_t)));
      VX_CK(cudaMemset(stats, 0, 4 * sizeof(unsigned long long)));
    } catch (...) {
      cleanup();
      throw;
    }
  }

  void invalidate(cudaStream_t st = nullptr) noexcept {
    if (vx_qsa_lsa_mode() <= 0 || !built_nc || dev < 0) return;
    int orig = -1;
    const bool got = (cudaGetDevice(&orig) == cudaSuccess);
    if (!got) (void)cudaGetLastError();
    const bool switched = (!got || orig != dev);
    if (switched && cudaSetDevice(dev) != cudaSuccess) {
      (void)cudaGetLastError();
      return;
    }
    if (st) (void)cudaMemsetAsync(built_nc, 0, static_cast<size_t>(kLsaMaxLayers) * 2 * sizeof(int32_t), st);
    else (void)cudaMemset(built_nc, 0, static_cast<size_t>(kLsaMaxLayers) * 2 * sizeof(int32_t));
    if (got && switched) (void)cudaSetDevice(orig);
  }

  void report() noexcept {
    const int mode = vx_qsa_lsa_mode();
    if (mode <= 0 || !stats || dev < 0) return;
    int orig = -1;
    const bool got = (cudaGetDevice(&orig) == cudaSuccess);
    if (!got) (void)cudaGetLastError();
    const bool switched = (!got || orig != dev);
    if (switched && cudaSetDevice(dev) != cudaSuccess) {
      (void)cudaGetLastError();
      return;
    }
    unsigned long long h[4] = {0, 0, 0, 0};
    if (cudaMemcpy(h, stats, sizeof(h), cudaMemcpyDeviceToHost) == cudaSuccess && h[0] > 0) {
      const double pct = 100.0 * static_cast<double>(h[1]) / static_cast<double>(h[0]);
      const double epct = 100.0 * static_cast<double>(h[2]) / static_cast<double>(h[0]);
      std::fprintf(stderr, "[VX_QSA_LSA] dev=%d mode=%d kc=%d calls=%llu total_sb=%llu pruned_sb=%llu (%.2f%%) exact_ub_prunable=%llu (%.2f%%)\n",
                   dev, mode, vx_qsa_lsa_kc(), h[3], h[0], h[1], pct, h[2], epct);
      (void)cudaMemset(stats, 0, sizeof(h));
      (void)cudaMemset(built_nc, 0, static_cast<size_t>(kLsaMaxLayers) * 2 * sizeof(int32_t));
    }
    if (got && switched) (void)cudaSetDevice(orig);
  }

  void abandon() noexcept {
    mu = nullptr;
    rad = nullptr;
    built_nc = nullptr;
    keep_mask = nullptr;
    stats = nullptr;
    dev = -1;
  }

  void release() noexcept {
    if (!mu && !rad && !built_nc && !keep_mask && !stats) {
      dev = -1;
      return;
    }
    int orig = -1;
    const bool got = (cudaGetDevice(&orig) == cudaSuccess);
    if (!got) (void)cudaGetLastError();
    const bool switched = (dev >= 0 && (!got || orig != dev));
    if (!switched || cudaSetDevice(dev) == cudaSuccess) {
      if (mu) { (void)cudaFree(mu); mu = nullptr; }
      if (rad) { (void)cudaFree(rad); rad = nullptr; }
      if (built_nc) { (void)cudaFree(built_nc); built_nc = nullptr; }
      if (keep_mask) { (void)cudaFree(keep_mask); keep_mask = nullptr; }
      if (stats) { (void)cudaFree(stats); stats = nullptr; }
      if (got && switched) (void)cudaSetDevice(orig);
    } else {
      (void)cudaGetLastError();
    }
    dev = -1;
  }
};

__device__ __forceinline__ uint32_t lsa_f2k(float f) {
  const uint32_t b = __float_as_uint(f);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
__device__ __forceinline__ float lsa_k2f(uint32_t k) {
  return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}
__device__ __forceinline__ uint32_t lsa_kth_smem(const uint32_t* keys, int n, int k, uint32_t* hist, uint32_t* sh2) {
  const int tid = threadIdx.x;
  if (tid == 0) sh2[0] = 0u, sh2[1] = static_cast<uint32_t>(max(1, min(k, n)));
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - 8 * pass;
    const uint32_t mask_hi = pass == 0 ? 0u : (0xffffffffu << (shift + 8));
    for (int i = tid; i < 256; i += blockDim.x) hist[i] = 0u;
    __syncthreads();
    const uint32_t prefix = sh2[0];
    for (int b = tid; b < n; b += blockDim.x) {
      const uint32_t kk = keys[b];
      if ((kk & mask_hi) == prefix) atomicAdd(&hist[(kk >> shift) & 0xffu], 1u);
    }
    __syncthreads();
    if (tid == 0) {
      uint32_t acc = 0u, need = sh2[1];
      for (int v = 255; v >= 0; --v) {
        if (acc + hist[v] >= need) {
          sh2[0] = prefix | (static_cast<uint32_t>(v) << shift);
          sh2[1] = need - acc;
          break;
        }
        acc += hist[v];
      }
    }
    __syncthreads();
  }
  const uint32_t r = sh2[0];
  __syncthreads();
  return r;
}

// 1 CTA (256 threads = 8 warps): builds super-block centroids mu_c = (1/16) sum_{m=0..15} k_{16c+m} and radii r_c = max_m ||k_{16c+m} - mu_c||_2
__global__ void __launch_bounds__(256) qsa_lsa_build_sb_kernel(const TreeHdr* th, const TreeReq* treqs, const Row* rows,
                                                               const RequestSlot* slots, const TreeRow* trows, Pools p, int ql,
                                                               int cache_ql, Dims d, float* mu, float* rad, int32_t* built_nc) {
  if (th->n_req != 1 || cache_ql < 0 || cache_ql >= kLsaMaxLayers) return;
  const TreeReq tq = treqs[0];
  if (tq.count <= 0) return;
  const int r0 = tq.first;
  const int P = trows[r0].base / d.ix_ratio;
  const int per_page = d.page / d.ix_ratio; // 16 blocks per 64-token page
  if (per_page != 16) return;
  const int nc = min(P >> 4, kLsaMaxSb);
  const RequestSlot rs = slots[rows[r0].req];
  const int32_t req_sig = (rows[r0].req << 20) ^ (nc > 0 ? kern::page_of(p.block_table[rs.kv_table + ql * d.max_pages]) : 0);
  int old_nc = (built_nc[kLsaMaxLayers + cache_ql] == req_sig) ? built_nc[cache_ql] : 0;
  if (nc < old_nc) old_nc = 0;
  if (nc <= old_nc) return;
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  for (int c = old_nc + w; c < nc; c += 8) {
    const int page_id = kern::page_of(p.block_table[rs.kv_table + ql * d.max_pages + c]);
    const float* pk = p.pooled + ((static_cast<int64_t>(ql) * p.n_pages_total + page_id) * 16) * d.ix_dim;
    float4 sum4 = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int m = 0; m < 16; ++m) {
      const float4 v = *reinterpret_cast<const float4*>(pk + m * 128 + 4 * lane);
      sum4.x += v.x;
      sum4.y += v.y;
      sum4.z += v.z;
      sum4.w += v.w;
    }
    const float4 mu4 = make_float4(sum4.x * 0.0625f, sum4.y * 0.0625f, sum4.z * 0.0625f, sum4.w * 0.0625f);
    *reinterpret_cast<float4*>(mu + (static_cast<int64_t>(cache_ql) * kLsaMaxSb + c) * 128 + 4 * lane) = mu4;
    float rmax = 0.f;
#pragma unroll
    for (int m = 0; m < 16; ++m) {
      const float4 v = *reinterpret_cast<const float4*>(pk + m * 128 + 4 * lane);
      const float dx = v.x - mu4.x, dy = v.y - mu4.y, dz = v.z - mu4.z, dw = v.w - mu4.w;
      const float d2 = kern::group_sum<32>(dx * dx + dy * dy + dz * dz + dw * dw);
      rmax = fmaxf(rmax, sqrtf(d2));
    }
    if (lane == 0) rad[cache_ql * kLsaMaxSb + c] = rmax;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    built_nc[cache_ql] = nc;
    built_nc[kLsaMaxLayers + cache_ql] = req_sig;
  }
}

// Stage 1: evaluates super-block centroid similarity C(c) and exact upper bound U(c), selects active super-blocks into keep_mask
template <int S>
__global__ void __launch_bounds__(256) qsa_lsa_stage1_kernel(const TreeHdr* th, const TreeReq* treqs, const WindowHeader* hdr,
                                                             const Row* rows, const RequestSlot* slots, const TreeRow* trows,
                                                             Pools p, int ql, int cache_ql, const float* iq, Dims d, int groups,
                                                             const float* mu, const float* rad, uint8_t* keep_mask,
                                                             unsigned long long* stats, int mode, int kc) {
  __shared__ float s_cent[kLsaMaxSb];
  __shared__ float s_ub[kLsaMaxSb];
  __shared__ uint32_t s_key[kLsaMaxSb];
  __shared__ uint32_t hist[256], sh2[2];
  __shared__ float s_qn[S][4];
  __shared__ int s_seed[40];
  __shared__ int s_nseed;
  __shared__ uint32_t s_fkeys[640];

  const int bg = blockIdx.x;
  if (bg >= kLsaMaxGroups) return;
  const int qi = bg / groups, j0 = (bg % groups) * S;
  const TreeReq tq = treqs[qi];
  if (qi >= th->n_req || j0 >= tq.count) return;
  const int r0 = tq.first + j0, nr = min(S, min(tq.count - j0, hdr->n_rows - r0));
  if (nr <= 0) return;
  const int P = trows[r0].base / d.ix_ratio;
  const int nc = min(P >> 4, kLsaMaxSb);
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  uint8_t* mask = keep_mask + bg * kLsaMaxSb;
  if (cache_ql < 0 || cache_ql >= kLsaMaxLayers || th->n_req != 1 || P <= d.ix_top_blocks || nc <= 32 || ( d.page / d.ix_ratio ) != 16) {
    for (int c = tid; c < nc; c += blockDim.x) mask[c] = 1u;
    return;
  }

  float4 q[S][4];
#pragma unroll
  for (int j = 0; j < S; ++j) {
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      q[j][h] = (j < nr) ? *reinterpret_cast<const float4*>(iq + (static_cast<int64_t>(r0 + j) * 4 + h) * d.ix_dim + 4 * lane)
                         : make_float4(0.f, 0.f, 0.f, 0.f);
      if (w == 0) {
        const float n2 = kern::group_sum<32>(q[j][h].x * q[j][h].x + q[j][h].y * q[j][h].y + q[j][h].z * q[j][h].z + q[j][h].w * q[j][h].w);
        if (lane == 0) s_qn[j][h] = sqrtf(n2);
      }
    }
  }
  if (tid == 0) s_nseed = 0;
  __syncthreads();

  const float inv = 1.0f / sqrtf(static_cast<float>(d.ix_dim));
  const float* mu_l = mu + static_cast<int64_t>(cache_ql) * kLsaMaxSb * 128;
  const float* rad_l = rad + static_cast<int64_t>(cache_ql) * kLsaMaxSb;

  for (int c = w; c < nc; c += 8) {
    const float4 m4 = *reinterpret_cast<const float4*>(mu_l + c * 128 + 4 * lane);
    const float rc = rad_l[c];
    float c_best = 0.f, u_best = 0.f;
#pragma unroll
    for (int j = 0; j < S; ++j) {
      if (j >= nr) break;
      float cj = 0.f, uj = 0.f;
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        float dt = q[j][h].x * m4.x;
        dt = fmaf(q[j][h].y, m4.y, dt);
        dt = fmaf(q[j][h].z, m4.z, dt);
        dt = fmaf(q[j][h].w, m4.w, dt);
        dt = kern::group_sum<32>(dt);
        cj += fmaxf(0.f, dt);
        uj += fmaxf(0.f, dt + s_qn[j][h] * rc);
      }
      c_best = fmaxf(c_best, cj * inv);
      u_best = fmaxf(u_best, uj * inv);
    }
    if (lane == 0) {
      s_cent[c] = c_best;
      s_ub[c] = u_best;
      s_key[c] = lsa_f2k(c_best);
    }
  }
  __syncthreads();

  // Compute exact lower bound tau_lo from top 36 seed super-blocks (576 fine blocks >= 512)
  const int k_seed = min(36, nc);
  const float thr_seed = lsa_k2f(lsa_kth_smem(s_key, nc, k_seed, hist, sh2));
  for (int c = tid; c < nc; c += blockDim.x) {
    if (s_cent[c] >= thr_seed) {
      const int idx = atomicAdd(&s_nseed, 1);
      if (idx < 36) s_seed[idx] = c;
    }
  }
  __syncthreads();
  const int ns = min(s_nseed, 36);
  const RequestSlot rs = slots[rows[r0].req];
  const int n_fine = ns * 16;
  for (int fb = w; fb < n_fine; fb += 8) {
    const int c = s_seed[fb >> 4], m = fb & 15;
    const int page_id = kern::page_of(p.block_table[rs.kv_table + ql * d.max_pages + c]);
    const float4 k4 = *reinterpret_cast<const float4*>(p.pooled + ((static_cast<int64_t>(ql) * p.n_pages_total + page_id) * 16 + m) * 128 + 4 * lane);
    float s_min = 1e30f;
#pragma unroll
    for (int j = 0; j < S; ++j) {
      if (j >= nr) break;
      float sj = 0.f;
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        float dt = q[j][h].x * k4.x;
        dt = fmaf(q[j][h].y, k4.y, dt);
        dt = fmaf(q[j][h].z, k4.z, dt);
        dt = fmaf(q[j][h].w, k4.w, dt);
        dt = kern::group_sum<32>(dt);
        sj += fmaxf(0.f, dt);
      }
      s_min = fminf(s_min, sj * inv);
    }
    if (lane == 0) s_fkeys[fb] = lsa_f2k(s_min);
  }
  __syncthreads();
  const float tau_lo = (n_fine >= d.ix_top_blocks) ? lsa_k2f(lsa_kth_smem(s_fkeys, n_fine, d.ix_top_blocks, hist, sh2)) : 0.f;

  // For mode 2 (approximate coarse-to-fine top-Kc), find the Kc-th centroid threshold
  float thr_kc = 0.f;
  if (mode == 2) {
    const int k_keep = min(max(32, kc), nc);
    thr_kc = lsa_k2f(lsa_kth_smem(s_key, nc, k_keep, hist, sh2));
  }

  int pruned_cnt = 0, exact_pruned_cnt = 0;
  for (int c = tid; c < nc; c += blockDim.x) {
    const bool exact_prune = (s_ub[c] < tau_lo);
    bool keep = true;
    if (mode == 1) {
      keep = !exact_prune;
    } else if (mode == 2) {
      keep = (c < 4) || (c >= nc - 8) || (s_cent[c] >= thr_kc);
    }
    mask[c] = keep ? 1u : 0u;
    pruned_cnt += keep ? 0 : 1;
    exact_pruned_cnt += exact_prune ? 1 : 0;
  }
  pruned_cnt = kern::group_sum<32>(pruned_cnt);
  exact_pruned_cnt = kern::group_sum<32>(exact_pruned_cnt);
  if (ql == 0 && bg == 0) {
    if (lane == 0) {
      atomicAdd(&stats[1], static_cast<unsigned long long>(pruned_cnt));
      atomicAdd(&stats[2], static_cast<unsigned long long>(exact_pruned_cnt));
    }
    if (tid == 0) {
      atomicAdd(&stats[0], static_cast<unsigned long long>(nc));
      atomicAdd(&stats[3], 1ull);
    }
  }
}

template <int S>
__global__ void __launch_bounds__(256) tree_qsa_scores_share3_lsa_kernel(const TreeHdr* th, const TreeReq* treqs, const WindowHeader* hdr,
                                                                         const Row* rows, const RequestSlot* slots, const TreeRow* trows,
                                                                         const int32_t* anc, Pools p, int ql, const float* iq, Dims d,
                                                                         float* scores, Scratch sc, int groups, const uint8_t* keep_mask) {
  static_assert(S == 2 || S == 4, "rows per group");
  constexpr int NC = S * 4;
  constexpr int HSH = S == 4 ? 1 : 2, JSH = S == 4 ? 3 : 4;
  const int bg = blockIdx.y;
  const int qi = bg / groups, j0 = (bg % groups) * S;
  const TreeReq tq = treqs[qi];
  if (qi >= th->n_req || j0 >= tq.count) return;
  const int r0 = tq.first + j0, nr = min(S, min(tq.count - j0, hdr->n_rows - r0));
  if (nr <= 0) return;
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  int nb[S], nbmax = 0;
#pragma unroll
  for (int j = 0; j < S; ++j) {
    nb[j] = j < nr ? (rows[r0 + j].pos + 1) / d.ix_ratio : 0;
    nbmax = max(nbmax, nb[j]);
  }
  if (blockIdx.x * 8 + w >= nbmax) return;
  TreeRow tr[S];
  float4 q[S][4];
#pragma unroll
  for (int j = 0; j < S; ++j) {
    tr[j] = TreeRow{0, 0, -1, -1};
    q[j][0] = q[j][1] = q[j][2] = q[j][3] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (j < nr) {
      tr[j] = trows[r0 + j];
#pragma unroll
      for (int h = 0; h < 4; ++h)
        q[j][h] = *reinterpret_cast<const float4*>(iq + (static_cast<int64_t>(r0 + j) * 4 + h) * d.ix_dim + 4 * lane);
    }
  }
  const RequestSlot rs = slots[rows[r0].req];
  const int P = tr[0].base / d.ix_ratio, per_page = d.page / d.ix_ratio, stride = gridDim.x * 8;
  const int P_sb = (P & ~15);
  const uint8_t* mask = (bg < kLsaMaxGroups) ? (keep_mask + bg * kLsaMaxSb) : nullptr;
  const float inv = sqrtf(static_cast<float>(d.ix_dim));
  const int my_j = (lane >> JSH) & (S - 1);
  const bool writer = (lane & ((4 << HSH) - 1)) == 0;
  auto key = [&](int b) {
    const int page_id = kern::page_of(p.block_table[rs.kv_table + ql * d.max_pages + (b * d.ix_ratio) / d.page]);
    return *reinterpret_cast<const float4*>(p.pooled + ((static_cast<int64_t>(ql) * p.n_pages_total + page_id) * per_page + b % per_page) * d.ix_dim + 4 * lane);
  };
  auto cells = [&](const float4 (&kk)[S], int b, bool all) {
    float t[NC];
#pragma unroll
    for (int j = 0; j < S; ++j)
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        float x = q[j][h].x * kk[j].x;
        x = fmaf(q[j][h].y, kk[j].y, x);
        x = fmaf(q[j][h].z, kk[j].z, x);
        x = fmaf(q[j][h].w, kk[j].w, x);
        t[j * 4 + h] = x;
      }
    const float c = qsa_reduce_scatter<NC>(t, lane);
    const float c1 = __shfl_down_sync(0xffffffffu, c, 1 << HSH);
    const float c2 = __shfl_down_sync(0xffffffffu, c, 2 << HSH);
    const float c3 = __shfl_down_sync(0xffffffffu, c, 3 << HSH);
    if (writer && my_j < nr && (all || b < nb[my_j])) {
      float s = 0.f;
      s += fmaxf(0.f, c);
      s += fmaxf(0.f, c1);
      s += fmaxf(0.f, c2);
      s += fmaxf(0.f, c3);
      scores[static_cast<int64_t>(r0 + my_j) * d.max_blocks + b] = s / inv;
    }
  };
  int b = blockIdx.x * 8 + w;
  for (; b < P; b += stride) {
    const int sb = b >> 4;
    if (b < P_sb && sb < kLsaMaxSb && mask && mask[sb] == 0u) {
      if (writer && my_j < nr) scores[static_cast<int64_t>(r0 + my_j) * d.max_blocks + b] = 0.0f;
      continue;
    }
    const float4 kn = key(b);
    float4 kk[S];
#pragma unroll
    for (int j = 0; j < S; ++j) kk[j] = kn;
    cells(kk, b, true);
  }
  for (; b < nbmax; b += stride) {
    float4 kk[S];
#pragma unroll
    for (int j = 0; j < S; ++j) {
      kk[j] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (j < nr && b < nb[j]) kk[j] = *reinterpret_cast<const float4*>(pooled_of(rows, trows, anc, tr[j], p, rs, ql, b, d, sc) + 4 * lane);
    }
    cells(kk, b, false);
  }
}

inline void tree_qsa_scores_v3_launch(int R, const WindowHeader* hdr, const Row* rows, const RequestSlot* slots, const TreeRow* trows,
                                      const int32_t* anc, const Pools& p, int ql, const float* iq, const Dims& d, float* scores,
                                      const Scratch& sc, cudaStream_t st) {
  if (const int gx = (d.max_blocks + 7) / 8, cap = kern::qsa_score_cap(R); d.ix_heads == 4 && gx > cap)
    tree_qsa_scores_fast_kernel<1><<<dim3(cap, R), 256, 0, st>>>(hdr, rows, slots, trows, anc, p, ql, iq, d, scores, sc);
  else
    tree_qsa_scores_kernel<<<dim3(gx, R), 256, 0, st>>>(hdr, rows, slots, trows, anc, p, ql, iq, d, scores, sc);
}
inline void tree_qsa_scores_long_launch(int R, int max_req, const TreeHdr* th, const TreeReq* tq, const WindowHeader* hdr, const Row* rows,
                                        const RequestSlot* slots, const TreeRow* trows, const int32_t* anc, const Pools& p, int ql,
                                        const float* iq, const Dims& d, float* scores, const Scratch& sc, cudaStream_t st,
                                        bool is_mtp = false, bool allow_lsa = true, const LsaDevState* ls = nullptr) {
  const int S = tree_qsa_long_rows(R), g = (R + S - 1) / S, gx = (d.max_blocks + 7) / 8;
  const dim3 grid(std::min(gx, tree_qsa_long_cap(R)), max_req * g);
  const int lsa = allow_lsa ? vx_qsa_lsa_mode() : 0;
  if (lsa > 0 && ls && ls->mu && d.ix_heads == 4 && d.ix_dim == 128 && (d.page / d.ix_ratio) == 16) {
    const int cache_ql = is_mtp ? (kLsaMaxLayers - 1) : (ql < kLsaMaxLayers - 1 ? ql : -1);
    qsa_lsa_build_sb_kernel<<<1, 256, 0, st>>>(th, tq, rows, slots, trows, p, ql, cache_ql, d, ls->mu, ls->rad, ls->built_nc);
    if (S == 2) {
      qsa_lsa_stage1_kernel<2><<<max_req * g, 256, 0, st>>>(th, tq, hdr, rows, slots, trows, p, ql, cache_ql, iq, d, g, ls->mu, ls->rad, ls->keep_mask, ls->stats, lsa, vx_qsa_lsa_kc());
      tree_qsa_scores_share3_lsa_kernel<2><<<grid, 256, 0, st>>>(th, tq, hdr, rows, slots, trows, anc, p, ql, iq, d, scores, sc, g, ls->keep_mask);
    } else {
      qsa_lsa_stage1_kernel<4><<<max_req * g, 256, 0, st>>>(th, tq, hdr, rows, slots, trows, p, ql, cache_ql, iq, d, g, ls->mu, ls->rad, ls->keep_mask, ls->stats, lsa, vx_qsa_lsa_kc());
      tree_qsa_scores_share3_lsa_kernel<4><<<grid, 256, 0, st>>>(th, tq, hdr, rows, slots, trows, anc, p, ql, iq, d, scores, sc, g, ls->keep_mask);
    }
    return;
  }
  if (S == 2) tree_qsa_scores_share3_kernel<2><<<grid, 256, 0, st>>>(th, tq, hdr, rows, slots, trows, anc, p, ql, iq, d, scores, sc, g);
  else tree_qsa_scores_share3_kernel<4><<<grid, 256, 0, st>>>(th, tq, hdr, rows, slots, trows, anc, p, ql, iq, d, scores, sc, g);
}

// Start-up threshold of the long class (measured at start-up, not fixed): for each bucket R >= 2 (with ix_heads 4, ix_dim 128) the
// smallest probe context from which share3 beats the v3 pick by >= 3 % at every larger probe. Synthetic keys: one request of
// R rows at base = probe (row 0 certain, the others scratch rows through the ancestor chain, as the pass tables), probes
// 2K, 3K, 4K, 6K, 8K, 12K, 16K, 24K, 32K up to the max context; above 32K the 32K verdict holds (share3's lead grows with the
// prefix). Each launch after an 8 MB write that pushes the keys out of L2 (between two QSA layers the engine streams other
// weights); 8 such pairs between two events less 8 writes alone, median of 5. Temporary VRAM ~13 MB (keys of 32K positions,
// the flush buffer, tables), freed before return.
// Returns R -> first position of the class (INT_MAX = never) and one log line.
struct QsaLongCal {
  std::map<int, int> min_pos;
  std::string log;
};
inline QsaLongCal tree_qsa_long_calibrate(const Dims& D, const std::vector<int>& buckets, int max_req, cudaStream_t st) {
  QsaLongCal out;
  if (D.ix_heads != 4 || D.ix_dim != 128 || D.max_blocks <= 0) { out.log = "qsa long: off (indexer shape)"; return out; }
  const int RM = 8, NSLOT = 16, per_page = D.page / D.ix_ratio, max_ctx = D.max_blocks * D.ix_ratio;
  const int cmax = std::min(max_ctx, 32768), npages = (cmax + D.page - 1) / D.page + 1;
  const size_t n_pool = static_cast<size_t>(npages) * per_page * D.ix_dim, n_flush = size_t{8} << 20;
  float *pool = nullptr, *scr = nullptr, *iq = nullptr, *sco = nullptr;
  char* flush = nullptr;
  int32_t *bt = nullptr, *anc = nullptr;
  Row* rows = nullptr; TreeRow* trow = nullptr; TreeHdr* th = nullptr; TreeReq* tq = nullptr; WindowHeader* hdr = nullptr;
  RequestSlot* slots = nullptr;
  cudaEvent_t e0 = nullptr, e1 = nullptr;
  bool ok = cudaMalloc(&pool, n_pool * 4) == cudaSuccess && cudaMalloc(&scr, static_cast<size_t>(NSLOT) * D.ix_dim * 4) == cudaSuccess &&
            cudaMalloc(&iq, static_cast<size_t>(RM) * 4 * D.ix_dim * 4) == cudaSuccess &&
            cudaMalloc(&sco, static_cast<size_t>(RM) * D.max_blocks * 4) == cudaSuccess && cudaMalloc(&flush, n_flush) == cudaSuccess &&
            cudaMalloc(&bt, static_cast<size_t>(npages) * 4) == cudaSuccess && cudaMalloc(&anc, RM * RM * 4) == cudaSuccess &&
            cudaMalloc(&rows, RM * sizeof(Row)) == cudaSuccess && cudaMalloc(&trow, RM * sizeof(TreeRow)) == cudaSuccess &&
            cudaMalloc(&th, sizeof(TreeHdr)) == cudaSuccess && cudaMalloc(&tq, std::max(max_req, 1) * sizeof(TreeReq)) == cudaSuccess &&
            cudaMalloc(&hdr, sizeof(WindowHeader)) == cudaSuccess && cudaMalloc(&slots, sizeof(RequestSlot)) == cudaSuccess &&
            cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess;
  std::vector<int> probes;
  for (int c : {2048, 3072, 4096, 6144, 8192, 12288, 16384, 24576, 32768})
    if (c + RM + 1 <= cmax) probes.push_back(c);
  std::string tab;
  if (ok && !probes.empty()) {
    std::vector<int32_t> hb(npages);
    for (int i = 0; i < npages; ++i) hb[i] = static_cast<int32_t>((static_cast<int64_t>(i) * 37) % npages);
    ok = cudaMemcpy(bt, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaMemset(pool, 0x3c, n_pool * 4) == cudaSuccess && cudaMemset(scr, 0x3c, static_cast<size_t>(NSLOT) * D.ix_dim * 4) == cudaSuccess &&
         cudaMemset(iq, 0x3c, static_cast<size_t>(RM) * 4 * D.ix_dim * 4) == cudaSuccess && cudaMemset(tq, 0, std::max(max_req, 1) * sizeof(TreeReq)) == cudaSuccess;
    const RequestSlot rs{0, 0, 0, 0};
    ok = ok && cudaMemcpy(slots, &rs, sizeof(rs), cudaMemcpyHostToDevice) == cudaSuccess;
    Pools p;
    p.pooled = pool;
    p.block_table = bt;
    p.n_pages_total = npages;
    p.n_qsa = 1;
    Scratch sc;
    sc.n_slots = NSLOT;
    sc.pooled = scr;
    Dims d = D;
    d.max_pages = npages;  // kernels index block_table[ql * max_pages + page] with ql = 0 and pages < npages
    for (int R : buckets) {
      if (R < 2 || R > RM || out.min_pos.count(R)) continue;
      std::vector<double> t3, tl;
      for (int base : probes) {
        std::vector<Row> hr(RM, Row{0, 0, 0, -1, 0, 0u});
        std::vector<TreeRow> htr(RM, TreeRow{0, 0, -1, -1});
        std::vector<int32_t> ha(RM * RM, 0);
        int ao = 0;
        for (int j = 0; j < R; ++j) {
          hr[j] = Row{0, base + j, j, j - 1, 0, j == 0 ? exec::kRowCommit : 0u};
          htr[j] = TreeRow{base, ao, j == 0 ? -1 : j - 1, -1};
          for (int t = base; t <= base + j; ++t) ha[ao++] = t - base;
        }
        const TreeReq hq{0, R, 1, 0};
        const TreeHdr hh{1, NSLOT, 0, 0.f};
        WindowHeader hw{};
        hw.n_rows = R;
        ok = ok && cudaMemcpy(rows, hr.data(), RM * sizeof(Row), cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(trow, htr.data(), RM * sizeof(TreeRow), cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(anc, ha.data(), ha.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(tq, &hq, sizeof(hq), cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(th, &hh, sizeof(hh), cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(hdr, &hw, sizeof(hw), cudaMemcpyHostToDevice) == cudaSuccess;
        if (!ok) break;
        // kind 0 = the flush writes alone, 1 = flush + v3, 2 = flush + long; NB pairs between two events (the ~1 us event
        // step and the launch gaps spread over NB), the kernel's time = (kind - flush alone) / NB; median of 5
        constexpr int NB = 8;
        double tk[3];
        for (int kind = 0; kind < 3; ++kind) {
          std::vector<float> ts;
          for (int rep = 0; rep < 5; ++rep) {
            cudaEventRecord(e0, st);
            for (int i = 0; i < NB; ++i) {
              cudaMemsetAsync(flush, rep * NB + i, n_flush, st);
              if (kind == 1) tree_qsa_scores_v3_launch(R, hdr, rows, slots, trow, anc, p, 0, iq, d, sco, sc, st);
              if (kind == 2) tree_qsa_scores_long_launch(R, max_req, th, tq, hdr, rows, slots, trow, anc, p, 0, iq, d, sco, sc, st, false, false);
            }
            cudaEventRecord(e1, st);
            float ms = 0.f;
            ok = ok && cudaEventSynchronize(e1) == cudaSuccess && cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess;
            ts.push_back(ms * 1000.f / NB);
          }
          std::sort(ts.begin(), ts.end());
          tk[kind] = ts[ts.size() / 2];
        }
        t3.push_back(tk[1] - tk[0]);
        tl.push_back(tk[2] - tk[0]);
        if (!ok) break;
      }
      if (!ok) break;
      int from = INT_MAX;
      for (int k = static_cast<int>(probes.size()) - 1; k >= 0 && tl[k] < 0.97 * t3[k]; --k) from = probes[k];
      out.min_pos[R] = from;
      char buf[96];
      std::snprintf(buf, sizeof(buf), " R%d >= %s", R, from == INT_MAX ? "never" : std::to_string(from).c_str());
      out.log += buf;
      for (size_t k = 0; k < probes.size(); ++k) {
        std::snprintf(buf, sizeof(buf), "%s%d:%.1f/%.1f", k ? " " : " (", probes[k], t3[k], tl[k]);
        tab += k ? buf : (std::string(" R") + std::to_string(R) + buf);
      }
      tab += ")";
    }
  }
  if (!ok) {
    out.min_pos.clear();
    out.log = "qsa long: off (calibration failed)";
    cudaGetLastError();
  } else {
    out.log = "qsa long: first position" + out.log + " | probes us v3/long:" + tab;
  }
  for (void* q : {static_cast<void*>(pool), static_cast<void*>(scr), static_cast<void*>(iq), static_cast<void*>(sco),
                  static_cast<void*>(flush), static_cast<void*>(bt), static_cast<void*>(anc), static_cast<void*>(rows),
                  static_cast<void*>(trow), static_cast<void*>(th), static_cast<void*>(tq), static_cast<void*>(hdr), static_cast<void*>(slots)})
    if (q) cudaFree(q);
  if (e0) cudaEventDestroy(e0);
  if (e1) cudaEventDestroy(e1);
  return out;
}

}  // namespace vx::spec::dev
