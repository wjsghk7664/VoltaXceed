#pragma once
// Expert gate / up 4-row group "lane layout": RAM, link, and VRAM all hold this layout, and the loader
// writes it
// once). A byte permutation of each gate / up matrix in groups of 4 rows (16-B aligned groups, no padding: 4 x the row
// bytes): lane words W[row i][word j][lane t] of 16 B (a 16-lane subwarp reads 256 contiguous bytes per word), then tails
// field by field over the 4 rows. Lane t takes items j = 0..4 of the row (superblock h + {0,4,8,2,6}[j], h = t / 8, slot
// u = t % 8 inside the block: gulop's gop_raw5 order); the lane-pair scale byte (IQ3_S) and the half's d (8 lanes) go to
// tails once. Every byte of the original rows appears exactly once. The bits of the fields are the GGUF block's.
//
//   IQ3_S  (21, block 110: d 0, qs 2, qh 66, signs 74, scales 106): lane chunk 64 B = q (qs 8 B at 8u) 8j, signs (4 B at
//          4u) 40 + 4j, qh (1 B at u) items 0-3 at 60 + j; tails qh4 4096 + 16i + t, sc (scales[u / 2]) 4160 + 40i +
//          5(4h + u / 2) + j, d 4320 + 20i + 10h + 2j; group 4400 B
//   IQ2_S  (22, block 82: d 0, qs 2 (grid 0-31, signs 32-63), qh 66, scales 74): lane chunk 48 B = qs (4 B at 4u) 4j, sg
//          (4 B at 32 + 4u) 20 + 4j, qh (1 B at u) items 0-3 at 40 + j, sc (scales[u]) items 0-3 at 44 + j; tails
//          (qh4, sc4) 3072 + 32i + 2t, d 3200 + 20i + 10h + 2j; group 3280 B
//   IQ3_XXS(18, block 98: d 0, qs 2 (grid 0-63, aux 64-95)): lane chunk 48 B = q (8 B at 8u) 8j, aux (4 B at 64 + 4u)
//          items 0-1 at 40 + 4j; tails aux 2-3 3072 + 128i + 8t + 4(j - 2), aux 4 3584 + 64i + 4t, d 3840 + 20i + 10h + 2j;
//          group 3920 B
//
// Host and device: to_lane_group (4 canonical rows -> 1 group), canonical_row (1 row back from a lane matrix, for the
// consumers that keep their row decoders), to_lane_matrix / to_lane_blob (host). The hot gate / up kernel (hc3 gulop)
// reads the lane words directly (hc3_expert.cuh, LANE = true).
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <vector>

#if defined(__CUDACC__)
#define VX_LANE_HD __host__ __device__
#else
#define VX_LANE_HD
#endif

namespace vx::kern::lane {

// Layout type mark: a lane-laid gate / up
// tensor carries its own GGUF type number in the internal band 48-63 (NL3 uses 51-53, below). Readers pick
// their path by the type; a reader without an L4 case fails loudly (no silent misread). The block bytes are the base
// type's; a row's start is valid only per 4-row group.
inline constexpr int kIQ3_XXS_L4 = 48, kIQ3_S_L4 = 49, kIQ2_S_L4 = 50;
VX_LANE_HD constexpr bool is_lane(int type) { return type == kIQ3_XXS_L4 || type == kIQ3_S_L4 || type == kIQ2_S_L4; }
VX_LANE_HD constexpr int base(int type) { return type == kIQ3_XXS_L4 ? 18 : type == kIQ3_S_L4 ? 21 : type == kIQ2_S_L4 ? 22 : type; }
VX_LANE_HD constexpr int lane_type(int base_type) { return base_type == 18 ? kIQ3_XXS_L4 : base_type == 21 ? kIQ3_S_L4 : base_type == 22 ? kIQ2_S_L4 : base_type; }
// NL3 gate / up: stored only in 4-row groups of this kind, so the
// type itself is the mark and there is no base type: is_lane() is false, base() returns it unchanged and canonical_row /
// canon_cells do not serve it. Readers decode it with quant/nl3.h or fail loudly.
inline constexpr int kNL3_32 = 51, kNL3_16 = 52, kNL3_8 = 53;
VX_LANE_HD constexpr bool is_nl3(int type) { return type == kNL3_32 || type == kNL3_16 || type == kNL3_8; }
// NL4 gate / up (types 56-57): 4-bit 16-level non-linear codebook stored directly in 4-row L4 lane layout (quant/nl4.h).
inline constexpr int kNL4_32 = 56, kNL4_16 = 57;
VX_LANE_HD constexpr bool is_nl4(int type) { return type == kNL4_32 || type == kNL4_16; }
// VX_EXP_LANE_LAYOUT: auto (-1, default: enabled on GPU-dominant stages with fv >= 0.45),
// 0 = disabled, 1 = force on non-SSD stages, >=2 = force on all stages including S5 Tier.
inline std::atomic<bool>& disable_lane_layout() {
  static std::atomic<bool> off{false};
  return off;
}
inline int lane_layout_mode() {
  const char* e = std::getenv("VX_EXP_LANE_LAYOUT");
  if (!e || !*e || std::strcmp(e, "auto") == 0 || std::strcmp(e, "AUTO") == 0) return -1;
  if (e[0] == '0' && e[1] == '\0') return 0;
  return std::atoi(e);
}
inline bool convert_at_load(bool stage_allow = true) {
  if (!stage_allow || disable_lane_layout().load(std::memory_order_acquire)) return false;
  return lane_layout_mode() != 0;
}
// the base types with a lane layout (the helpers below take base types)
VX_LANE_HD constexpr bool served(int type) { return type == 18 || type == 21 || type == 22; }
VX_LANE_HD constexpr int block_bytes(int type) { return type == 21 ? 110 : type == 22 ? 82 : 98; }
VX_LANE_HD constexpr int nw(int type) { return type == 21 ? 4 : 3; }
VX_LANE_HD constexpr int group_bytes(int type) { return type == 21 ? 4400 : type == 22 ? 3280 : 3920; }
// tails (byte offsets inside a group)
VX_LANE_HD constexpr int dd(int type) { return type == 21 ? 4320 : type == 22 ? 3200 : 3840; }
inline constexpr int kQh4 = 4096, kSc = 4160;   // IQ3_S
inline constexpr int kQ4 = 3072;                // IQ2_S
inline constexpr int kA2 = 3072, kA4 = 3584;    // IQ3_XXS
VX_LANE_HD constexpr int item_off(int j) { return j == 0 ? 0 : j == 1 ? 4 : j == 2 ? 8 : j == 3 ? 2 : 6; }

// every piece of lane t's 5 items in row i of a group: f(canonical offset in the row, offset in the group, bytes).
// The rows are K = 2560 wide (10 superblocks); pieces never cross a 16-B lane word.
// for_item_pieces: item j only (superblock h + item_off(j), slot u: exactly the fields of that 32-value group)
template <class F>
VX_LANE_HD inline void for_item_pieces(int type, int i, int t, int j, F&& f) {
  const int h = t >> 3, u = t & 7, nwv = nw(type), blk = block_bytes(type);
  auto chunk = [&](int o) { return ((i * nwv + (o >> 4)) * 16 + t) * 16 + (o & 15); };
  {
    const int cb = (h + item_off(j)) * blk;  // the item's superblock in the row
    f(cb + 0, dd(type) + i * 20 + h * 10 + 2 * j, 2);  // d (the half's 8 lanes write the same 2 bytes)
    if (type == 21) {
      f(cb + 2 + 8 * u, chunk(8 * j), 8);                        // qs: q0 q1
      f(cb + 74 + 4 * u, chunk(40 + 4 * j), 4);                  // signs
      f(cb + 66 + u, j < 4 ? chunk(60 + j) : kQh4 + i * 16 + t, 1);  // qh
      f(cb + 106 + (u >> 1), kSc + i * 40 + 5 * (4 * h + (u >> 1)) + j, 1);  // scales (the lane pair writes the same byte)
    } else if (type == 22) {
      f(cb + 2 + 4 * u, chunk(4 * j), 4);                        // qs (grid low bytes)
      f(cb + 2 + 32 + 4 * u, chunk(20 + 4 * j), 4);              // signs
      f(cb + 66 + u, j < 4 ? chunk(40 + j) : kQ4 + i * 32 + 2 * t, 1);      // qh
      f(cb + 74 + u, j < 4 ? chunk(44 + j) : kQ4 + i * 32 + 2 * t + 1, 1);  // scales
    } else {
      f(cb + 2 + 8 * u, chunk(8 * j), 8);                        // qs: q0 q1
      f(cb + 2 + 64 + 4 * u, j < 2 ? chunk(40 + 4 * j) : j < 4 ? kA2 + i * 128 + 8 * t + 4 * (j - 2) : kA4 + i * 64 + 4 * t, 4);  // aux
    }
  }
}
template <class F>
VX_LANE_HD inline void for_each_piece(int type, int i, int t, F&& f) {
  for (int j = 0; j < 5; ++j) for_item_pieces(type, i, t, j, f);
}
VX_LANE_HD inline void copy_bytes(uint8_t* d, const uint8_t* s, int n) {
  for (int k = 0; k < n; ++k) d[k] = s[k];
}
// 4 canonical rows (row bytes rb apart) -> one lane group
VX_LANE_HD inline void to_lane_group(int type, const uint8_t* canon4, int64_t rb, uint8_t* group) {
  for (int i = 0; i < 4; ++i)
    for (int t = 0; t < 16; ++t)
      for_each_piece(type, i, t, [&](int co, int lo, int n) { copy_bytes(group + lo, canon4 + i * rb + co, n); });
}
// canonical row r of a lane matrix (rows of rb bytes, groups of group_bytes) -> row_out (rb bytes)
VX_LANE_HD inline void canonical_row(int type, const uint8_t* lane_mat, int r, uint8_t* row_out) {
  const uint8_t* gb = lane_mat + static_cast<int64_t>(r >> 2) * group_bytes(type);
  const int i = r & 3;
  for (int t = 0; t < 16; ++t)
    for_each_piece(type, i, t, [&](int co, int lo, int n) { copy_bytes(row_out + co, gb + lo, n); });
}
#if defined(__CUDACC__)
// Fast vectorized device staging of one 4-row L4 lane group (gb, 16B-aligned) for superblock ch into canonical shared memory
// row dst = sw + (r0 + li) * NWS. Bit-identical to for_item_pieces + copy_bytes, but uses coalesced 8B/4B/2B __ldg loads.
template <int T>
__device__ __forceinline__ void stage_l4_group_smem(const uint8_t* gb, int li, int lu, int lt, int lj, uint8_t* dst) {
  static_assert(T == 18 || T == 21 || T == 22, "L4 staging only defined for IQ3_XXS/IQ3_S/IQ2_S");
  const int h = lt >> 3;
  constexpr int nwv = nw(T);
  auto chunk = [&](int o) { return ((li * nwv + (o >> 4)) * 16 + lt) * 16 + (o & 15); };
  if (lu == 0) {
    *reinterpret_cast<uint16_t*>(dst) = __ldg(reinterpret_cast<const uint16_t*>(gb + dd(T) + li * 20 + h * 10 + 2 * lj));
  }
  if constexpr (T == 18) {  // IQ3_XXS: qs 8B @ 2+8u, aux 4B @ 66+4u
    const uint64_t qv = __ldg(reinterpret_cast<const uint64_t*>(gb + chunk(8 * lj)));
    const int aux_lo = lj < 2 ? chunk(40 + 4 * lj) : (lj < 4 ? kA2 + li * 128 + 8 * lt + 4 * (lj - 2) : kA4 + li * 64 + 4 * lt);
    const uint32_t av = __ldg(reinterpret_cast<const uint32_t*>(gb + aux_lo));
    uint8_t* qd = dst + 2 + 8 * lu;
    *reinterpret_cast<uint16_t*>(qd + 0) = static_cast<uint16_t>(qv);
    *reinterpret_cast<uint32_t*>(qd + 2) = static_cast<uint32_t>(qv >> 16);
    *reinterpret_cast<uint16_t*>(qd + 6) = static_cast<uint16_t>(qv >> 48);
    uint8_t* ad = dst + 66 + 4 * lu;
    *reinterpret_cast<uint16_t*>(ad + 0) = static_cast<uint16_t>(av);
    *reinterpret_cast<uint16_t*>(ad + 2) = static_cast<uint16_t>(av >> 16);
  } else if constexpr (T == 21) {  // IQ3_S: qs 8B @ 2+8u, signs 4B @ 74+4u, qh 1B @ 66+u, scales 1B @ 106+(u>>1)
    const uint64_t qv = __ldg(reinterpret_cast<const uint64_t*>(gb + chunk(8 * lj)));
    const uint32_t sv = __ldg(reinterpret_cast<const uint32_t*>(gb + chunk(40 + 4 * lj)));
    const uint8_t qh = __ldg(gb + (lj < 4 ? chunk(60 + lj) : kQh4 + li * 16 + lt));
    const uint8_t sc = ((lu & 1) == 0) ? __ldg(gb + kSc + li * 40 + 5 * (4 * h + (lu >> 1)) + lj) : 0u;
    uint8_t* qd = dst + 2 + 8 * lu;
    *reinterpret_cast<uint16_t*>(qd + 0) = static_cast<uint16_t>(qv);
    *reinterpret_cast<uint32_t*>(qd + 2) = static_cast<uint32_t>(qv >> 16);
    *reinterpret_cast<uint16_t*>(qd + 6) = static_cast<uint16_t>(qv >> 48);
    uint8_t* sd = dst + 74 + 4 * lu;
    *reinterpret_cast<uint16_t*>(sd + 0) = static_cast<uint16_t>(sv);
    *reinterpret_cast<uint16_t*>(sd + 2) = static_cast<uint16_t>(sv >> 16);
    dst[66 + lu] = qh;
    if ((lu & 1) == 0) dst[106 + (lu >> 1)] = sc;
  } else {  // IQ2_S (22): qs 4B @ 2+4u, signs 4B @ 34+4u, qh 1B @ 66+u, scales 1B @ 74+u
    const uint32_t qv = __ldg(reinterpret_cast<const uint32_t*>(gb + chunk(4 * lj)));
    const uint32_t sv = __ldg(reinterpret_cast<const uint32_t*>(gb + chunk(20 + 4 * lj)));
    const uint8_t qh = __ldg(gb + (lj < 4 ? chunk(40 + lj) : kQ4 + li * 32 + 2 * lt));
    const uint8_t sc = __ldg(gb + (lj < 4 ? chunk(44 + lj) : kQ4 + li * 32 + 2 * lt + 1));
    uint8_t* qd = dst + 2 + 4 * lu;
    *reinterpret_cast<uint16_t*>(qd + 0) = static_cast<uint16_t>(qv);
    *reinterpret_cast<uint16_t*>(qd + 2) = static_cast<uint16_t>(qv >> 16);
    uint8_t* sd = dst + 34 + 4 * lu;
    *reinterpret_cast<uint16_t*>(sd + 0) = static_cast<uint16_t>(sv);
    *reinterpret_cast<uint16_t*>(sd + 2) = static_cast<uint16_t>(sv >> 16);
    dst[66 + lu] = qh;
    dst[74 + lu] = sc;
  }
}

// nn rows (nn % 4 == 0) of a lane matrix (lane_rows = their first group) back to canonical rows of rb bytes in dst, by the
// thread block (block-strided over (row, lane); no barrier inside - the caller syncs). dst must be global memory if a
// reader of the rows uses __ldg (deq32 does; local memory is invalid for __ldg). For the S3
// fallback, which stages chunk rows into VRAM first.
__device__ inline void canon_rows_block(int type, const uint8_t* lane_rows, int nn, int64_t rb, uint8_t* dst) {
  for (int q = threadIdx.x; q < nn * 16; q += blockDim.x) {
    const int r = q >> 4, t = q & 15;
    const uint8_t* gb = lane_rows + static_cast<int64_t>(r >> 2) * group_bytes(type);
    for_each_piece(type, r & 3, t, [&](int co, int lo, int n) { copy_bytes(dst + r * rb + co, gb + lo, n); });
  }
}
#endif
// host: a whole matrix (rows % 4 == 0)
inline void to_lane_matrix(int type, const uint8_t* canon, uint8_t* lane, int rows, int64_t rb) {
  for (int q = 0; q < rows / 4; ++q) to_lane_group(type, canon + static_cast<int64_t>(4 * q) * rb, rb, lane + static_cast<int64_t>(q) * group_bytes(type));
}
// host: gate and up of one blob in place ([gate | up | down], matrix bytes = slab, rows 640); tmp holds one matrix. type =
// the base type (the loader then writes lane_type(type) for the tensor)
inline void to_lane_blob(int type, uint8_t* blob, int64_t slab, int rows, std::vector<uint8_t>& tmp) {
  if (!served(type)) return;
  const int64_t rb = slab / rows;
  tmp.resize(static_cast<size_t>(slab));
  for (int m = 0; m < 2; ++m) {
    uint8_t* mat = blob + m * slab;
    std::memcpy(tmp.data(), mat, static_cast<size_t>(slab));
    to_lane_matrix(type, tmp.data(), mat, rows, rb);
  }
}

struct CanonBuf {
  uint8_t* buf = nullptr;
  uint64_t* cells = nullptr;
  int max_cells = 0;
  int64_t max_slab = 0;
};

#if defined(__CUDACC__)
// ---- the readers that keep their row decoders (v4 / v2 / v3 / S1 gate_up; the same tool serves fallback and pf_gemm):
// canon_cells writes the gate / up of the window's cells back to GGUF rows in a device scratch (cell c at c x 2 slab)
// and returns the remapped cell pointers (0 stays 0: CPU-lane cells). Functional fallback for exact / reproducible modes, not fast.
// Production paths pass an owner-local CanonBuf allocated before graph capture; standalone callers use the per-device scratch.
template <int TYPE>
__global__ void canon_cells_kernel(const uint64_t* cell_in, int64_t slab, int rows, uint8_t* scratch, uint64_t* cell_out) {
  const int c = blockIdx.y;
  const uint64_t src = cell_in[c];
  if (blockIdx.x == 0 && threadIdx.x == 0) cell_out[c] = src ? reinterpret_cast<uint64_t>(scratch + c * 2 * slab) : 0;
  if (!src) return;
  const int id = blockIdx.x * blockDim.x + threadIdx.x;  // (matrix, row, lane)
  if (id >= 2 * rows * 16) return;
  const int t = id & 15, rr = id >> 4, m = rr / rows, r = rr - m * rows;
  const int64_t rb = slab / rows;
  const uint8_t* gb = reinterpret_cast<const uint8_t*>(src) + m * slab + static_cast<int64_t>(r >> 2) * group_bytes(TYPE);
  uint8_t* row = scratch + c * 2 * slab + m * slab + r * rb;
  for_each_piece(TYPE, r & 3, t, [&](int co, int lo, int n) { copy_bytes(row + co, gb + lo, n); });
}
struct CanonScratch {
  std::mutex mu;
  uint8_t* buf = nullptr;
  uint64_t* cells = nullptr;
  int max_cells = 0;
  int64_t max_slab = 0;
  int refs = 0;
  std::vector<void*> retired;  // old allocations kept alive while refs > 0 so captured graphs never UAF
};
inline CanonScratch& canon_scratch_for(int dev) {
  static CanonScratch s[64];
  return s[dev & 63];
}
inline CanonScratch& canon_scratch() {
  int dev = 0;
  (void)cudaGetDevice(&dev);
  return canon_scratch_for(dev);
}
inline void prepare_canon_locked(CanonScratch& s, int max_cells, int64_t max_slab) {
  if (max_cells <= 0 || max_slab <= 0)
    throw std::runtime_error("lane::prepare_canon: invalid dimensions");
  if (s.buf && max_cells <= s.max_cells && max_slab <= s.max_slab) return;
  const int new_cells = std::max(max_cells, s.max_cells);
  const int64_t new_slab = std::max(max_slab, s.max_slab);
  uint8_t* nb = nullptr;
  uint64_t* nc = nullptr;
  if (cudaMalloc(&nb, static_cast<size_t>(new_cells) * 2 * static_cast<size_t>(new_slab)) != cudaSuccess ||
      cudaMalloc(&nc, static_cast<size_t>(new_cells) * sizeof(uint64_t)) != cudaSuccess) {
    if (nb) (void)cudaFree(nb);
    if (nc) (void)cudaFree(nc);
    char msg[192];
    std::snprintf(msg, sizeof(msg), "lane::prepare_canon: no device memory for %d cells x %lld B", new_cells,
                  static_cast<long long>(2 * new_slab));
    throw std::runtime_error(msg);
  }
  if (s.refs > 0) {
    if (s.buf) s.retired.push_back(s.buf);
    if (s.cells) s.retired.push_back(s.cells);
  } else {
    if (s.buf) (void)cudaFree(s.buf);
    if (s.cells) (void)cudaFree(s.cells);
  }
  s.buf = nb;
  s.cells = nc;
  s.max_cells = new_cells;
  s.max_slab = new_slab;
}
inline void prepare_canon(int max_cells, int64_t max_slab) {
  CanonScratch& s = canon_scratch();
  std::lock_guard<std::mutex> lk(s.mu);
  prepare_canon_locked(s, max_cells, max_slab);
}
inline void acquire_canon(int max_cells, int64_t max_slab) {
  CanonScratch& s = canon_scratch();
  std::lock_guard<std::mutex> lk(s.mu);
  prepare_canon_locked(s, max_cells, max_slab);
  ++s.refs;
}
inline void release_canon(int dev) noexcept {
  if (dev < 0 || dev >= 64) return;
  CanonScratch& s = canon_scratch_for(dev);
  std::lock_guard<std::mutex> lk(s.mu);
  if (s.refs > 0) --s.refs;
  if (s.refs == 0 && (s.buf || s.cells || !s.retired.empty())) {
    int prev = -1;
    const bool got = (cudaGetDevice(&prev) == cudaSuccess);
    if (!got) (void)cudaGetLastError();
    const bool switched = (!got || prev != dev);
    if (!switched || cudaSetDevice(dev) == cudaSuccess) {
      if (s.buf) (void)cudaFree(s.buf);
      if (s.cells) (void)cudaFree(s.cells);
      for (void* p : s.retired) (void)cudaFree(p);
      s.retired.clear();
      s.buf = nullptr;
      s.cells = nullptr;
      s.max_cells = 0;
      s.max_slab = 0;
      if (got && switched) (void)cudaSetDevice(prev);
    } else {
      (void)cudaGetLastError();
    }
  }
}
// type: the tensor's (L4 or base) type. Rows are 640 x (10 superblocks): Flash-Next's ff / H; another geometry is refused
inline const uint64_t* canon_cells(int type, const uint64_t* cell_ptr, int cells, int64_t slab, cudaStream_t st,
                                   const CanonBuf* owned = nullptr) {
  type = base(type);
  const int64_t rb = 10LL * block_bytes(type);
  const int rows = (rb > 0 && (slab % rb) == 0) ? static_cast<int>(slab / rb) : 0;
  auto launch = [&](uint8_t* buf, uint64_t* out_cells, int cap_cells, int64_t cap_slab) -> const uint64_t* {
    if (!buf || !out_cells || cells < 0 || cells > cap_cells || slab > cap_slab || rows <= 0 || (rows % 4) != 0) {
      char msg[224];
      std::snprintf(msg, sizeof(msg), "lane::canon_cells: scratch %d cells x %lld B, asked %d x %lld (type %d)", cap_cells,
                    static_cast<long long>(cap_slab), cells, static_cast<long long>(slab), type);
      throw std::runtime_error(msg);
    }
    if (cells == 0) return out_cells;
    const dim3 grid((2 * rows * 16 + 255) / 256, static_cast<unsigned>(cells));
    if (type == 21) canon_cells_kernel<21><<<grid, 256, 0, st>>>(cell_ptr, slab, rows, buf, out_cells);
    else if (type == 22) canon_cells_kernel<22><<<grid, 256, 0, st>>>(cell_ptr, slab, rows, buf, out_cells);
    else canon_cells_kernel<18><<<grid, 256, 0, st>>>(cell_ptr, slab, rows, buf, out_cells);
    return out_cells;
  };
  if (owned) return launch(owned->buf, owned->cells, owned->max_cells, owned->max_slab);
  CanonScratch& s = canon_scratch();
  std::lock_guard<std::mutex> lk(s.mu);
  return launch(s.buf, s.cells, s.max_cells, s.max_slab);
}
#endif

}  // namespace vx::kern::lane
