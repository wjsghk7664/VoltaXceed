#pragma once
// Execution window: a set of rows evaluated together in one forward pass. A row is one (request, position, tree node)
// the GPU computes in this window; every kernel takes the row -> request indirection, so one request (N = 1) is only
// the smallest case of the same path. Rows are gathered in row groups: a decode row is a group of one row, a
// prefill chunk is a group of k consecutive rows of one request. Group masks are coarse filters (fetch / placement);
// work that computes for rows names them exactly (exec::WorkRow lists).
// Plain-old-data shared by host and device code: the host fills these in pinned staging memory, one copy node of the
// window's graph moves them to device memory, and the kernels read them there.
//
// Rows and request state semantics. A request's committed state (KV pages up to n_ctx, indexer key
// ring, PLE history, GDN conv history and recurrent state) is read-only for speculative rows.
//  - Certain rows (kRowCommit): the rows of a request that will be kept for sure - a T = 1 decode row, a prefill chunk,
//    the accepted prefix of a chain - form one chain at the front of the request's rows. They write the committed state
//    directly (KV at their positions, the indexer ring, PLE and conv history); a chain row sees committed [0, n_ctx)
//    plus the earlier positions of the same chain; GDN writes the committed recurrent state once, at the chain's end.
//  - Speculative rows (no kRowCommit, parent >= 0 or a sibling): read the committed state plus their ancestors' window
//    entries (parent chain; ancestor-only attention, siblings never see each other) and write only their own
//    window-scratch entries, indexed by row (private write view). GDN keeps the per-layer frontier state and stores each
//    node's GDN inputs (q, k, v, gate, a, b).
//  - Commit: replays the accepted path and, in the same step, appends that path's KV / indexer / PLE / conv entries to
//    the committed state, together with the request's MTP drafter state and its sampler / grammar state. n_ctx is
//    published last, after every commit write has finished. Rollback drops the scratch.
//  - The next window of the request, a swap-out, or another request's use of a shared prefix starts only after the
//    commit has completed (its kernel boundary or event). A committed prefix shared by several requests is immutable;
//    the first write splits the page (copy-on-write via mem::Market reference counts).
#include <cstdint>

#if defined(__CUDACC__)
#define VX_HD __host__ __device__
#else
#define VX_HD
#endif

namespace vx::exec {

// Row groups per window = bits of a work descriptor's group mask (work.h).
inline constexpr int kMaxGroups = 512;

// Window limits checked at admission against what the planner registered:
//   rows      R: all rows of the window (verify rows of every request + prefill rows), must fit a captured R bucket and
//                the scratch sized for it (plan::state_bytes);
//   per request T: rows of one request in the window, root and bonus rows included;
//   groups      : <= kMaxGroups.
struct WindowLimits {
  int32_t max_rows;         // largest captured R bucket
  int32_t max_rows_per_req; // T
  int32_t max_groups;       // <= kMaxGroups
  int32_t reserved;
};

// Row flags.
inline constexpr uint32_t kRowLogits = 1u << 0;  // copy this row's full logits out: reference checks and diagnosis only
                                                 // - verification and sampling read exec::VerifyOut instead
inline constexpr uint32_t kRowCommit = 1u << 1;  // a certain row: writes the committed state directly (T = 1 row,
                                                 // prefill chunk, accepted chain prefix)
inline constexpr uint32_t kRowHyper = 1u << 2;   // copy this row's final HC streams (before the head) out: the MTP
                                                 // drafter's input (StepOut::hyper)

struct Row {
  int32_t req;     // request slot (index into the RequestSlot table)
  int32_t pos;     // absolute position of the token this row feeds (0-based, = context length before it)
  int32_t node;    // tree node id inside this request's part of the window (0 = chain head)
  int32_t parent;  // row index of the parent inside this window; -1 = the request's committed state
  int32_t token;   // input token id
  uint32_t flags;  // kRow*
};
static_assert(sizeof(Row) == 24, "Row is shared with device code");

enum class GroupKind : int32_t { Decode = 0, Prefill = 1 };

// A row group: rows [first, first + count) of one request. Groups cover the rows in order, without overlap.
struct RowGroup {
  int32_t first;
  int32_t count;
  int32_t req;
  GroupKind kind;
};
static_assert(sizeof(RowGroup) == 16, "RowGroup is shared with device code");

// Ordering rules: the rows of one request are contiguous and topologically ordered (a parent comes before its
// children); groups follow the row order. S1 builds windows with one row per request (T = 1, parent = -1, kRowCommit)
// and one group per row.
struct WindowHeader {
  int32_t n_rows;    // active rows; kernels launched for a larger bucket return early for rows >= n_rows
  int32_t n_groups;  // row groups (<= kMaxGroups)
  uint32_t epoch;    // window counter: +1 per window; waits compare with exec::vx_reached (work.h), one rule for all
  int32_t reserved;
};
static_assert(sizeof(WindowHeader) == 16, "WindowHeader is shared with device code");

// Per-request state handles, one entry per request slot (device table, written by the host when a request is admitted
// or its KV grows). Kernels reach the request's state through row.req -> this entry. A slot is reused only after every
// lane holding work for it has drained (work.h rule 5).
struct RequestSlot {
  int32_t n_ctx;     // committed positions (KV entries / GDN steps) before this window
  int32_t state;     // request state slot: GDN recurrent state + conv history, indexer raw-key ring
  int32_t kv_table;  // first entry of this request's KV block table: block_table[kv_table + qsa_layer * max_pages + p]
  int32_t ple_slot;  // index into the PLE conv-history pool
};
static_assert(sizeof(RequestSlot) == 16, "RequestSlot is shared with device code");

// KV block-table entry: tier in the top 2 bits, the slot in that tier below. Blocks can reside in VRAM, RAM, or SSD
// without changing the table format. A move publishes the new entry only after the copy is ready; the old slot is
// freed after its readers have drained (mem::Market).
enum class KvTier : uint32_t { Vram = 0, Ram = 1, Ssd = 2, Empty = 3 };
inline constexpr uint32_t kKvSlotMask = (1u << 30) - 1;
VX_HD inline uint32_t kv_entry(KvTier t, uint32_t slot) { return (static_cast<uint32_t>(t) << 30) | (slot & kKvSlotMask); }
VX_HD inline KvTier kv_tier(uint32_t e) { return static_cast<KvTier>(e >> 30); }
VX_HD inline uint32_t kv_slot(uint32_t e) { return e & kKvSlotMask; }

VX_HD inline bool row_active(const WindowHeader& h, int r) { return r < h.n_rows; }

}  // namespace vx::exec
