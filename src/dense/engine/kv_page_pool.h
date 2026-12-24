#pragma once
// Dynamic 64-Token Paged KV Block Pool & Reference-Counted Radix Copy-on-Write (CoW) Prefix Cache.
//
// Zero CUDA runtime dependencies so the entire allocator, Radix prefix matcher, LRU eviction,
// and `n > 1` sequence fork logic can be deterministically unit-tested in host-only builds.
#include <array>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace axd::engine {

inline constexpr int kMaxBatchedSlots = 128;
inline constexpr int kKvPageTokens = 64;
inline constexpr int kKvPageShift = 6;
inline constexpr int kKvPageMask = kKvPageTokens - 1;
inline constexpr int kKvSwaSnapLookbackMargin = 512;

struct KvPageCopyOp {
  int32_t src_page = -1;
  int32_t dst_page = -1;
  int32_t num_tokens = kKvPageTokens;  // `1..64` tokens to copy from `src_page` -> `dst_page`
};

struct BatchedSlotCommit {
  int slot_id = 0;
  std::span<const int32_t> accepted_local_nodes;
};

struct PendingSlotBatchEntry {
  int slot_id = 0;
  int row_offset = 0;
  int node_count = 0;
  std::vector<int32_t> tokens;
};

struct BatchedCommitPlan {
  struct Item {
    int slot_id = 0;
    const PendingSlotBatchEntry* entry = nullptr;
    int old_len = 0;
    std::span<const int32_t> accepted_local_nodes;
  };
  std::vector<Item> items;
  int total_pages_needed = 0;
};

struct KvPrefixMatch {
  int matched_tokens = 0;          // Exact prefix length already materialized in physical KV pages
  bool in_place_slot_hit = false;  // True when `slot_id`'s own prior tokens (and SWA ring!) matched in-place
  int swa_snapshot_idx = -1;       // >= 0 when an SWA ring snapshot covers `[max(0, matched_tokens - max_swa_win) .. matched_tokens)`
  int swa_snapshot_src_offset = 0; // Linear token offset inside `swa_snapshot_idx` where `max(0, matched_tokens - max_swa_win)` begins
};

struct KvPoolStats {
  int total_pages = 0;
  int free_unallocated_pages = 0;
  int active_pinned_pages = 0;    // Pages with `ref_count > 0`
  int cached_evictable_pages = 0; // Radix-cached pages with `ref_count == 0` (reusable or LRU-evictable)
  uint64_t prefix_hit_tokens = 0;
  uint64_t prefix_lookup_calls = 0;
  uint64_t cow_copies = 0;
  uint64_t radix_evictions = 0;
};

class KvPagePool {
 public:
  KvPagePool(int max_slots = 1,
             int total_pages = 128,
             int max_pages_per_slot = 128,
             bool has_swa_layers = false,
             int num_swa_snapshots = 0,
             int max_swa_window = 0,
             int swa_snapshot_cap = 0);

  int max_slots() const noexcept { return max_slots_; }
  int total_pages() const noexcept { return total_pages_; }
  int max_pages_per_slot() const noexcept { return max_pages_per_slot_; }
  int available_allocatable_pages() const noexcept;
  KvPoolStats stats() const noexcept;

  void reset_all();
  void release_slot(int slot_id);
  void truncate_slot(int slot_id, int new_seq_len);

  int slot_seq_len(int slot_id) const;
  std::span<const int32_t> slot_tokens(int slot_id) const;
  std::span<const int32_t> slot_page_table(int slot_id) const;
  int translate_logical_pos(int slot_id, int logical_pos) const;

  // Matches `prompt_tokens` (and optional per-position multimodal image hashes `pos_mm_hashes`) against:
  //   1) `slot_id`'s existing committed tokens (supports sub-page tail match when SWA ring is intact), OR
  //   2) Global Radix 64-token block cache across all slots (sharing physical pages with `ref_count++`!).
  // When `has_swa_layers_ == true` and a cross-slot Radix hit lacks an SWA tail snapshot, clamps `matched_tokens`
  // so SWA layers can re-ingest the trailing window without stale SWA state (or `max_match_cap` may restrict LCP
  // so at least 1 final token is forwarded to produce fresh logits).
  KvPrefixMatch match_and_bind_prefix(int slot_id,
                                      std::span<const int32_t> prompt_tokens,
                                      std::span<const uint64_t> pos_mm_hashes = {},
                                      int max_match_cap = -1);

  // Read-only upper bound on physical pages required by `ensure_capacity(slot_id, total_needed_tokens)`.
  // Returns `-1` if `total_needed_tokens` exceeds `max_pages_per_slot_ * kKvPageTokens`.
  int pages_needed_for_capacity(int slot_id, int total_needed_tokens) const;

  // Ensures `slot_id` owns writable physical pages covering logical indices `[0 .. total_needed_tokens - 1]`.
  // Any shared (`ref_count > 1` or Radix-cached) partial tail page at `seq_len / 64` is Copy-on-Write cloned
  // into a fresh writable page and emitted into `cow_ops_out`. Returns `false` atomically without mutating
  // slot state if the physical pool is exhausted.
  bool ensure_capacity(int slot_id,
                       int total_needed_tokens,
                       std::vector<KvPageCopyOp>* cow_ops_out = nullptr);

  // Commits `new_tokens` at `[seq_len .. seq_len + new_tokens.size() - 1]` and automatically registers
  // any newly completed 64-token pages in the global Radix prefix cache.
  void commit_tokens(int slot_id,
                     std::span<const int32_t> new_tokens,
                     std::span<const uint64_t> new_pos_mm_hashes = {});

  // Zero-copy sequence fork (`src_slot -> dst_slot`) for OpenAI `n > 1` parallel completions:
  // Shares all full 64-token pages (`ref_count++`) and emits at most 1 partial tail `KvPageCopyOp` into `cow_ops_out`.
  bool fork_slot(int src_slot,
                 int dst_slot,
                 std::vector<KvPageCopyOp>* cow_ops_out = nullptr);

  // Registers an SWA ring snapshot slot `[0, num_swa_snapshots_)` for `slot_id`'s current exact prefix state.
  // Returns the assigned `swa_snapshot_idx` (`-1` if SWA snapshots disabled or `slot_seq_len == 0`).
  int allocate_or_update_swa_snapshot(int slot_id);

  // Writes a dense `[max_slots * stride_pages]` row-major `int32_t` page table (unused entries filled with `0`).
  void export_flat_page_table(std::vector<int32_t>& flat_out, int stride_pages) const;

  // Counts distinct physical pages currently mapped across `slot_ids` (deduplicating CoW/Radix-shared pages!).
  int count_unique_pages(std::span<const int> slot_ids) const;

  bool page_table_dirty() const noexcept { return dirty_; }
  void clear_page_table_dirty() noexcept { dirty_ = false; }

 private:
  struct PhysicalPage {
    int32_t ref_count = 0;
    bool allocated = false;
    bool in_radix = false;
    uint64_t chain_hash = 0;
    uint64_t parent_hash = 0;
    uint64_t mm_block_hash = 0;
    uint64_t lru_tick = 0;
    std::array<int32_t, kKvPageTokens> tokens{};
  };

  struct SlotState {
    int seq_len = 0;
    std::vector<int32_t> tokens;
    std::vector<uint64_t> mm_hashes;
    std::vector<int32_t> pages;
    std::vector<uint64_t> page_chain_hashes;
  };

  struct SwaSnapshotMeta {
    bool valid = false;
    int prefix_len = 0;
    uint64_t prefix_hash = 0;
    uint64_t lru_tick = 0;
    std::vector<int32_t> tail_tokens;
    std::vector<uint64_t> tail_mm_hashes;
  };

  int alloc_free_or_evict_page();
  void unref_page(int page_id);
  void detach_from_radix(int page_id);
  void register_full_page_in_radix(int slot_id, int block_idx);
  uint64_t compute_prefix_state_hash(int slot_id) const;

  int max_slots_ = 1;
  int total_pages_ = 128;
  int max_pages_per_slot_ = 128;
  bool has_swa_layers_ = false;
  int num_swa_snapshots_ = 0;
  int max_swa_win_ = 0;
  int swa_snap_cap_ = 0;
  uint64_t tick_ = 1;
  bool dirty_ = true;

  std::vector<PhysicalPage> pool_;
  std::vector<int32_t> free_list_;
  std::unordered_multimap<uint64_t, int32_t> radix_map_;
  std::vector<SlotState> slots_;
  std::vector<SwaSnapshotMeta> swa_snaps_;

  uint64_t stat_hit_tokens_ = 0;
  uint64_t stat_lookups_ = 0;
  uint64_t stat_cow_copies_ = 0;
  uint64_t stat_evictions_ = 0;
};

// Shared read-only atomic pre-flight validation for single-GPU, TP2, and PP `commit_batched_trees()`.
// Validates every slot entry, `max_context` bound, local node index, and checks total physical pages across the
// ENTIRE batch against `pool.available_allocatable_pages()` BEFORE any slot state is mutated.
// Returns `false` with zero side effects when the physical page pool cannot satisfy the full batch.
bool prepare_atomic_batched_commit(const KvPagePool& pool,
                                   std::span<const PendingSlotBatchEntry> last_entries,
                                   std::span<const BatchedSlotCommit> commits,
                                   int max_context,
                                   const char* caller_tag,
                                   BatchedCommitPlan& out_plan);

}  // namespace axd::engine
