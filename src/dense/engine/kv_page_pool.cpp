#include "engine/kv_page_pool.h"

#include <algorithm>
#include <cstring>
#include <limits>

#include "core/error.h"

namespace axd::engine {

namespace {

constexpr uint64_t kFnvOffset = 14695981039346656037ull;
constexpr uint64_t kFnvPrime = 1099511628211ull;

uint64_t fnv_mix_u64(uint64_t h, uint64_t v) noexcept {
  for (int b = 0; b < 8; ++b) {
    h ^= static_cast<uint8_t>((v >> (b * 8)) & 0xFFu);
    h *= kFnvPrime;
  }
  return h;
}

uint64_t hash_block_64(uint64_t parent_hash,
                       const int32_t* toks64,
                       const uint64_t* mm64,
                       uint64_t* out_mm_hash) noexcept {
  uint64_t hm = kFnvOffset;
  if (mm64) {
    for (int i = 0; i < kKvPageTokens; ++i) {
      hm = fnv_mix_u64(hm, mm64[i]);
    }
  }
  if (out_mm_hash) *out_mm_hash = hm;

  uint64_t h = fnv_mix_u64(kFnvOffset, parent_hash);
  h = fnv_mix_u64(h, hm);
  for (int i = 0; i < kKvPageTokens; ++i) {
    h ^= static_cast<uint32_t>(toks64[i]);
    h *= kFnvPrime;
  }
  return h;
}

}  // namespace

KvPagePool::KvPagePool(int max_slots,
                       int total_pages,
                       int max_pages_per_slot,
                       bool has_swa_layers,
                       int num_swa_snapshots,
                       int max_swa_window,
                       int swa_snapshot_cap)
    : max_slots_(std::max(1, max_slots)),
      total_pages_(std::max(1, total_pages)),
      max_pages_per_slot_(std::max(1, max_pages_per_slot)),
      has_swa_layers_(has_swa_layers),
      num_swa_snapshots_(std::max(0, num_swa_snapshots)),
      max_swa_win_(std::max(0, max_swa_window)),
      swa_snap_cap_(std::max(0, swa_snapshot_cap)) {
  reset_all();
}

void KvPagePool::reset_all() {
  pool_.assign(static_cast<size_t>(total_pages_), PhysicalPage{});
  free_list_.clear();
  free_list_.reserve(static_cast<size_t>(total_pages_));
  for (int p = total_pages_ - 1; p >= 0; --p) {
    free_list_.push_back(p);
  }
  radix_map_.clear();
  slots_.assign(static_cast<size_t>(max_slots_), SlotState{});
  swa_snaps_.assign(static_cast<size_t>(num_swa_snapshots_), SwaSnapshotMeta{});
  tick_ = 1;
  dirty_ = true;
}

int KvPagePool::available_allocatable_pages() const noexcept {
  int cnt = static_cast<int>(free_list_.size());
  for (const auto& pg : pool_) {
    if (pg.allocated && pg.ref_count == 0) ++cnt;
  }
  return cnt;
}

KvPoolStats KvPagePool::stats() const noexcept {
  KvPoolStats st;
  st.total_pages = total_pages_;
  st.free_unallocated_pages = static_cast<int>(free_list_.size());
  for (const auto& pg : pool_) {
    if (!pg.allocated) continue;
    if (pg.ref_count > 0) ++st.active_pinned_pages;
    else ++st.cached_evictable_pages;
  }
  st.prefix_hit_tokens = stat_hit_tokens_;
  st.prefix_lookup_calls = stat_lookups_;
  st.cow_copies = stat_cow_copies_;
  st.radix_evictions = stat_evictions_;
  return st;
}

void KvPagePool::detach_from_radix(int page_id) {
  auto& pg = pool_[static_cast<size_t>(page_id)];
  if (!pg.in_radix) return;
  auto range = radix_map_.equal_range(pg.chain_hash);
  for (auto it = range.first; it != range.second; ++it) {
    if (it->second == page_id) {
      radix_map_.erase(it);
      break;
    }
  }
  pg.in_radix = false;
}

int KvPagePool::alloc_free_or_evict_page() {
  if (!free_list_.empty()) {
    const int p = free_list_.back();
    free_list_.pop_back();
    auto& pg = pool_[static_cast<size_t>(p)];
    pg = PhysicalPage{};
    pg.allocated = true;
    pg.ref_count = 1;
    pg.lru_tick = ++tick_;
    dirty_ = true;
    return p;
  }

  // Evict least-recently-used Radix-cached page with `ref_count == 0`.
  int victim = -1;
  uint64_t best_tick = std::numeric_limits<uint64_t>::max();
  for (int p = 0; p < total_pages_; ++p) {
    const auto& pg = pool_[static_cast<size_t>(p)];
    if (pg.allocated && pg.ref_count == 0 && pg.lru_tick < best_tick) {
      best_tick = pg.lru_tick;
      victim = p;
    }
  }
  if (victim < 0) return -1;

  detach_from_radix(victim);
  auto& pg = pool_[static_cast<size_t>(victim)];
  pg = PhysicalPage{};
  pg.allocated = true;
  pg.ref_count = 1;
  pg.lru_tick = ++tick_;
  ++stat_evictions_;
  dirty_ = true;
  return victim;
}

void KvPagePool::unref_page(int page_id) {
  if (page_id < 0 || page_id >= total_pages_) return;
  auto& pg = pool_[static_cast<size_t>(page_id)];
  if (!pg.allocated || pg.ref_count <= 0) return;
  --pg.ref_count;
  pg.lru_tick = ++tick_;
  if (pg.ref_count == 0 && !pg.in_radix) {
    pg = PhysicalPage{};
    free_list_.push_back(page_id);
  }
}

void KvPagePool::release_slot(int slot_id) {
  if (slot_id < 0 || slot_id >= max_slots_) vx::fail("KvPagePool::release_slot: invalid slot_id={}", slot_id);
  auto& sl = slots_[static_cast<size_t>(slot_id)];
  for (int32_t p : sl.pages) unref_page(p);
  sl = SlotState{};
  dirty_ = true;
}

void KvPagePool::truncate_slot(int slot_id, int new_seq_len) {
  if (slot_id < 0 || slot_id >= max_slots_) vx::fail("KvPagePool::truncate_slot: invalid slot_id={}", slot_id);
  if (new_seq_len <= 0) {
    release_slot(slot_id);
    return;
  }
  auto& sl = slots_[static_cast<size_t>(slot_id)];
  if (new_seq_len >= sl.seq_len) return;

  const size_t keep_pages = static_cast<size_t>((new_seq_len + kKvPageMask) >> kKvPageShift);
  while (sl.pages.size() > keep_pages) {
    const int32_t p = sl.pages.back();
    sl.pages.pop_back();
    unref_page(p);
  }
  const size_t keep_full = static_cast<size_t>(new_seq_len >> kKvPageShift);
  if (sl.page_chain_hashes.size() > keep_full) {
    sl.page_chain_hashes.resize(keep_full);
  }
  sl.seq_len = new_seq_len;
  sl.tokens.resize(static_cast<size_t>(new_seq_len));
  sl.mm_hashes.resize(static_cast<size_t>(new_seq_len));
  dirty_ = true;
}

int KvPagePool::slot_seq_len(int slot_id) const {
  if (slot_id < 0 || slot_id >= max_slots_) vx::fail("KvPagePool::slot_seq_len: invalid slot_id={}", slot_id);
  return slots_[static_cast<size_t>(slot_id)].seq_len;
}

std::span<const int32_t> KvPagePool::slot_tokens(int slot_id) const {
  if (slot_id < 0 || slot_id >= max_slots_) vx::fail("KvPagePool::slot_tokens: invalid slot_id={}", slot_id);
  return slots_[static_cast<size_t>(slot_id)].tokens;
}

std::span<const int32_t> KvPagePool::slot_page_table(int slot_id) const {
  if (slot_id < 0 || slot_id >= max_slots_) vx::fail("KvPagePool::slot_page_table: invalid slot_id={}", slot_id);
  return slots_[static_cast<size_t>(slot_id)].pages;
}

int KvPagePool::translate_logical_pos(int slot_id, int logical_pos) const {
  if (slot_id < 0 || slot_id >= max_slots_) vx::fail("KvPagePool::translate_logical_pos: invalid slot_id={}", slot_id);
  const auto& sl = slots_[static_cast<size_t>(slot_id)];
  const int page_idx = logical_pos >> kKvPageShift;
  if (logical_pos < 0 || page_idx >= static_cast<int>(sl.pages.size())) {
    vx::fail("KvPagePool::translate_logical_pos: pos={} out of allocated pages ({}) on slot {}",
             logical_pos, sl.pages.size(), slot_id);
  }
  return sl.pages[static_cast<size_t>(page_idx)] * kKvPageTokens + (logical_pos & kKvPageMask);
}

void KvPagePool::register_full_page_in_radix(int slot_id, int block_idx) {
  auto& sl = slots_[static_cast<size_t>(slot_id)];
  const int base_pos = block_idx * kKvPageTokens;
  if (base_pos + kKvPageTokens > sl.seq_len || block_idx >= static_cast<int>(sl.pages.size())) return;

  const uint64_t parent_h = (block_idx > 0) ? sl.page_chain_hashes[static_cast<size_t>(block_idx - 1)] : 0ull;
  uint64_t mm_h = 0;
  const uint64_t ch = hash_block_64(parent_h,
                                    sl.tokens.data() + base_pos,
                                    sl.mm_hashes.data() + base_pos,
                                    &mm_h);
  if (static_cast<size_t>(block_idx) == sl.page_chain_hashes.size()) {
    sl.page_chain_hashes.push_back(ch);
  } else if (static_cast<size_t>(block_idx) < sl.page_chain_hashes.size()) {
    sl.page_chain_hashes[static_cast<size_t>(block_idx)] = ch;
  }

  const int32_t p = sl.pages[static_cast<size_t>(block_idx)];
  auto& pg = pool_[static_cast<size_t>(p)];
  if (pg.in_radix) return;

  // Check if an identical page is already registered in `radix_map_` to avoid duplicate keys.
  auto range = radix_map_.equal_range(ch);
  for (auto it = range.first; it != range.second; ++it) {
    const auto& existing = pool_[static_cast<size_t>(it->second)];
    if (existing.parent_hash == parent_h && existing.mm_block_hash == mm_h &&
        std::memcmp(existing.tokens.data(), sl.tokens.data() + base_pos, kKvPageTokens * sizeof(int32_t)) == 0) {
      return;
    }
  }

  pg.in_radix = true;
  pg.chain_hash = ch;
  pg.parent_hash = parent_h;
  pg.mm_block_hash = mm_h;
  pg.lru_tick = ++tick_;
  std::memcpy(pg.tokens.data(), sl.tokens.data() + base_pos, kKvPageTokens * sizeof(int32_t));
  radix_map_.emplace(ch, p);
}

uint64_t KvPagePool::compute_prefix_state_hash(int slot_id) const {
  const auto& sl = slots_[static_cast<size_t>(slot_id)];
  uint64_t h = fnv_mix_u64(kFnvOffset, static_cast<uint64_t>(sl.seq_len));
  const int full_blks = sl.seq_len >> kKvPageShift;
  if (full_blks > 0 && static_cast<size_t>(full_blks) <= sl.page_chain_hashes.size()) {
    h = fnv_mix_u64(h, sl.page_chain_hashes[static_cast<size_t>(full_blks - 1)]);
  }
  for (int pos = full_blks * kKvPageTokens; pos < sl.seq_len; ++pos) {
    h = fnv_mix_u64(h, static_cast<uint64_t>(static_cast<uint32_t>(sl.tokens[static_cast<size_t>(pos)])));
    h = fnv_mix_u64(h, sl.mm_hashes[static_cast<size_t>(pos)]);
  }
  return h;
}

int KvPagePool::allocate_or_update_swa_snapshot(int slot_id) {
  if (num_swa_snapshots_ <= 0 || slot_id < 0 || slot_id >= max_slots_) return -1;
  const auto& sl = slots_[static_cast<size_t>(slot_id)];
  if (sl.seq_len <= 0) return -1;

  const uint64_t ph = compute_prefix_state_hash(slot_id);
  for (int idx = 0; idx < num_swa_snapshots_; ++idx) {
    auto& sn = swa_snaps_[static_cast<size_t>(idx)];
    if (sn.valid && sn.prefix_len == sl.seq_len && sn.prefix_hash == ph &&
        sn.tail_tokens == sl.tokens && sn.tail_mm_hashes == sl.mm_hashes) {
      sn.lru_tick = ++tick_;
      return idx;
    }
  }

  int victim = 0;
  uint64_t best_tick = std::numeric_limits<uint64_t>::max();
  for (int idx = 0; idx < num_swa_snapshots_; ++idx) {
    if (!swa_snaps_[static_cast<size_t>(idx)].valid) {
      victim = idx;
      break;
    }
    if (swa_snaps_[static_cast<size_t>(idx)].lru_tick < best_tick) {
      best_tick = swa_snaps_[static_cast<size_t>(idx)].lru_tick;
      victim = idx;
    }
  }
  auto& sn = swa_snaps_[static_cast<size_t>(victim)];
  sn.valid = true;
  sn.prefix_len = sl.seq_len;
  sn.prefix_hash = ph;
  sn.lru_tick = ++tick_;
  sn.tail_tokens = sl.tokens;
  sn.tail_mm_hashes = sl.mm_hashes;
  return victim;
}

KvPrefixMatch KvPagePool::match_and_bind_prefix(int slot_id,
                                                std::span<const int32_t> prompt_tokens,
                                                std::span<const uint64_t> pos_mm_hashes,
                                                int max_match_cap) {
  if (slot_id < 0 || slot_id >= max_slots_) vx::fail("KvPagePool::match_and_bind_prefix: invalid slot_id={}", slot_id);
  ++stat_lookups_;
  const int cap = (max_match_cap >= 0)
                      ? std::min(static_cast<int>(prompt_tokens.size()), max_match_cap)
                      : static_cast<int>(prompt_tokens.size());
  if (cap <= 0) {
    release_slot(slot_id);
    return {};
  }

  auto mm_at = [&](int i) -> uint64_t {
    return (static_cast<size_t>(i) < pos_mm_hashes.size()) ? pos_mm_hashes[static_cast<size_t>(i)] : 0ull;
  };

  // 1) Measure in-place LCP on `slot_id` (preserves SWA circular ring when `in_place_lcp <= sl.seq_len`!).
  auto& sl = slots_[static_cast<size_t>(slot_id)];
  int in_place_lcp = 0;
  const int max_inp = std::min(cap, sl.seq_len);
  while (in_place_lcp < max_inp &&
         sl.tokens[static_cast<size_t>(in_place_lcp)] == prompt_tokens[static_cast<size_t>(in_place_lcp)] &&
         sl.mm_hashes[static_cast<size_t>(in_place_lcp)] == mm_at(in_place_lcp)) {
    ++in_place_lcp;
  }

  // 2) Measure global Radix 64-token block-chain match across the entire pool.
  const int max_full_blks = std::min(cap >> kKvPageShift, max_pages_per_slot_);
  std::vector<int32_t> radix_pages;
  std::vector<uint64_t> radix_hashes;
  radix_pages.reserve(static_cast<size_t>(max_full_blks));
  radix_hashes.reserve(static_cast<size_t>(max_full_blks));
  std::array<uint64_t, kKvPageTokens> tmp_mm{};
  uint64_t parent_h = 0;
  for (int b = 0; b < max_full_blks; ++b) {
    const int base = b * kKvPageTokens;
    for (int i = 0; i < kKvPageTokens; ++i) tmp_mm[static_cast<size_t>(i)] = mm_at(base + i);
    uint64_t mm_h = 0;
    const uint64_t ch = hash_block_64(parent_h, prompt_tokens.data() + base, tmp_mm.data(), &mm_h);
    int found_p = -1;
    auto range = radix_map_.equal_range(ch);
    for (auto it = range.first; it != range.second; ++it) {
      const auto& cand = pool_[static_cast<size_t>(it->second)];
      if (cand.allocated && cand.in_radix && cand.parent_hash == parent_h && cand.mm_block_hash == mm_h &&
          std::memcmp(cand.tokens.data(), prompt_tokens.data() + base, kKvPageTokens * sizeof(int32_t)) == 0) {
        found_p = it->second;
        break;
      }
    }
    if (found_p < 0) break;
    radix_pages.push_back(found_p);
    radix_hashes.push_back(ch);
    parent_h = ch;
  }

  int radix_tokens = static_cast<int>(radix_pages.size()) * kKvPageTokens;
  int matched_swa_snap = -1;
  int matched_swa_src_off = 0;
  if (has_swa_layers_ && radix_tokens > in_place_lcp) {
    // On hybrid SWA models, cross-slot Radix page sharing needs an SWA snapshot covering
    // `[max(0, radix_tokens - max_swa_win_) .. radix_tokens)`.
    matched_swa_snap = -1;
    matched_swa_src_off = 0;
    while (radix_tokens > in_place_lcp) {
      const int blks = radix_tokens >> kKvPageShift;
      uint64_t ph = fnv_mix_u64(kFnvOffset, static_cast<uint64_t>(radix_tokens));
      if (blks > 0) ph = fnv_mix_u64(ph, radix_hashes[static_cast<size_t>(blks - 1)]);
      const bool allow_subslice = (swa_snap_cap_ > 0 && max_swa_win_ > 0 && swa_snap_cap_ >= max_swa_win_);
      const int need_t0 = allow_subslice ? std::max(0, radix_tokens - max_swa_win_) : 0;

      // Prefer exact-length match first, then tightest sub-slice match (`sn.prefix_len >= radix_tokens` & `snap_t0 <= need_t0`).
      int best_sidx = -1;
      int best_off = 0;
      int best_excess = std::numeric_limits<int>::max();
      for (int sidx = 0; sidx < num_swa_snapshots_; ++sidx) {
        const auto& sn = swa_snaps_[static_cast<size_t>(sidx)];
        if (!sn.valid || sn.prefix_len < radix_tokens) continue;
        if (sn.prefix_len == radix_tokens) {
          if (sn.prefix_hash != ph) continue;
        } else if (!allow_subslice) {
          continue;
        }
        const int snap_t0 = allow_subslice ? std::max(0, sn.prefix_len - swa_snap_cap_) : 0;
        if (allow_subslice && snap_t0 > need_t0) continue;
        if (static_cast<int>(sn.tail_tokens.size()) < radix_tokens ||
            static_cast<int>(sn.tail_mm_hashes.size()) < radix_tokens) {
          continue;
        }
        if (std::memcmp(sn.tail_tokens.data(), prompt_tokens.data(), static_cast<size_t>(radix_tokens) * sizeof(int32_t)) != 0) {
          continue;
        }
        bool mm_ok = true;
        for (int k = 0; k < radix_tokens; ++k) {
          if (sn.tail_mm_hashes[static_cast<size_t>(k)] != mm_at(k)) { mm_ok = false; break; }
        }
        if (!mm_ok) continue;
        const int excess = sn.prefix_len - radix_tokens;
        if (excess < best_excess) {
          best_excess = excess;
          best_sidx = sidx;
          best_off = allow_subslice ? (need_t0 - snap_t0) : 0;
          if (excess == 0) break;
        }
      }
      if (best_sidx >= 0) {
        swa_snaps_[static_cast<size_t>(best_sidx)].lru_tick = ++tick_;
        matched_swa_snap = best_sidx;
        matched_swa_src_off = best_off;
        break;
      }
      radix_pages.pop_back();
      radix_hashes.pop_back();
      radix_tokens -= kKvPageTokens;
    }
  }

  if (in_place_lcp >= radix_tokens && in_place_lcp > 0) {
    truncate_slot(slot_id, in_place_lcp);
    stat_hit_tokens_ += static_cast<uint64_t>(in_place_lcp);
    return KvPrefixMatch{in_place_lcp, /*in_place_slot_hit=*/true, -1, 0};
  }

  if (radix_tokens > 0) {
    // Pin matched Radix pages FIRST before releasing `slot_id`'s old pages so zero-ref pages aren't disturbed.
    for (int32_t p : radix_pages) {
      auto& pg = pool_[static_cast<size_t>(p)];
      ++pg.ref_count;
      pg.lru_tick = ++tick_;
    }
    release_slot(slot_id);
    auto& dst_sl = slots_[static_cast<size_t>(slot_id)];
    dst_sl.seq_len = radix_tokens;
    dst_sl.tokens.assign(prompt_tokens.begin(), prompt_tokens.begin() + radix_tokens);
    dst_sl.mm_hashes.resize(static_cast<size_t>(radix_tokens));
    for (int i = 0; i < radix_tokens; ++i) dst_sl.mm_hashes[static_cast<size_t>(i)] = mm_at(i);
    dst_sl.pages = std::move(radix_pages);
    dst_sl.page_chain_hashes = std::move(radix_hashes);
    dirty_ = true;
    stat_hit_tokens_ += static_cast<uint64_t>(radix_tokens);
    return KvPrefixMatch{radix_tokens, /*in_place_slot_hit=*/false, matched_swa_snap, matched_swa_src_off};
  }

  release_slot(slot_id);
  return {};
}

int KvPagePool::pages_needed_for_capacity(int slot_id, int total_needed_tokens) const {
  if (slot_id < 0 || slot_id >= max_slots_) vx::fail("KvPagePool::pages_needed_for_capacity: invalid slot_id={}", slot_id);
  if (total_needed_tokens <= 0) return 0;
  const int needed_pages = (total_needed_tokens + kKvPageMask) >> kKvPageShift;
  if (needed_pages > max_pages_per_slot_) return -1;
  const auto& sl = slots_[static_cast<size_t>(slot_id)];
  int need = std::max(0, needed_pages - static_cast<int>(sl.pages.size()));
  const int tail_off = sl.seq_len & kKvPageMask;
  if (tail_off != 0 && total_needed_tokens > sl.seq_len) {
    const int tail_blk = sl.seq_len >> kKvPageShift;
    const int32_t cur_p = sl.pages[static_cast<size_t>(tail_blk)];
    const auto& pg = pool_[static_cast<size_t>(cur_p)];
    if (pg.ref_count > 1 || pg.in_radix) need += 1;
  }
  return need;
}

bool KvPagePool::ensure_capacity(int slot_id,
                                 int total_needed_tokens,
                                 std::vector<KvPageCopyOp>* cow_ops_out) {
  if (slot_id < 0 || slot_id >= max_slots_) vx::fail("KvPagePool::ensure_capacity: invalid slot_id={}", slot_id);
  if (total_needed_tokens <= 0) return true;
  const int total_need = pages_needed_for_capacity(slot_id, total_needed_tokens);
  if (total_need < 0 || available_allocatable_pages() < total_need) return false;
  const int needed_pages = (total_needed_tokens + kKvPageMask) >> kKvPageShift;

  auto& sl = slots_[static_cast<size_t>(slot_id)];

  // Copy-on-Write check on partially-filled tail page (`(sl.seq_len & 63) != 0`) when appending past `sl.seq_len`:
  const int tail_off = sl.seq_len & kKvPageMask;
  if (tail_off != 0 && total_needed_tokens > sl.seq_len) {
    const int tail_blk = sl.seq_len >> kKvPageShift;
    const int32_t cur_p = sl.pages[static_cast<size_t>(tail_blk)];
    const auto& pg = pool_[static_cast<size_t>(cur_p)];
    if (pg.ref_count > 1 || pg.in_radix) {
      const int new_p = alloc_free_or_evict_page();
      if (new_p < 0) return false;
      if (cow_ops_out) cow_ops_out->push_back(KvPageCopyOp{cur_p, new_p, tail_off});
      unref_page(cur_p);
      sl.pages[static_cast<size_t>(tail_blk)] = new_p;
      ++stat_cow_copies_;
      dirty_ = true;
    }
  }

  const int add_pages = needed_pages - static_cast<int>(sl.pages.size());
  if (add_pages <= 0) return true;
  if (available_allocatable_pages() < add_pages) return false;

  for (int i = 0; i < add_pages; ++i) {
    const int p = alloc_free_or_evict_page();
    if (p < 0) return false;
    sl.pages.push_back(p);
  }
  dirty_ = true;
  return true;
}

void KvPagePool::commit_tokens(int slot_id,
                               std::span<const int32_t> new_tokens,
                               std::span<const uint64_t> new_pos_mm_hashes) {
  if (slot_id < 0 || slot_id >= max_slots_) vx::fail("KvPagePool::commit_tokens: invalid slot_id={}", slot_id);
  if (new_tokens.empty()) return;
  auto& sl = slots_[static_cast<size_t>(slot_id)];
  const int old_len = sl.seq_len;
  const int new_len = old_len + static_cast<int>(new_tokens.size());
  const int req_pages = (new_len + kKvPageMask) >> kKvPageShift;
  if (static_cast<int>(sl.pages.size()) < req_pages) {
    vx::fail("KvPagePool::commit_tokens: slot {} lacks pre-allocated capacity (have {} pages, need {})",
             slot_id, sl.pages.size(), req_pages);
  }

  sl.tokens.insert(sl.tokens.end(), new_tokens.begin(), new_tokens.end());
  sl.mm_hashes.reserve(static_cast<size_t>(new_len));
  for (size_t i = 0; i < new_tokens.size(); ++i) {
    sl.mm_hashes.push_back((i < new_pos_mm_hashes.size()) ? new_pos_mm_hashes[i] : 0ull);
  }
  sl.seq_len = new_len;

  const int first_blk = old_len >> kKvPageShift;
  const int full_blks_now = new_len >> kKvPageShift;
  for (int b = first_blk; b < full_blks_now; ++b) {
    register_full_page_in_radix(slot_id, b);
  }
}

bool KvPagePool::fork_slot(int src_slot,
                           int dst_slot,
                           std::vector<KvPageCopyOp>* cow_ops_out) {
  if (src_slot < 0 || src_slot >= max_slots_ || dst_slot < 0 || dst_slot >= max_slots_ || src_slot == dst_slot) {
    vx::fail("KvPagePool::fork_slot: invalid src_slot={} dst_slot={}", src_slot, dst_slot);
  }
  const auto& src = slots_[static_cast<size_t>(src_slot)];
  const int tail_off = src.seq_len & kKvPageMask;
  const int full_blks = src.seq_len >> kKvPageShift;

  int dst_tail_page = -1;
  if (tail_off != 0) {
    dst_tail_page = alloc_free_or_evict_page();
    if (dst_tail_page < 0) return false;
  }

  // Pin all full pages before releasing `dst_slot`.
  std::vector<int32_t> new_pages;
  new_pages.reserve(src.pages.size());
  for (int b = 0; b < full_blks; ++b) {
    const int32_t p = src.pages[static_cast<size_t>(b)];
    ++pool_[static_cast<size_t>(p)].ref_count;
    pool_[static_cast<size_t>(p)].lru_tick = ++tick_;
    new_pages.push_back(p);
  }
  if (tail_off != 0) {
    const int32_t src_tail_p = src.pages[static_cast<size_t>(full_blks)];
    new_pages.push_back(dst_tail_page);
    if (cow_ops_out) cow_ops_out->push_back(KvPageCopyOp{src_tail_p, dst_tail_page, tail_off});
    ++stat_cow_copies_;
  }

  // Snapshot source vectors before mutating `dst_slot`.
  const int seq_copy = src.seq_len;
  const auto toks_copy = src.tokens;
  const auto mm_copy = src.mm_hashes;
  const auto hashes_copy = src.page_chain_hashes;

  release_slot(dst_slot);
  auto& dst = slots_[static_cast<size_t>(dst_slot)];
  dst.seq_len = seq_copy;
  dst.tokens = toks_copy;
  dst.mm_hashes = mm_copy;
  dst.pages = std::move(new_pages);
  dst.page_chain_hashes = hashes_copy;
  dirty_ = true;
  return true;
}

void KvPagePool::export_flat_page_table(std::vector<int32_t>& flat_out, int stride_pages) const {
  if (stride_pages < max_pages_per_slot_) {
    vx::fail("KvPagePool::export_flat_page_table: stride_pages {} < max_pages_per_slot {}",
             stride_pages, max_pages_per_slot_);
  }
  flat_out.assign(static_cast<size_t>(max_slots_) * static_cast<size_t>(stride_pages), 0);
  for (int s = 0; s < max_slots_; ++s) {
    const auto& pages = slots_[static_cast<size_t>(s)].pages;
    int32_t* row = flat_out.data() + static_cast<size_t>(s) * static_cast<size_t>(stride_pages);
    for (size_t i = 0; i < pages.size(); ++i) {
      row[i] = pages[i];
    }
  }
}

int KvPagePool::count_unique_pages(std::span<const int> slot_ids) const {
  if (slot_ids.empty() || total_pages_ <= 0) return 0;
  std::vector<uint8_t> seen(static_cast<size_t>(total_pages_), 0);
  int uniq = 0;
  for (int sid : slot_ids) {
    if (sid < 0 || sid >= max_slots_) continue;
    for (int32_t pid : slots_[static_cast<size_t>(sid)].pages) {
      if (pid >= 0 && pid < total_pages_ && !seen[static_cast<size_t>(pid)]) {
        seen[static_cast<size_t>(pid)] = 1;
        ++uniq;
      }
    }
  }
  return uniq;
}

bool prepare_atomic_batched_commit(const KvPagePool& pool,
                                   std::span<const PendingSlotBatchEntry> last_entries,
                                   std::span<const BatchedSlotCommit> commits,
                                   int max_context,
                                   const char* caller_tag,
                                   BatchedCommitPlan& out_plan) {
  out_plan.items.clear();
  out_plan.items.reserve(commits.size());
  out_plan.total_pages_needed = 0;

  const char* tag = (caller_tag && *caller_tag) ? caller_tag : "commit_batched_trees";
  for (const auto& cm : commits) {
    if (cm.accepted_local_nodes.empty()) continue;
    const PendingSlotBatchEntry* ent = nullptr;
    for (const auto& e : last_entries) {
      if (e.slot_id == cm.slot_id) {
        ent = &e;
        break;
      }
    }
    if (!ent) {
      vx::fail("{}: slot {} was not in last evaluate_batched_trees", tag, cm.slot_id);
    }
    const int K = static_cast<int>(cm.accepted_local_nodes.size());
    const int old_len = pool.slot_seq_len(cm.slot_id);
    if (old_len + K > max_context) {
      vx::fail("{}: slot {} seq_len {} + {} exceeds max_context {}", tag, cm.slot_id, old_len, K, max_context);
    }
    for (int step = 0; step < K; ++step) {
      const int loc = cm.accepted_local_nodes[static_cast<size_t>(step)];
      if (loc < 0 || loc >= ent->node_count) {
        vx::fail("{}: local node {} out of [0, {}) on slot {}", tag, loc, ent->node_count, cm.slot_id);
      }
    }
    const int need = pool.pages_needed_for_capacity(cm.slot_id, old_len + K);
    if (need < 0) {
      out_plan.items.clear();
      return false;
    }
    out_plan.total_pages_needed += need;
    out_plan.items.push_back(BatchedCommitPlan::Item{cm.slot_id, ent, old_len, cm.accepted_local_nodes});
  }

  if (out_plan.total_pages_needed > pool.available_allocatable_pages()) {
    out_plan.items.clear();
    return false;
  }
  return true;
}

}  // namespace axd::engine
