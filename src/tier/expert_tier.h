#pragma once
// Host/SSD expert tier operating beneath the VRAM expert market.
// Host side; the device side is the SSD gate kernel (tier/ssd_gate.cuh).
//
// Three-tier unified valuation: VRAM (MovingMarket), host RAM (RamMarket), and SSD (the immutable GGUF file read via
// O_DIRECT; evictions never write back). VRAM and RAM placement are valued in a common currency (saved critical-path
// transfer time per byte): an expert resident in VRAM retains a host RAM copy only when its expected eviction-return
// value (P(leaves VRAM) * P(used) * SSD read time) justifies the RAM bytes.
//
// Tables read by the engine (one entry per (layer, expert), index = layer * E + expert):
//   host_blobs()[i]  host address of the expert's RAM blob [gate | up | down], nullptr = not in RAM (CPU lane)
//   dev_table()      device array of device-mapped host addresses (host_ptr table), 0 = not in RAM
//   dev_ssd_bits()   device [NL][E / 32]: live SSD-only location telemetry. This is NOT a fixed Q2LossTargets mask.
// Entries mutate only between windows (before_window), except when the gate's demand path populates a free or transient
// RAM slot mid-window (the service thread writes the host table before releasing the ACK; the gate updates dev_table).
//
// Demand protocol (priority grade 0, acquire/release word protocol without PCIe atomics): GateRegion is pinned and mapped.
// The gate kernel writes req[seq % ring] and publishes the head word after __threadfence_system; the host service thread
// polls head, serves each read, writes ack[seq % ring] = {ptr, clear}, and releases ack.seq. The gate spins with acquire
// loads, clears any superseded `clear` entry (when reusing a transient slot), and publishes the new device pointer.
// Slots: a demand read takes a free resident slot (the reserve kept by make_free at window boundaries) or, when none is
// left, a transient slot - reusable only after its matching CPU publication and other source consumers complete.
// Stream order and discarded CPU contribution alone do not release the raw source.
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <exception>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "platform/platform.h"
#include "exec/layer_drain.h"
#include "tier/page_cache.h"
#include "tier/pinned.h"
#include "tier/ram_market.h"
#include "tier/ssd_io.h"

namespace vx::tier {

// where one layer's routed experts are in the model files (GGUF tensors [E x slab] for gate, up, down)
struct ExpertSource {
  int file = -1, file_up = -1, file_down = -1;      // index into the tier's file list (gate, up, down)
  uint64_t off_gate = 0, off_up = 0, off_down = 0; // absolute file offset of expert 0's slab
  uint64_t slab_gu = 0, slab_down = 0;             // bytes per expert
  uint32_t t_gu = 0;                               // GGUF tensor type of gate/up (0 = infer from slab_gu if needed)
  bool lane_from_canon = false;                    // true iff canonical GGUF {18,21,22} is permuted to L4 {48,49,50} on read
  int rows = 640;                                  // gate/up rows per expert (Dims::ff)
  uint64_t blob() const { return 2 * slab_gu + slab_down; }
  int slab_file(int slab) const {
    return slab == 1 && file_up >= 0 ? file_up : slab == 2 && file_down >= 0 ? file_down : file;
  }
};

inline constexpr int kGateRing = 1024;
inline constexpr int kPfRing = 1024;    // SSD prefetch requests (s3:ssd_pf): their own ring, one GPU writer, no acks
inline constexpr int kMaxConv = 64;     // conversation slots of the per-conversation use bitmap (request slots)
inline constexpr uint32_t kAckError = 1u;

struct alignas(64) GateReq {
  uint32_t seq;
  int32_t layer;
  int32_t expert;
  uint32_t epoch;
  uint32_t pad[12];
};
struct alignas(64) GateAck {
  uint32_t seq;        // written last (release)
  uint32_t flags;      // kAckError: no slot (the window's results are wrong; the host fails after the sync)
  uint64_t ptr;        // device-mapped address of the blob
  int32_t clear;       // table index to zero first (a transient slot's previous expert), -1 = none
  uint32_t pad[11];
};
struct alignas(64) GateWords {
  uint32_t head;       // GPU -> host: requests written up to this seq
  uint32_t pad0[15];
  uint32_t err;        // GPU -> host: gate errors (ack with kAckError)
  uint32_t n_wait;     // GPU -> host: layers that waited for the SSD (since the host zeroed it)
  uint64_t wait_ns;    // GPU -> host: summed wait of the gate for its acks (globaltimer), the SSD exposure's numerator
  uint32_t n_elided;   // GPU -> host (s3:gate_elide): SSD-only experts not read because S3's static policy skips all their cells
  uint32_t n_r7only;   // GPU -> host (diagnostic, every run): SSD reads of experts whose every cell of the layer is rank >= 7
  uint32_t n_live;     // GPU -> host (s3:q2_live): SSD-only experts not read (computed cells of rank >= q2_live only)
  uint32_t n_live_cells;  // GPU -> host (s3:q2_live): their cells, which k_plan skips (Reason::Q2)
  uint32_t pad1[8];
};
struct GateRegion {
  GateWords w;
  GateReq req[kGateRing];
  GateAck ack[kGateRing];
};
// SSD prefetch (s3:ssd_pf): the predictor's SSD-only picks for a later layer, read into a free RAM slot ahead of
// that layer's gate. Same word rules as the gate ring (requests, then the head word after __threadfence_system); the
// host never answers: the later gate request of the same expert merges with the read (or finds it landed).
struct PfWords {
  uint32_t head;
  uint32_t pad[15];
};
struct PfRegion {
  PfWords w;
  GateReq req[kPfRing];
};

// The CUDA side, given by the engine (or the vx-tier tool): registration, device memory, copies between windows.
struct DeviceOps {
  RegisterOps reg;
  std::function<uint64_t(size_t bytes)> dalloc;                       // device allocation (zeroed)
  std::function<void(uint64_t p)> dfree;
  std::function<void(uint64_t dst, const void* src, size_t bytes)> h2d; // synchronous (the stream is idle)
  std::function<void(void* dst, uint64_t src, size_t bytes)> d2h;
};

// S5 consumer adapter, NOT a second CPU completion producer. The aliasing owner
// must actually retain S3's context/pinned metadata until this tier is destroyed.
// All callbacks are bounded and nonblocking; observations use acquire. They must not
// reenter ExpertTier or close a claim word while a GPU publisher is running.
struct TierDrainBinding {
  uint64_t engine = 0, owner_generation = 0;
  uint32_t lane = 0;
  int32_t global_layer_begin = 0;
  std::shared_ptr<void> owner;
  exec::LayerDrainSource cpu;
  // S1 source ABI: actual S3 publisher/reader owner, same context as cpu.
  // Transient storage publication precedes the later CPU work-area token.
  exec::LayerSourceEndpoint source;
};

struct TierDrainSnapshot {
  uint64_t queued_parts = 0, queued_io = 0, pending_reads = 0, inflight_io = 0;
  uint64_t pending_acks = 0, callbacks = 0, blocked_reuse = 0, stale_clear_entries = 0;
  uint64_t pending_writebacks = 0;  // s3:excl: D2H copies into tier slots not ended yet (the stage owns their stream)
  uint32_t epoch = 0, gate_head = 0, gate_seen = 0;
  bool closing = false, joined = false, io_fault = false, service_stalled = false;
  bool io_empty() const {
    return queued_parts == 0 && queued_io == 0 && pending_reads == 0 && inflight_io == 0 &&
           pending_acks == 0 && callbacks == 0 && stale_clear_entries == 0 && pending_writebacks == 0 &&
           gate_head == gate_seen;
  }
};

struct TierConfig {
  uint64_t ram_bytes = 0;            // expert RAM budget (resident + transient slots)
  uint64_t l2_bytes = 0;             // unpinned L2 host RAM cache budget (0 = off; s3:tier_l2_gb)
  int transient_per_class = 0;       // 0 = n_used x 8 (one decode window of 8 rows), capped at 1/8 of the budget
  int qd = 32;                       // reads in flight (>= 16)
  int min_reserve = 4;               // free slots per class kept at every window boundary (at least)
  double reserve_margin = 1.5;       // x the recent peak of demand reads per window and class
  double hysteresis = 0.10;          // background bids must beat the rent by this much
  double ssd_fallback_gbs = 0.5;     // before the meter has seen a second of busy time (the probe's value)
  double read_lat_us = 100;          // added to bytes / rate in the SSD cost of one expert
  bool sync_io = false;              // test: no io_uring
  // Storage device emulation: issues real I/O reads to `shadow` at matching offsets (modulo shadow size), transfer sizes,
  // and queue depth so RateMeter measures target drive behavior while payload bytes are copied from page-cached mappings
  // of the model files (incurring one extra host memcpy per slab).
  std::filesystem::path shadow;  // payload bytes come from the tier's own read-only mappings of the model files
  bool static_ram = false;           // static-RAM ablation: keep the load-time RAM set fixed; serve misses via transient
                                     // slots only with no background admission
  // Idle re-layout: after idle_ms with no active decode window, reorganize RAM residency by current conversation value
  // via background bids while preserving the free demand reserve. Reads are paced in chunks of idle_chunk_ms of estimated
  // SSD service time, issuing the next chunk only after the previous one completes while still idle so an incoming window
  // contends with at most one small chunk of background I/O.
  bool idle_relayout = true;
  double idle_ms = 50;
  double idle_chunk_ms = 10;
  int bg_window_inflight = 4;  // max background reads in flight during an active window (demand reads take priority)
  // Sleep / wake persistence: writes learned per-expert usage counts ("layer expert count" lines, no prompt text) on
  // shutdown for seeding the next session's --popularity prior.
  std::filesystem::path stats_out;
  // OS page-cache reuse at load: slabs whose pages are resident in the OS page cache (mincore) are loaded via parallel
  // buffered pread at RAM bandwidth instead of O_DIRECT; page_cache_drop issues posix_fadvise(DONTNEED) afterward to
  // avoid double-buffering in both pinned RAM and OS page cache (disabled by default on shared hosts).
  bool page_cache = true;
  bool page_cache_drop = false;
  bool cold = false;                 // cold start: skip load-time expert reads; populate RAM via demand reads + warm_prior()
                                     // during generation while the VRAM market warms by usage
  std::vector<platform::LogicalCpu> touch_cpus;   // first touch of the arena (its NUMA node)
  int service_cpu = -1;              // logical CPU of the service thread (-1 = not pinned)
  // SSD prefetch (s3:ssd_pf): the prefetch ring exists only then (no extra device memory otherwise); each window boundary
  // frees pf_keep + the recent peak of prefetch reads per class on top of the demand reserve, and a prefetch read takes a
  // free resident slot only while more than the demand reserve stays free; at most pf_inflight on the device while a
  // window runs (demand reads first)
  bool prefetch = false;
  int pf_keep = 8;
  int pf_inflight = 8;
  // s3:tier_log=FILE (diagnostic, off; binary per-window SSD-tier event trace): per window at after_window,
  // little endian, packed - record 9 <4I 2Q 4d> type 9, epoch, reads, evictions | demand bytes, background bytes | demand
  // service us, gate wait us, free RAM GB, pool GB; then reads <2H 2B 2Q> layer, expert, kind (0 demand, 1 background,
  // 2 prefetch), flags (1 a gate waited, 2 a re-read), issue ns, done ns (host steady clock); then evictions <2H B B>
  // layer, expert, to (0 dropped to the SSD copy, 1 a VRAM victim's write-back into RAM), 0; record 10 <2I> type 10, epoch
  // + the RAM-resident bits, layers x experts / 32 words
  std::filesystem::path log;
  // s3:tier_guard=N (lossless, default 64; 0 = off): a resident admitted during one of the last N windows
  // leaves RAM at a window boundary only when no other resident can (RamMarket::set_guard)
  int guard = 64;
  // s3:gds=0|1|auto: runtime dlopen("libcufile.so") GPUDirect Storage (0 = follow VX_GDS, 1 = enable, -1 = force off)
  int gds = 0;
  // s3:stripe=path1:path2 (or VX_TIER_STRIPE_PATHS): multi-NVMe striped replica shard directories/files
  std::vector<std::filesystem::path> stripe_paths;
  // s3:tier_coalesce_gap=BYTES (or VX_TIER_COALESCE_GAP, default 64 KiB): max byte gap to merge adjacent expert slabs
  uint64_t coalesce_gap = 65536;
  int global_layer_begin = 0;
  UseParams use;
};

struct TierStats {
  uint64_t demand_reads = 0, demand_bytes = 0, demand_transient = 0, demand_merged = 0, demand_errors = 0;
  uint64_t bg_reads = 0, bg_bytes = 0, fill_reads = 0, fill_bytes = 0;
  uint64_t evictions = 0, published = 0;
  uint64_t relayouts = 0, relayout_bids = 0;  // idle re-layouts and the background reads they placed
  uint64_t pc_reads = 0, pc_bytes = 0;        // load reads served from the OS page cache (buffered pread)
  double pc_s = 0;
  double demand_service_us = 0;      // request seen -> ack, summed
  double memcpy_us = 0;              // bounce -> slot copies, summed
  double gate_wait_us = 0;           // the gate's exposed wait for SSD reads (critical path), summed over windows
  uint64_t gate_layers = 0;          // layers that waited
  uint64_t gate_elided = 0;          // s3:gate_elide: SSD reads not made (every cell of the expert skipped by S3's policy)
  uint64_t q2_live = 0, q2_live_cells = 0;  // s3:q2_live: SSD reads not made by the Q2 live set, and their cells
  // per-window SSD read byte breakdown diagnostics, counted in every tier run:
  uint64_t r7only = 0;               // demand reads of experts whose every cell of the layer has rank >= 7 (a q2_r7-like rule)
  uint64_t reread[6] = {};           // demand reads by distance to the item's last SSD read: first, <= 1, <= 4, <= 16, <= 64, > 64 windows
  uint64_t reread_same = 0;          // of reread[1]: in the same window (distance 0)
  uint64_t reread_near[2] = {};      // of reread[1]: the last read went to a resident slot [0] / a transient slot [1]
  double dup_gb_sum = 0;             // RAM copies of experts in VRAM, GB summed over windows (the average = the duplication)
  uint64_t windows = 0;
  // s3:excl: VRAM experts copied back into RAM (D2H of the VRAM slot) before they could become victims
  uint64_t writebacks = 0, writeback_bytes = 0, writeback_refused = 0;
  // s3:ssd_pf: requests seen, reads issued, skipped (in RAM / reading already / stale), no free slot; used = a gate
  // request of the same window found the read landed or merged with it; wasted = landed, not asked for in its window
  uint64_t pf_posted = 0, pf_reads = 0, pf_bytes = 0, pf_skipped = 0, pf_noroom = 0, pf_used = 0, pf_wasted = 0;
  // s3:tier_l2_gb: unpinned L2 host RAM cache hits, victim saves from L1, and load-time fills
  uint64_t l2_hits = 0, l2_saves = 0, l2_fills = 0;
  // S5 storage stack counters: coalesced same-file slab merges, zero-copy direct-to-slot reads, and GDS NVMe->VRAM DMA
  uint64_t coalesced_reads = 0, direct_slot_reads = 0, gds_reads = 0, gds_bytes = 0;
  uint64_t meter_bytes = 0;
  double meter_busy_s = 0.0;
};

class ExpertTier {
 public:
  ExpertTier(const TierConfig& cfg, int n_layers, int n_expert, std::vector<ExpertSource> layers,
             std::vector<std::filesystem::path> files, DeviceOps ops, bool defer_pool = false);
  ~ExpertTier();
  ExpertTier(const ExpertTier&) = delete;
  ExpertTier& operator=(const ExpertTier&) = delete;

  int n_layers() const { return NL_; }
  int n_expert() const { return E_; }
  size_t items() const { return static_cast<size_t>(NL_) * E_; }
  uint64_t blob(int layer) const { return src_[static_cast<size_t>(layer)].blob(); }

  // ---- load ----------------------------------------------------------------------------------------------------
  // Deferred-allocation mode: control tables, gate ring, and source metadata are ready, while the large expert arena is allocated later.
  // The caller seals the common parent and stage plan before materialize_pool(). No slot replan is allowed there.
  // Expert arena + L2 host RAM arena: resident slots + transient slots + L2 slots + alignment/2 MiB rounding.
  uint64_t planned_l1_bytes() const { return planned_ram_bytes_; }
  uint64_t planned_ram_bytes() const { return planned_ram_bytes_ + (use_os_standby_ ? 0 : planned_l2_bytes_); }
  uint64_t device_bytes() const { return device_bytes_; }  // actual DeviceOps allocations, excludes mapped host arenas
  bool pool_materialized() const { return pool_materialized_; }
  void materialize_pool();
  // P(used in a window) of every item from the last run / the popularity file (the long counts start there)
  void set_prior(const std::vector<double>& p_use);
  // place these items in RAM (value order, while slots last) and read them from the SSD; blocks. Returns the count.
  size_t fill(const std::vector<size_t>& items);
  // Read unique items into caller-owned blob-sized buffers, outside an active S3 window. done(i) runs on the
  // calling thread under the tier lock: it must not reenter the tier or wait on a GPU path needing its service.
  // Normal return means all bytes are ready, not that an enqueued H2D/GPU reader finished. The caller retains
  // destinations through this call and any later GPU reads. Callback failures are rethrown after completion
  // accounting; an exceptional return cancels outstanding caller writes/callbacks but is not transport drain.
  void read_into(const std::vector<std::pair<size_t, uint8_t*>>& jobs, const std::function<void(size_t)>& done);
  // GPUDirect Storage (GDS, s3:gds=1 / VX_GDS=1): direct NVMe -> VRAM DMA via runtime dlopen("libcufile.so").
  // Returns false cleanly when GDS is inactive or when the layer uses L4 lane-repacked host conversion.
  bool gds_active() const;
  bool read_into_vram(size_t item, uint64_t vram_dst, bool register_buf = false);
  bool read_into_vram(const std::vector<std::pair<size_t, uint64_t>>& jobs);
  void start();   // service thread (demand ring, background reads)
  void stop();    // legacy join only; refuses active lifetime until try_join_drained succeeds
  void bind_drain_source(TierDrainBinding binding);  // before first start/window; no rebinding
  // S1 first blocks engine submissions (including graph replay and PP), then calls
  // begin_close. This method closes S5 entry points; it cannot close the engine.
  void begin_close();  // service/poll/error ACK remain alive
  TierDrainSnapshot drain_snapshot() const;
  bool try_join_drained(uint32_t epoch, uint32_t final_gate_head);
  // try_join_drained proves S5 transport/source quiescence, not successful model
  // execution. Inspect snapshot.io_fault and the engine's error status separately.
#if defined(VX_S5_DRAIN_FIXTURE)
  void fixture_hold_io(bool hold) { q_->fixture_hold_completions(hold); }
#endif
  void set_io_hold_for_test(bool hold) noexcept;
  void save_popularity(const std::filesystem::path& p) const;

  // ---- tables ------------------------------------------------------------------------------------------------------
  const std::atomic<const uint8_t*>* host_blobs() const { return host_tab_.get(); }
  uint64_t dev_table() const { return dev_tab_; }
  uint64_t dev_ssd_bits() const { return dev_bits_; }
  uint64_t dev_conv_bits() const { return dev_conv_; }   // [kMaxConv][NL][E / 32] uses per conversation (gate writes)
  uint64_t dev_seq() const { return dev_seq_; }
  GateRegion* gate_host() const { return gate_; }
  uint64_t gate_dev() const { return gate_dev_; }
  uint64_t dev_ptr(size_t item) const { return dev_mirror_[item]; }   // host mirror of the device table
  bool in_ram(size_t item) const { return dev_mirror_[item] != 0; }

  // ---- window protocol (the owner thread, between windows) ------------------------------------------------------
  // Two steps around S3's own window start:
  //  prepare_window: publishes background landings, makes the free reserve (evictions), uploads the table patches.
  //    Call first in S3's before_launch (its grade-2 sources read dev_ptr() after this).
  //  start_window(in_vram): the SSD-only bits of the window (gate + Q2) - after S3 chose its VRAM victims, so a victim
  //    without a RAM copy counts as SSD-only (the window may use it after its slot left the device table).
  // before_window = both (tests).
  void prepare_window(uint32_t epoch, const std::vector<uint8_t>* core = nullptr, uint32_t core_epoch = 0);
  void start_window(const std::function<bool(size_t)>& in_vram);
  void abort_window() noexcept;
  void before_window(uint32_t epoch, const std::function<bool(size_t)>& in_vram) { prepare_window(epoch), start_window(in_vram); }
  // used_bits: S3's per-window use bits [NL][E / 32] (host copy), conv_rows: rows of each conversation in the window.
  // Reads the per-conversation bits the gate wrote, updates the use model and the values, clears transients, places
  // background bids (RAM value = P(used) * P(not in VRAM) * SSD time * exposure).
  void after_window(uint32_t epoch, const uint32_t* used_bits, const std::vector<std::pair<int, double>>& conv_rows,
                    const std::function<bool(size_t)>& in_vram, double vram_leave_rate);
  // ---- exclusive placement (s3:excl) -----------------------------------------------------------------------------
  // The value rule per expert instead of one rate for the whole VRAM set: P(leaves VRAM) = leave_of(i) for an item in
  // VRAM (S3 gives 1 in its victim zone, 0 in its hot core). A RAM copy of a hot-core expert is then worth nothing and
  // goes first when RAM needs room, so VRAM and RAM hold different experts (unique = VRAM + RAM). An item in VRAM without
  // a RAM copy is never an SSD read candidate (value 0 here); it comes back through write-back below.
  void after_window(uint32_t epoch, const uint32_t* used_bits, const std::vector<std::pair<int, double>>& conv_rows,
                    const std::function<bool(size_t)>& in_vram, const std::function<double(size_t)>& leave_of);
  // Return path of a VRAM expert without a RAM copy (between windows, owner thread). worth: does its RAM value (as if
  // it left VRAM) beat the rent of its class by the hysteresis - one rent pass per call; not worth = dropping it to the
  // SSD (no write) is the cheaper choice. writeback_begin reserves a slot (evicting a cheaper resident; the free demand
  // reserve stays), returns its host address for the D2H copy of the VRAM slot (nullptr = refused); writeback_end marks
  // it Ready after the copy: published at the next prepare_window, like a background read.
  void writeback_worth(const std::vector<size_t>& list, std::vector<uint8_t>& worth) const;
  uint8_t* writeback_begin(size_t item);
  void writeback_end(size_t item, bool ok);
  bool writeback_pending(size_t item) const;
  // SSD prefetch ring (s3:ssd_pf): device-mapped region and the device counter of posted requests; 0 when off
  uint64_t pf_dev() const { return pf_dev_; }
  uint64_t dev_pf_seq() const { return dev_pf_seq_; }
  // background warming (prefill routing, idle re-layout, cold-start order): bids by value, grade-2 reads
  void warm(const std::vector<std::pair<size_t, double>>& item_value);
  void end_conversation(int conv);  // normal request close after after_window; shares the service thread's mutex
  bool cold() const { return cfg_.cold; }
  // cold start: background reads of every item outside VRAM in prior order (the last run's popularity), while the
  // demand reserve stays free; in_vram may be null
  void warm_prior(const std::function<bool(size_t)>& in_vram);
  // prefill warming: routing counts of a prefill chunk at one layer (counts[E]) for conversation conv - recorded as
  // uses and placed as background bids by value
  void prefill_routing(int layer, const uint32_t* counts, int conv);
  // when the cold start's RAM fill is done (every background read landed), seconds since start(); < 0 while filling
  double warm_done_s() const { std::lock_guard<std::mutex> g(mu_); return warm_done_s_; }
  void set_window_running(bool on) { running_.store(on, std::memory_order_release); }

  // ---- prices ------------------------------------------------------------------------------------------------------
  double ssd_gbs() const;                        // measured sustained service rate
  double ssd_us(int layer) const;                // one expert of the layer from the SSD
  double exposure() const { std::lock_guard<std::mutex> g(mu_); return exposure_; }  // share of SSD read time the gate waited (critical path)
  double p_use(size_t item) const { std::lock_guard<std::mutex> g(mu_); return use_.p_use(item); }
  double rent() const { std::lock_guard<std::mutex> g(mu_); return mk_->rent(); }
  UseModel& use_model() { return use_; }
  const RamMarket& market() const { return *mk_; }
  TierStats stats() const;
  std::string describe() const;
  std::string status() const;
  const std::string& reg_note() const { return reg_note_; }
  int transient_per_class() const { return n_tr_; }
  uint64_t ram_bytes() const { return arena_.bytes() ? arena_.bytes() + l2_bytes() : 0; }
  uint64_t l2_bytes() const { return l2_arena_.bytes() ? l2_arena_.bytes() : (use_os_standby_ ? 0 : planned_l2_bytes_); }
  uint64_t os_standby_l2_bytes() const { return use_os_standby_ ? planned_l2_bytes_ : 0; }
  bool has_resident_ram() const { return total_cls_slots_ > 0 || l2_bytes() > 0; }
  uint64_t ssd_only_count() const;

 private:
  uint64_t plan_slots_for_budget(uint64_t ram, std::vector<RamClass>& rc);
  void plan_l2_slots_for_budget(uint64_t l2_b);
  void rebuild_market(const std::vector<RamClass>& rc);
  void register_uring_buffers();
  struct Part {
    size_t item = 0;
    int slab = 0;            // first slab (0 gate, 1 up, 2 down)
    int bounce = -1;
    uint64_t read_id = 0;
    uint8_t retries = 0;
    uint8_t slab_mask = 1;   // bitmask of slabs covered: bit 0 = gate, bit 1 = up, bit 2 = down
    int span_file = 0;       // tier file index of [span_beg, span_end)
    uint64_t span_beg = 0;
    uint64_t span_end = 0;
  };
  struct Pending {
    size_t item = 0;
    uint8_t* dst = nullptr;            // where the blob goes (slot or caller buffer)
    uint64_t dev = 0;                  // device address of dst (slots), 0 for caller buffers
    int parts_left = 3;
    int grade = 2;
    bool resident = true;              // a market slot (false: transient or caller buffer)
    bool caller = false;               // read_into: the caller's buffer, nothing of the tier changes
    int transient = -1;
    std::vector<uint32_t> acks;        // gate seqs waiting for it
    uint64_t t0 = 0;
    uint8_t log_flags = 0;             // s3:tier_log: 2 = a re-read of the item
    std::function<void(size_t)> done;  // read_into
    uint64_t read_id = 0, slot_generation = 0;
    uint32_t req_epoch = 0;
    bool retired_transient = false;
    bool retired_demand = false;
    bool failed = false;
    bool from_l2 = false;
  };
  struct XformJob {
    bool is_l2 = false;
    size_t item = 0;
    uint64_t read_id = 0;
    int bounce = -1;
    uint8_t slab_mask = 0;
    uint64_t a_aligned = 0;
    uint8_t* dst = nullptr;
    const uint8_t* l2_src = nullptr;
    uint64_t l2_bytes = 0;
    int l2_cls = -1;
    int l2_slot = -1;
  };
  struct XformUnit {
    const XformJob* job = nullptr;
    int slab = -1;
  };
  void service_loop();
  bool serve_gate(std::unique_lock<std::mutex>& lk);  // under mu_
  bool serve_pf();                                    // under mu_ (s3:ssd_pf)
  void after_window_impl(uint32_t epoch, const uint32_t* used_bits, const std::vector<std::pair<int, double>>& conv_rows,
                         const std::function<bool(size_t)>& in_vram, const std::function<double(size_t)>& leave_of,
                         bool excl);
  void issue(size_t item, uint8_t* dst, uint64_t dev, int grade, bool resident, int transient, std::function<void(size_t)> done,
             bool caller = false);
  void feed();
  void extract_l2_jobs(std::vector<XformJob>& jobs);
  void extract_completion(const SsdDone& d, std::vector<XformJob>& jobs);
  void exec_xform_unit(const XformUnit& u) const;
  double run_xform_batch(const std::vector<XformJob>& jobs);
  void finalize_xform_jobs(const std::vector<XformJob>& jobs, double batch_us);
  void xform_worker_loop();
  void finish(Pending& p);
  bool publish_transient(const Pending& p);
  void ack(uint32_t seq, uint64_t ptr, int32_t clear, uint32_t flags);
  int take_transient(std::unique_lock<std::mutex>& lk, int cls, int layer, uint32_t epoch, int32_t* clear);
  struct Transient;
  bool transient_drained(Transient& x);
  TierDrainSnapshot drain_snapshot_locked() const;
  void retire_window_demands_locked();
  void release_retired_transient_locked(const Pending& p) noexcept;
  void reject_pending_acks();
  uint8_t* slot_host(int cls, int slot) const;
  uint64_t slot_dev(int cls, int slot) const;
  uint8_t* l2_slot_host(int cls, int slot) const;
  void l2_drop(size_t item);
  void l2_put(size_t item, const uint8_t* src);
  double ssd_gbs_unlocked() const;
  double ssd_us_unlocked(int layer) const;
  double value_of(size_t item, bool vram, double leave) const;
  bool pump_unlocked(std::unique_lock<std::mutex>& lk, bool wait);  // feed + poll + parallel unlocked xform + finalize

  TierConfig cfg_;
  int NL_, E_;
  std::vector<ExpertSource> src_;
  std::vector<std::filesystem::path> files_;
  DeviceOps ops_;
  std::vector<int> cls_of_layer_;
  std::vector<uint64_t> cls_stride_, cls_base_;      // slot stride, arena offset of the class
  std::vector<int> cls_slots_;
  int total_cls_slots_ = 0;
  std::vector<uint64_t> tr_base_;                    // arena offset of the class's transients
  int n_tr_ = 0;
  struct Transient {
    int64_t item = -1;
    int layer = -1;
    uint32_t epoch = 0;
    uint64_t generation = 0;
    bool io_busy = false;
    exec::LayerSourcePublication publication{};
    exec::LayerDrainToken token{};
    bool token_bound = false;
  };
  std::vector<std::vector<Transient>> tr_;
  PinnedArena arena_;
  uint64_t planned_ram_bytes_ = 0;
  PinnedArena l2_arena_;                             // unpinned L2 host RAM cache (s3:tier_l2_gb)
  uint64_t planned_l2_bytes_ = 0;
  bool use_os_standby_ = false;
  std::vector<int> l2_cls_slots_;
  std::vector<uint64_t> l2_cls_base_;
  std::vector<int> l2_slot_;
  std::vector<std::vector<int>> l2_owner_;
  std::vector<std::vector<uint32_t>> l2_pin_;
  std::vector<std::vector<int>> l2_free_;
  std::vector<size_t> l2_hand_;
  std::deque<size_t> l2_queue_;
  size_t l2_protect_ = static_cast<size_t>(-1);
  uint64_t device_bytes_ = 0;
  bool pool_materialized_ = false;
  PinnedArena gate_arena_;
  GateRegion* gate_ = nullptr;
  uint64_t gate_dev_ = 0;
  uint64_t dev_tab_ = 0, dev_bits_ = 0, dev_conv_ = 0, dev_seq_ = 0;
  std::unique_ptr<std::atomic<const uint8_t*>[]> host_tab_;
  std::vector<uint64_t> dev_mirror_;
  std::vector<uint32_t> patch_idx_;                  // device-table entries to upload at the next boundary
  std::unique_ptr<RamMarket> mk_;
  UseModel use_;
  std::unique_ptr<SsdQueue> q_;
  std::vector<int> qfile_;                           // tier file index -> queue file index
  int shadow_file_ = -1;
  uint64_t shadow_size_ = 0;
  // shadow mode: independent read-only mappings of the model files owned by the tier so background service threads
  // remain valid if the caller's ModelFiles mapping is destroyed first during teardown
  std::vector<platform::MappedFile> own_maps_;
  std::vector<uint8_t*> bounce_;
  std::vector<int> bounce_free_;
  std::vector<Part> bpart_;                          // bounce -> the part read into it
  std::vector<uint8_t> bdemand_;                     // bounce -> 1 if a demand part
  int inflight_demand_ = 0, inflight_pf_ = 0;
  uint64_t bounce_bytes_ = 0;
  std::deque<Part> parts_queue0_, parts_queue_bg_, parts_queue_pf_;
  // s3:excl write-backs in flight (item -> RAM slot Moving until writeback_end)
  std::unordered_map<size_t, int> wb_;
  // s3:ssd_pf
  PinnedArena pf_arena_;
  PfRegion* pf_ = nullptr;
  uint64_t pf_dev_ = 0, dev_pf_seq_ = 0;
  uint32_t pf_seen_ = 0;
  std::unordered_map<size_t, uint32_t> pf_items_;    // prefetched item -> epoch of its request (until used or window end)
  std::vector<uint8_t> bpf_;                         // bounce -> 1 if a prefetch part
  std::vector<std::vector<uint32_t>> conv_bits_host_;
  std::unordered_map<size_t, Pending> pending_;
  std::unordered_map<uint64_t, Pending> retired_pending_;
  std::vector<size_t> landed_;                       // background landings waiting to be published
  std::vector<double> peak_demand_;                  // per class, decaying peak of demand reads per window
  std::vector<int> demand_now_;
  std::vector<double> peak_pf_;                      // s3:ssd_pf: the same for prefetch reads (the reserve keeps room)
  std::vector<int> pf_now_;
  std::vector<int> pf_floor_;                        // s3:ssd_pf: free slots per class a prefetch leaves to demand reads
  std::vector<uint32_t> last_read_w_;                // diagnostic: window (1-based) of each item's last SSD demand read, 0 = never
  std::vector<uint8_t> last_read_tr_;                // diagnostic: that read went to a transient slot
  // s3:tier_log: this window's read and eviction records until after_window writes them
  std::FILE* log_ = nullptr;
  std::vector<uint8_t> log_rd_, log_ev_;
  uint32_t log_nrd_ = 0, log_nev_ = 0;
  uint64_t log_bd_ = 0, log_bb_ = 0;
  void log_read(const Pending& p, uint8_t kind, uint64_t bytes);
  void log_evict(size_t item, uint8_t to);
  void log_window(uint32_t epoch, double gate_wait_us);
  double exposure_ = 1.0;
  uint32_t seen_seq_ = 0;
  uint32_t cur_epoch_ = 0;
  mutable std::mutex mu_;
  std::thread svc_;
  std::atomic<bool> stop_{false}, running_{false}, io_hold_for_test_{false};
  TierDrainBinding drain_;
  bool closing_ = false, joined_drained_ = false, ever_window_ = false, io_fault_ = false, service_fault_ = false;
  bool window_io_fault_ = false, batch_io_fault_ = false;
  void latch_scoped_io_fault(const Pending& pd, int64_t io_res = -1);
  uint64_t next_read_id_ = 0, next_slot_generation_ = 0, callbacks_ = 0, blocked_reuse_ = 0;
  TierStats st_;
  double ssd_read_us_ = 0;                           // demand read time of the last window (for exposure)
  std::unordered_map<uint32_t, int32_t> clear_of_;   // gate seq -> stale table entry its transient slot replaces
  bool filling_ = false;
  double t_start_ = 0, warm_done_s_ = -1;
  uint64_t last_end_ns_ = 0;
  bool relaid_ = true;
  bool in_window_ = false;  // prepare_window .. after_window (under mu_)
  bool stats_saved_ = false;
  std::string reg_note_;                             // pinned register limit probe, when the first register failed
  // page-cache reuse: per model file the cached-page map (built at the first load read) and a buffered handle
  std::vector<std::vector<uint8_t>> pc_map_;
  std::vector<std::unique_ptr<BufferedFile>> pc_file_;
  bool pc_ready_ = false;
  bool slab_cached(int file, uint64_t off, uint64_t len) const;
  // reads the cached ones of `items` (dst per item) with buffered preads on several threads; returns which were done
  std::vector<uint8_t> read_cached(const std::vector<std::pair<size_t, uint8_t*>>& items);
  int relayout();                     // under mu_; one chunk, returns the bids made (0 = RAM already holds the best)
  bool warming_ = false;
  bool caller_reading_ = false;
  bool coalesce_on_ = true;
  uint64_t coalesce_gap_ = 65536;
  uint64_t inflight_transforms_ = 0;
  std::condition_variable io_pump_cv_;
  std::mutex xform_mu_;
  std::condition_variable xform_cv_work_, xform_cv_done_;
  std::vector<std::thread> xform_threads_;
  const XformUnit* xform_units_ = nullptr;
  size_t xform_n_units_ = 0;
  std::atomic<size_t> xform_next_{0};
  uint64_t xform_gen_ = 0;
  int xform_active_ = 0;
  bool xform_busy_ = false;
  bool xform_stop_ = false;
  std::exception_ptr xform_err_;
};

}  // namespace vx::tier
