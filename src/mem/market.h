#pragma once
// Unified memory-tier market interface: residency in a memory tier is decided by a single per-byte currency equal to
// the link or storage transfer time saved per window multiplied by the fraction of that time exposed on the critical
// path (1.0 in static placement). Every consumer of capacity bids in the same currency: expert chunks, KV blocks,
// drafter weights, PLE pages, and request state objects. The market's eviction threshold is its rent, which a new bid
// must beat. Both VRAM and host RAM tiers implement this interface.
//
// Life of a placement, one state per (item, tier):
//   Absent -> Reserved (bid granted, room set aside) -> Moving (copy in flight) -> Ready (readable)
//   Ready -> Leased (one or more readers hold it for a window epoch; refcount) -> Ready (all released)
//   Ready -> Evicting (no lease; copy-back if this tier holds the only copy) -> Absent
//   Moving fails -> Absent here, the source copy stays the authoritative one. The source is dropped only after the
//   destination is Ready and the source's readers have released it.
// acquire() is the only way to read: it checks residency and takes the lease in one step (no gap where an eviction can
// slip in) and says why it failed. Every placement has a generation number; a lease names it, so a slot reused for
// another item is never mistaken for the old one. Shared items (a common prompt prefix) count references; the first
// write to a shared item copies it (copy on write) and the writer gets a new item.
// Device tables: kernels do not call acquire() - they read device tables (the expert slot table
// vram_ptr, the KV block tables). A market that moves things publishes only Ready placements into those tables, at a
// window boundary in stream order; an eviction first removes the item from the tables and frees its slot only after every
// window that may have read the old entry has finished (a completed-epoch word, compared with exec::vx_reached).
// Threads: one serial owner calls a Market (the scheduler thread); other threads send it requests. Static placement is
// sealed by the loader before execution begins.
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vx::mem {

// PlePage = one SSD page of the PLE table held in RAM (the engine's PLE row cache) and DrafterBody = the MTP
// drafter's body beyond its head. Both are valued by transfer time saved multiplied by critical-path exposure, so PLE
// rows and drafter weights compete with experts under a single unified budget.
enum class ItemKind : uint8_t {
  Expert = 0,
  KvBlock = 1,
  DrafterHead = 2,
  RequestState = 3,
  HcCopy = 4,
  PlePage = 5,
  DrafterBody = 6
};
enum class Tier : uint8_t { Vram = 0, Ram = 1, Ssd = 2 };
const char* tier_name(Tier t);

enum class State : uint8_t { Absent = 0, Reserved = 1, Moving = 2, Ready = 3, Leased = 4, Evicting = 5 };

struct Item {
  ItemKind kind = ItemKind::Expert;
  int32_t layer = -1;
  int32_t id = -1;   // expert id, KV block id, request slot ...
  bool operator==(const Item& o) const { return kind == o.kind && layer == o.layer && id == o.id; }
};
struct ItemHash {
  size_t operator()(const Item& i) const {
    return (static_cast<size_t>(i.kind) << 56) ^ (static_cast<size_t>(static_cast<uint32_t>(i.layer)) << 32) ^
           static_cast<uint32_t>(i.id);
  }
};

struct Bid {
  Item item;
  uint64_t bytes = 0;
  double value = 0;           // critical-path time saved per window (us) while in this tier
  double horizon = 1;         // windows over which the value holds
  double per_byte() const { return bytes ? value / static_cast<double>(bytes) : 0.0; }
};

struct Placement {
  Item item;
  Tier tier = Tier::Vram;
  State state = State::Absent;
  uint32_t gen = 0;        // generation of this placement (bumped on every new placement of the slot)
  uint64_t slot = 0;       // offset / slot id in the tier's arena
  uint32_t leases = 0;     // readers holding it
  uint32_t shared = 1;     // owners (copy on write when > 1 and someone writes)
};

enum class Acquire : uint8_t { Ok = 0, Absent = 1, NotReady = 2, Evicting = 3, Failed = 4 };

struct Lease {
  Item item;
  Tier tier = Tier::Vram;
  uint32_t gen = 0;
  uint64_t slot = 0;
  uint32_t epoch = 0;      // window epoch it was taken for
};

class Market {
 public:
  using EvictFn = std::function<void(const Item&, Tier to)>;
  virtual ~Market() = default;
  virtual std::string name() const = 0;
  virtual Tier tier() const = 0;
  virtual uint64_t capacity() const = 0;
  virtual uint64_t used() const = 0;
  // Ask for a place: true = Reserved (room set aside; the caller moves the bytes and calls ready()), false = the rent is
  // above the bid or there is no room. Items already placed here answer true without a second reservation.
  virtual bool bid(const Bid& b) = 0;
  // Value per byte a new item has to beat (the cheapest admitted bid; 0 while there is free room).
  virtual double rent() const = 0;
  virtual State state(const Item& it) const = 0;
  // Residency check + lease in one step. Ok fills `out`; the reasons say whether waiting can help.
  virtual Acquire acquire(const Item& it, uint32_t epoch, Lease* out) = 0;
  virtual void release(const Lease& l) = 0;
  // Release every lease of a window epoch (the window has drained, work.h rule 5).
  virtual void release_epoch(uint32_t epoch) = 0;
  // Move bookkeeping: begin (Reserved -> Moving), done (Moving -> Ready) or failed (-> Absent, source stays authoritative).
  virtual void moving(const Item& it) = 0;
  virtual void ready(const Item& it, bool ok) = 0;
  // Take an item out (it moves to tier `to`); false if it is leased, moving, or not here. The handler hears every eviction.
  virtual bool evict(const Item& it, Tier to) = 0;
  void on_evict(EvictFn f) { evict_fn_ = std::move(f); }

 protected:
  EvictFn evict_fn_;
};

// Fixed placement: collect all bids, then admit the best value per byte until capacity (ties: lower layer, lower id,
// so the placement is reproducible). seal() places the admitted items as Ready (the engine copies them at start-up,
// before the first window). After seal() every new bid is refused and nothing is evicted (S1).
class StaticMarket final : public Market {
 public:
  StaticMarket(std::string name, Tier tier, uint64_t capacity) : name_(std::move(name)), tier_(tier), cap_(capacity) {}
  std::string name() const override { return name_; }
  Tier tier() const override { return tier_; }
  uint64_t capacity() const override { return cap_; }
  uint64_t used() const override { return used_; }
  bool bid(const Bid& b) override;
  double rent() const override { return rent_; }
  State state(const Item& it) const override;
  Acquire acquire(const Item& it, uint32_t epoch, Lease* out) override;
  void release(const Lease& l) override;
  void release_epoch(uint32_t epoch) override;
  void moving(const Item&) override {}
  void ready(const Item&, bool) override {}
  bool evict(const Item&, Tier) override { return false; }  // static: nothing moves while running

  void seal();                                   // run the fixed placement over the collected bids
  bool sealed() const { return sealed_; }
  const std::vector<Bid>& admitted() const { return order_; }   // in admission order
  bool resident(const Item& it) const { return admitted_.count(it) > 0; }
  size_t bids() const { return pending_.size(); }

 private:
  std::string name_;
  Tier tier_;
  uint64_t cap_ = 0, used_ = 0;
  double rent_ = 0;
  bool sealed_ = false;
  std::vector<Bid> pending_, order_;
  std::unordered_map<Item, Placement, ItemHash> admitted_;
  std::unordered_map<uint32_t, std::vector<std::pair<Item, uint32_t>>> epoch_leases_;  // epoch -> (item, gen) leased
};

}  // namespace vx::mem
