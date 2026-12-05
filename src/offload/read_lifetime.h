#pragma once
// Candidate host protocol, NOT a substitute for S1/S5's real CPU/GPU/IO completion callbacks.
// Single scheduler owner. Worker threads must post ACKs to that owner.
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>
namespace vx::offload {
struct ReadKey {
  uint64_t engine = 0, lane = 0, epoch = 0, policy_generation = 0, view_generation = 0;
  int layer_global = 0;
  uint64_t publication_generation = 0;
  bool operator==(const ReadKey&) const = default;
};
enum class ReadDomain : uint8_t { Gpu, Side, Cpu, Ssd };
struct ReadTicket {
  ReadKey key;
  uint64_t generation = 0, serial = 0;
  ReadDomain domain = ReadDomain::Cpu;
};
class ReadLifetime {
 public:
  void begin(ReadKey key) {
    if (open_ || pending_ != 0) throw std::logic_error("read lifetime: previous submissions/readers not drained");
    key_ = key; ++generation_; cancelled_ = false; open_ = true; records_.clear();
  }
  ReadTicket issue(ReadDomain domain) {
    if (!open_ || cancelled_) throw std::logic_error("read lifetime: submissions closed");
    const ReadTicket t{key_, generation_, next_serial_, domain};
    records_.push_back({t, false, false});  // no state mutation if allocation fails
    ++next_serial_; ++pending_;
    return t;
  }
  void stop_submissions() { open_ = false; }
  void cancel() { cancelled_ = true; open_ = false; }  // NOT completion
  bool publish_once(const ReadTicket& t) {
    Record* r = find(t);
    if (!r || r->done || r->published || cancelled_) return false;
    r->published = true;
    return true;
  }
  bool complete(const ReadTicket& t) {
    Record* r = find(t);
    if (!r || r->done) return false;
    r->done = true; --pending_;
    return true;
  }
  bool drained() const { return !open_ && pending_ == 0; }
  void require_reusable() const {
    if (!drained()) throw std::logic_error("read lifetime: GPU/side/CPU/SSD ACKs required before reuse/unload");
  }
  size_t pending() const { return pending_; }
 private:
  struct Record { ReadTicket ticket; bool done, published; };
  Record* find(const ReadTicket& t) {
    if (!(t.key == key_) || t.generation != generation_) return nullptr;
    for (auto& r : records_) if (r.ticket.serial == t.serial && r.ticket.domain == t.domain) return &r;
    return nullptr;
  }
  ReadKey key_;
  uint64_t generation_ = 0, next_serial_ = 1;
  size_t pending_ = 0;
  bool open_ = false, cancelled_ = false;
  std::vector<Record> records_;
};
}  // namespace vx::offload
