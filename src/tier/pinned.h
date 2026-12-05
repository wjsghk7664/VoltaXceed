#pragma once
// Pinned host memory arenas for the RAM tier and state parking.
//  - Linux: anonymous mmap + MADV_HUGEPAGE, parallel first-touch across the target logical CPUs so pages fault onto the
//    local NUMA node with 2 MiB transparent huge pages, followed by cudaHostRegister (mapped + portable) rather than
//    slower single-threaded cudaHostAlloc.
//  - Windows: _aligned_malloc fallback for host portability.
//  - GPU registration is injected via RegisterOps callbacks so the host tier library compiles without a direct CUDA
//    dependency.
//  - Pinned registration limit probe: attempt to register the planned arena size; if the GPU driver refuses, binary-search
//    the largest prefix that succeeds without reallocating host memory.
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "platform/platform.h"

namespace vx::tier {

struct RegisterOps {
  // register [p, p + bytes) mapped; returns the device address (0 = refused)
  std::function<uint64_t(void* p, uint64_t bytes)> reg;
  std::function<void(void* p)> unreg;
};

class PinnedArena {
 public:
  PinnedArena() = default;
  // bytes rounded up to 2 MiB; touched by one thread per entry of `cpus` (empty = 8 unpinned threads)
  PinnedArena(uint64_t bytes, const std::vector<platform::LogicalCpu>& cpus, int max_threads = 16);
  ~PinnedArena();
  PinnedArena(PinnedArena&& o) noexcept;
  PinnedArena& operator=(PinnedArena&& o) noexcept;
  PinnedArena(const PinnedArena&) = delete;
  PinnedArena& operator=(const PinnedArena&) = delete;

  // register the whole arena (true) or nothing; dev() is then the device address of base()
  bool register_with(const RegisterOps& ops);
  void unregister();
  uint8_t* base() const { return base_; }
  uint64_t bytes() const { return bytes_; }
  uint64_t dev() const { return dev_; }
  bool registered() const { return dev_ != 0; }
  double touch_s() const { return touch_s_; }
  double register_s() const { return reg_s_; }
  void release();   // unregister + unmap (sleep mode)
  void leak() noexcept { base_ = nullptr; bytes_ = 0; dev_ = 0; ops_ = {}; }

 private:
  uint8_t* base_ = nullptr;
  uint64_t bytes_ = 0, dev_ = 0;
  double touch_s_ = 0, reg_s_ = 0;
  RegisterOps ops_;
};

struct RegisterLimit {
  uint64_t asked = 0, ok = 0;     // largest size that registered (== asked when the first try worked)
  int tries = 0;
  double seconds = 0;
  std::string note;
};
// Probe on an existing (touched) arena: registers prefixes, unregisters each. step_min = resolution of the search.
RegisterLimit probe_register_limit(PinnedArena& a, const RegisterOps& ops, uint64_t step_min = 1ull << 30);

}  // namespace vx::tier
