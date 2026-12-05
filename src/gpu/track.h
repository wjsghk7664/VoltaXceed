#pragma once
// Engine track hook interface: how the S2 / S3 / S4 / S5 / S7 tracks plug into the engine without
// editing it. A window runs a fixed table of steps; for each step the first registered track whose step() returns true
// enqueues it, otherwise S1's built-in code does. Track code is compiled into the engine's translation unit (the
// engine is one CUDA TU: the device tables need no RDC) through src/gpu/tracks.cuh, one include line per track in
// merge order. Include this header only there (it uses Engine::Impl and CUDA types).
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include "gpu/engine.h"
#include "exec/close_coordinator.h"

namespace vx::gpu {

// Steps of a window, in order. Ple runs on the PLE layer only; Gdn or Qsa by the layer's kind.
enum class Step : uint8_t { Input, Ple, HcAttn, Gdn, Qsa, Inject, HcFfn, Moe, Head, Output, Count };
const char* step_name(Step s);

struct StepCtx {
  Engine::Impl& e;
  WindowKind kind;
  int R;           // rows of the graph being captured (its R bucket)
  int layer;       // -1 for Input / Head / Output
  bool timed;      // timing variant: a step stamps its own sub-phases at e.stamp_base(layer) + k (Moe: k = 2..5)
  cudaStream_t st;
  // Experts another stage already holds on the device for this window - device table
  // [layer][expert] of device addresses, 0 = not held (S4's streamed layer ranges in a mixed window). The Moe step of
  // the window's decode rows may read a held expert instead of pulling it (S3). nullptr = none.
  const uint64_t* held_experts = nullptr;
};

struct Track {
  const char* name = "";                                      // "s3" / "s2" / "s4": registry impl and --track-off name
  void (*add_kernels)(kern::Registry&) = nullptr;             // impl = name; Unverified until reference-checked
  bool (*place)(Engine::Impl&) = nullptr;                     // true = placed the experts itself (S1's static market skipped)
  void (*on_load)(Engine::Impl&) = nullptr;                   // after placement, before graph capture
  bool (*step)(Step, StepCtx&) = nullptr;                     // true = enqueued this step; false = next track, then built-in
  void (*begin_window)(Engine::Impl&, const WindowIn&) = nullptr;  // host, after the engine filled the inputs, before launch
  void (*end_window)(Engine::Impl&, const WindowIn&, StepOut&) = nullptr;  // host, after the stream sync
  // R buckets of the kinds it serves (leave empty for others): 1..8, then multiples of 8 up to kMaxWindowRows (the
  // GEMV family runs per 8-row chunk). Called once at load, before the window buffers are sized for the largest bucket
  // of any kind (Engine::Impl::rows_cap) - so before place / on_load. Config supplies
  // the preallocated stage attachment and this engine's row limits; no live CUDA work here.
  void (*buckets)(const Config&, WindowKind, std::vector<int>&) = nullptr;
  // S4 note 1: a track that executes whole windows of some kinds itself (Prefill / Mixed: layer-ordered passes, its own
  // streams) instead of a graph. For such a window the engine checks the rows, calls begin_window, then run_window -
  // which must fill `out` and may call e.fill_inputs() and e.run_step() for rows it runs through the decode steps -
  // then advances the committed rows and calls end_window.
  bool (*serves)(WindowKind) = nullptr;
  bool (*run_window)(Engine::Impl&, const WindowIn&, StepOut&) = nullptr;
  // S7: the engine is being destroyed while the process goes on (e.g. startup trials loading candidates one after the
  // other, or sleep mode freeing VRAM): the track frees what it holds for this engine, before the engine frees its memory.
  void (*on_unload)(Engine::Impl&) = nullptr;
  // Close never stops a service needed to ACK an existing GPU wait. drain runs
  // after the main stream is quiescent and must include all owned side work.
  void (*begin_close)(Engine::Impl&) = nullptr;
  exec::DrainState (*drain)(Engine::Impl&) = nullptr;
  int release_order = 1000;
  void (*prepare)(Engine::Impl&) = nullptr;
  bool (*plan_placement)(Engine::Impl&, offload::loss::StagePlanRecord&) = nullptr;
  void (*seal_placement)(Engine::Impl&, const offload::loss::ProtectedMask&) = nullptr;
  // Called once every graph of the engine (base and owner tracks) is captured, before the first window.
  void (*after_capture)(Engine::Impl&) = nullptr;
  // Host cleanup if an exception aborts between begin_window and end_window completion.
  void (*abort_window)(Engine::Impl&, bool victims_untouched) = nullptr;
};

// Registered tracks in registration (= include = merge) order.
bool add_track(const Track& t);
const std::vector<Track>& tracks();

}  // namespace vx::gpu

// Static registration from a track's engine_track.cuh: `const vx::gpu::Track kMyTrack{...}; VX_TRACK(kMyTrack);`
#define VX_TRACK(var) [[maybe_unused]] static const bool var##_registered = ::vx::gpu::add_track(var)
