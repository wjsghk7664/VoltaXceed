#pragma once
// Multi-card pipeline stages inside one process.
// Each card runs a gpu::Engine over a contiguous range of model layers (Config::layer_begin / layer_end). Between two
// stages only the window's HC streams move: the sending stage's GPU writes them straight into the next card's VRAM
// (P2P posted stores) and orders them with a system-scope fence before a flag word (GPU-scope fences
// alone are insufficient with >= 4 CTAs; cudaMemcpy + events cost 1.3 ms per window). The receiving stage's graph starts with a
// kernel that waits for that flag. The engine-side part is src/multi/engine_track.cuh (an engine-hook track, compiled
// into the engine's translation unit); these functions are defined there.
#include <cstdint>
#include <string>

namespace vx::gpu {
class Engine;
}

namespace vx::multi {

// Per stage, summed over the windows since the last call (device clock of the stage's own card, so differences only).
struct StageTimes {
  uint64_t windows = 0;
  double wait_us = 0;   // the stage's graph reached its input step -> the previous stage's data was seen (idle inside)
  double recv_us = 0;   // data seen -> copied into the engine's HC streams
  double busy_us = 0;   // own layers (+ head on the last stage): input ready -> send start / output step
  double send_us = 0;   // send start -> the last CTA's flag store
  uint32_t errors = 0;  // receive timeouts (the previous stage never sent)
};

// The stage's place in the pipeline (from Config::track_opts "s7": stage=K;stages=N); false = not a pipeline stage.
bool stage_info(const gpu::Engine& e, int* k, int* n);
// After every stage engine is built: `from` sends its HC streams into `to`'s inbox from now on - `to`'s VRAM (peer access
// from `from`'s device to `to`'s enabled, or the same card), or with host_mailbox a pinned host buffer both cards map
// (boards without P2P between the two cards).
void link_stages(gpu::Engine& from, gpu::Engine& to, bool host_mailbox = false);
bool host_link(const gpu::Engine& to);  // the stage's incoming link is the host mailbox
// End-to-end check of a link outside the graphs: a known pattern of the largest window through the inbox, compared on
// the receiving card. Returns "" or what went wrong.
std::string check_link(gpu::Engine& from, gpu::Engine& to);
// Window epochs must agree between stages (every window goes through every stage).
uint32_t stage_epoch(const gpu::Engine& e);
int stage_max_decode_rows(const gpu::Engine& e);
void set_stage_wavefront(gpu::Engine& e, bool on);
void validate_stage_submission(gpu::Engine& e);  // checks every bound peer before the first pipeline launch
StageTimes take_stage_times(gpu::Engine& e);

}  // namespace vx::multi
