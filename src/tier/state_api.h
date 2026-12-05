#pragma once
// Request state migration across VRAM, pinned host RAM, and SSD. Host header (no
// CUDA types); functions are compiled inside the engine's translation unit (tier/engine_track.cuh), where the
// engine's internal state pools are visible.
// A request's state comprises GDN recurrent state + conv history, the PLE conv-history ring, the indexer
// raw-key ring, the KV pages and pooled indexer keys for its active positions, and host metadata (token history, position,
// last EOS). state_out() copies this state to pinned RAM (and optionally spills to SSD via O_DIRECT) once the request's
// last window has drained between windows, then closes the slot; state_in() allocates any free slot and restores the
// payload bit-for-bit so generation resumes seamlessly.
// state_out/state_in below cover the base Engine only. S2's complete opaque SlotSnapshot, including MTP, is stored
// through tier/slot_state_store.h. S6 owns its save/close/restore boundary and separate sampler/grammar CPU state.
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace vx::gpu {
class Engine;
}

namespace vx::tier {

struct StateImage {
  int pos = 0, last_eos = -1;
  std::vector<int32_t> hist;
  uint64_t bytes = 0;                 // state bytes (excluding the host part)
  std::shared_ptr<uint8_t> ram;       // pinned RAM copy (nullptr once it lives only on the SSD)
  std::filesystem::path file;         // SSD copy ("" = none)
  uint64_t file_bytes = 0;            // bytes written (padded to 4 KiB)
  double d2h_s = 0, write_s = 0;      // time of the copy out / of the SSD write
};

// Existing StateImage storage, without opening/closing or restoring any request. The allocated image retains its
// real pool owner across Engine unload. Spill keeps RAM on write/sync failure; a successful spill drops that RAM.
// The SSD file contains only opaque payload bytes padded to 4 KiB; host metadata stays in the image object.
uint64_t state_image_storage_bytes(uint64_t bytes);
StateImage state_image_allocate(gpu::Engine& e, uint64_t bytes);
void state_image_spill(StateImage& img, const std::filesystem::path& file);
// dst remains owned by the caller until this synchronous call has drained its actual SSD reads, including failure.
void state_image_read(const StateImage& img, uint8_t* dst, uint64_t capacity);

// Copy request `req` out and close it. to_ssd = also write the image to `file` and drop the RAM copy.
StateImage state_out(gpu::Engine& e, int req, bool to_ssd = false, const std::filesystem::path& file = {});
// Open a request and fill it from the image (RAM copy, else the file). Returns the request slot (-1: none free).
// in_s = the time it took (read + H2D).
int state_in(gpu::Engine& e, const StateImage& img, double* in_s = nullptr);
// QSA selection dump of the S5 track (--track-opt s5:qsa_dump=FILE): records only while on, tagged with the phase
extern int qsa_dump_phase;   // 0 = prompt, 1 = generated
extern bool qsa_dump_on;

// Pre-registered pinned pool for state images (conversation parking): a single THP-backed arena touched and registered
// with the GPU at startup, carved first-fit in 2 MiB units to avoid per-snapshot cudaHostAlloc overhead.
// state_out() allocates from this pool when space is available and falls back to cudaHostAlloc otherwise. Returns false if
// the register was refused or the S5 track is disabled. The engine owns its pool
// binding; live StateImage RAM deleters retain the actual pool after engine unload.
bool state_pool_reserve(gpu::Engine& e, uint64_t bytes);
uint64_t state_pool_free_bytes(gpu::Engine& e);

// Bytes of one request's state at position pos (the ledger's number: GDN + conv + PLE + indexer ring + KV + pooled).
uint64_t state_bytes(gpu::Engine& e, int pos);

}  // namespace vx::tier
