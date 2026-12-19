#pragma once
// Pure-host PP V-regime (All-VRAM) prefill microbatch chunk policy.
// Separated into a standalone header so host-only tests (-DVX_CUDA=OFF) can verify chunk selection directly.

#include <algorithm>
#include <cstddef>

namespace vx::gpu {

// Select the PP prefill pass chunk size in V-regime (all experts resident in VRAM across stages).
// When every stage has >= 4096 chunk and sub-chunk workspace headroom (e.g. 24-32 GB cards) and the
// prompt exceeds 2048 tokens, using chunk=4096 keeps 1 pass = 1 sub-chunk (zero extra VRAM) while
// cutting redundant MoE expert weight reads across passes by 2.6x-4x on 4K-32K prompts.
// Tight-workspace rigs (min_sub < 4096 or min_chunk < 4096) keep the conservative 1024/1536/2048 ladder.
inline int select_pp_v_regime_chunk(size_t tokens, int min_chunk, int min_sub) {
  const int legacy_target = tokens <= 24576 ? 1024 : (tokens <= 65536 ? 1536 : 2048);
  const int target = (min_chunk >= 4096 && min_sub >= 4096 && tokens > 2048) ? 4096 : legacy_target;
  return std::min(min_chunk, target);
}

}  // namespace vx::gpu
