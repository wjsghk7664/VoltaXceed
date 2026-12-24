#pragma once
// Compatibility forwarding header: canonical implementation lives in src/spec/topk_sliced.cuh
// (supports sm_70+ with Codex R2 P0-2 exact 536 B shard stride and zero global static CUDA caches).
#include "spec/topk_sliced.cuh"
