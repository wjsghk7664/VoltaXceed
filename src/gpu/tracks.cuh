#pragma once
// Track include slots. One line per track, in merge order
// (S3 -> S7 -> S2 -> S4). Each line includes the track's src/<track>/engine_track.cuh, which defines its step functions,
// registers them with VX_TRACK and may include its own kernels. S1 adds the line when it merges a track.
#include "offload/engine_track.cuh"  // S3 offloading core
#include "tier/engine_track.cuh"  // S5 memory tier
#include "multi/engine_track.cuh"  // S7 transfers canonical input/output before S2's local Tree steps
#include "spec/engine_track.cuh"
#include "prefill/engine_track.cuh"
#include "serve/engine_track.cuh"
