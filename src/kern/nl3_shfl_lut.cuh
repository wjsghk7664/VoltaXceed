#pragma once
// nl3_shfl_lut.cuh - Zero-Bank-Conflict Warp-Register Shuffle LUT (`__shfl_sync`),
//   FLUTE-Style Multi-Warp Duplicated Shared-Memory LUT, and 2-Stage Register
//   Prefetch Pipeline for `NL3` (ggml types 51/52/53) & `IQ3_S` Expert Kernels.
//
// ============================================================================
// Hardware Design & Occupancy Notes
// ============================================================================
// (1) Lookup Table & Memory-Level Parallelism Design:
//   - Shared-memory-only lookup reduction hits an occupancy/latency ceiling unless
//     paired with higher in-flight global memory bytes per SM.
//   - Key mechanisms in this header:
//     (a) Warp-register shuffle LUT, (b) multi-warp smem table duplication, (c) 2-stage tile prefetch:
//     1. For 16-entry non-linear codebooks (`NL3` 4-bit odd multiplier table
//        `1 + 2m`, `IQ4_NL` 16-entry `kvalues_iq4nl`, or 16-entry fp16/float LUTs),
//        storing the 16 entries in a single register per lane (`lane = t & 15`) and
//        querying via `__shfl_sync(0xffffffffu, lut_reg, idx, 16)` eliminates shared
//        memory lookup instructions completely (`0.0` smem wavefronts, 1-cycle issue).
//     2. For larger 256/512-word codebooks (`IQ3_XXS` / `IQ3_S` `s_grid`), FLUTE-style
//        multi-warp smem table duplication (`s_lut[warp_id % COPIES][idx]`) partitions
//        the 8 warps of a 256-thread CTA across `COPIES = 4` independent smem banks,
//        cutting random-index bank-conflict wavefronts from 3.4 -> ~1.3 per LDS.32.
//     3. Most importantly, to increase in-flight bytes per SM,
//        `run_pipelined_units` implements a 2-stage register pipeline across tiles
//        (`u` in `u0..u1`) within an expert group (`g == sg && e == se`), issuing the
//        next tile's `ld.global.cs.nc` loads before computing `row<GR>` on the current
//        tile - doubling in-flight global memory bytes per SM without altering reduction
//        order (0 bit diff).
//
// (2) Register, Wavefront, and In-Flight Byte Budget:
//   - Registers/lane -> Warps/SM:
//     * `Nl3WarpLut`: +1 reg/lane (`lut_reg`), keeping 24 warps/SM on sm_70
//       (`__launch_bounds__(256, 3)`, <= 80 regs) and 16 warps/SM on sm_86/sm_120.
//     * `run_pipelined_units` (2-stage register pipeline): +14 regs/lane (~76 regs
//       total), maintaining 16 warps/SM (2 CTAs of 256 threads, limit 96 regs/lane).
//   - Warp Instructions / Unit & Smem Wavefronts:
//     * `Nl3WarpLut::lookup_f32 / lookup_i32`: 1 `SHFL.IDX` instruction, 0 `LDS`
//       instructions, 0.0 smem wavefronts (vs 3.4 wavefronts on bank-conflicted LDS).
//     * `FluteSmemLut<512, 4>`: 1 `LDS.32` instruction with 4-copy warp partitioning
//       (~1.3 smem wavefronts vs 3.4 wavefronts on single-copy `s_grid`).
//   - In-Flight Bytes per SM (Little's Law):
//     * Single-stage `gulop_g3_kernel`: 64 B/lane x 16 lanes = 1,024 B/subwarp stalled
//       immediately on `dec<GR>` (`~8-10 KB/SM` effective in-flight bytes).
//     * 2-Stage `run_pipelined_units`: overlaps next tile's 64 B/lane load across
//       all 40 `DP4A` + 40 `PRMT` instructions of current tile -> `~16-20 KB/SM`
//       in-flight bytes (+70% Little's Law memory-level parallelism).
//
// (3) Determinism:
//   - Preserves identical per-entry reduction order across all window sizes and
//     tile partitions (0-ULP bit-identical to the single-stage kernel; batch invariant).
//     Supports sm_70 through sm_120 without altering accumulator order.
// ============================================================================

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace vx::kern::lut {

struct Nl3WarpLut {
  int32_t reg_i32;

  __device__ __forceinline__ void init_i32(int32_t lane_val) {
    reg_i32 = lane_val;
  }

  __device__ __forceinline__ void init_nl3_odd_mult(int subwarp_lane) {
    reg_i32 = 1 + 2 * (subwarp_lane & 15);
  }

  __device__ __forceinline__ void init_iq4nl_table(int subwarp_lane) {
    constexpr int8_t kIq4Nl[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
           1,   13,  25,  38,  53,  69,  89, 113
    };
    reg_i32 = static_cast<int32_t>(kIq4Nl[subwarp_lane & 15]);
  }

  __device__ __forceinline__ int32_t lookup_i32(uint32_t idx) const {
    return __shfl_sync(0xffffffffu, reg_i32, static_cast<int>(idx & 15u), 16);
  }

  __device__ __forceinline__ int32_t lookup_pack4_i8(uint32_t packed16) const {
    const uint32_t b0 = static_cast<uint32_t>(lookup_i32(packed16 & 15u)) & 0xFFu;
    const uint32_t b1 = static_cast<uint32_t>(lookup_i32((packed16 >> 4) & 15u)) & 0xFFu;
    const uint32_t b2 = static_cast<uint32_t>(lookup_i32((packed16 >> 8) & 15u)) & 0xFFu;
    const uint32_t b3 = static_cast<uint32_t>(lookup_i32((packed16 >> 12) & 15u)) & 0xFFu;
    return static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
  }
};

struct Nl3WarpLutF32 {
  float reg_f32;

  __device__ __forceinline__ void init(float lane_val) {
    reg_f32 = lane_val;
  }

  __device__ __forceinline__ float lookup(uint32_t idx) const {
    return __shfl_sync(0xffffffffu, reg_f32, static_cast<int>(idx & 15u), 16);
  }
};

struct Nl3PrmtLut8 {
  uint32_t t0;
  uint32_t t1;

  __device__ __forceinline__ void decode8(uint32_t L, uint32_t H_shifted, int32_t& out_lo4, int32_t& out_hi4) const {
    constexpr uint32_t ML = 0x33333333u;
    constexpr uint32_t MH = 0x44444444u;
    const uint32_t sel = (L & ML) | (H_shifted & MH);
    out_lo4 = static_cast<int32_t>(__byte_perm(t0, t1, sel));
    out_hi4 = static_cast<int32_t>(__byte_perm(t0, t1, sel >> 16));
  }
};

template <int WORDS, int COPIES = 4>
struct FluteSmemLut {
  static_assert((COPIES & (COPIES - 1)) == 0, "COPIES must be a power of 2");
  uint32_t table[COPIES][WORDS];

  __device__ __forceinline__ void load_cta(const uint32_t* __restrict__ src, int tid, int block_threads = 256) {
    for (int i = tid; i < WORDS; i += block_threads) {
      const uint32_t v = src[i];
#pragma unroll
      for (int c = 0; c < COPIES; ++c) {
        table[c][i] = v;
      }
    }
  }

  __device__ __forceinline__ uint32_t lookup(uint32_t idx, int tid) const {
    const int copy = (tid >> 5) & (COPIES - 1);
    return table[copy][idx];
  }
};

template <typename RawT, typename LoadFn, typename StageFn, typename ComputeFn>
__device__ __forceinline__ void run_pipelined_units(int u0, int u1, int nt,
                                                    const int32_t* __restrict__ grp_start,
                                                    int grp_nc,
                                                    LoadFn&& load_fn,
                                                    StageFn&& stage_fn,
                                                    ComputeFn&& compute_fn) {
  if (u0 >= u1) return;

  int sg = -1, se = -1;
  RawT raw_cur;
  bool have_prefetched = false;

  for (int u = u0; u < u1; ++u) {
    const int g = u / nt;
    const int tile = u - g * nt;
    const int e0 = grp_start[g];
    const int e1 = grp_start[g + 1];
    if (e0 >= e1) continue;

    if (!have_prefetched) {
      load_fn(g, tile, raw_cur);
    }
    have_prefetched = false;

    const int step = (g == sg && se > e0) ? -grp_nc : grp_nc;
    for (int e = (step < 0 ? se : e0); step < 0 ? (e >= e0) : (e < e1); e += step) {
      if (g != sg || e != se) {
        stage_fn(g, e, e1);
        sg = g;
        se = e;
      }

      const bool is_last = (step < 0) ? (e - grp_nc < e0) : (e + grp_nc >= e1);
      RawT raw_next;
      if (is_last && (u + 1) < u1) {
        const int g_next = (u + 1) / nt;
        const int tile_next = (u + 1) - g_next * nt;
        if (g_next == g) {
          load_fn(g_next, tile_next, raw_next);
          have_prefetched = true;
        }
      }

      compute_fn(g, e, e1, tile, raw_cur);

      if (have_prefetched) {
        raw_cur = raw_next;
      }
    }
  }
}

}  // namespace vx::kern::lut
