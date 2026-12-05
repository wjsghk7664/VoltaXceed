#pragma once
// Counter-based random numbers for sampling: u = Philox(seed, position, node, draw).
// Philox4x32-10 (Salmon et al., "Parallel random numbers: as easy as 1, 2, 3", SC'11; the same constants as
// Random123 / cuRAND's philox4x32_10, written here from the paper). Host and device: the same counter gives the same
// bits everywhere, a rollback needs no generator state, and the batch does not matter.
#include <cstdint>

#if defined(__CUDACC__)
#define VX_PHX_HD __host__ __device__
#else
#define VX_PHX_HD
#endif

namespace vx::spec {

// What a uniform is used for: the counters of different uses never meet.
enum class Draw : uint32_t {
  Draft = 0,     // a sampled draft token drawn from q' (drafting side)
  Accept = 1,    // the acceptance test of draw `draw` at a position
  Residual = 2,  // the token sampled from the residual (or from p when nothing was proposed)
  Plain = 3,     // non-speculative sampling (spec off) of the token at `position`
};

struct PhiloxKey {
  uint32_t k0, k1;
};

VX_PHX_HD inline void philox_round(uint32_t (&c)[4], const PhiloxKey& k) {
  const uint64_t p0 = static_cast<uint64_t>(0xD2511F53u) * c[0];
  const uint64_t p1 = static_cast<uint64_t>(0xCD9E8D57u) * c[2];
  const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32), lo0 = static_cast<uint32_t>(p0);
  const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32), lo1 = static_cast<uint32_t>(p1);
  c[0] = hi1 ^ c[1] ^ k.k0;
  c[1] = lo1;
  c[2] = hi0 ^ c[3] ^ k.k1;
  c[3] = lo0;
}

// Philox4x32-10 of counter (c0, c1, c2, c3) under the 64-bit key.
VX_PHX_HD inline void philox4x32_10(uint32_t (&c)[4], PhiloxKey k) {
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
  for (int i = 0; i < 10; ++i) {
    philox_round(c, k);
    if (i < 9) {
      k.k0 += 0x9E3779B9u;
      k.k1 += 0xBB67AE85u;
    }
  }
}

// One uniform in [0, 1) with 53 random bits: u = Philox(seed, position, node, draw | use << 24).
VX_PHX_HD inline double uniform(uint64_t seed, int32_t position, int32_t node, int32_t draw, Draw use) {
  uint32_t c[4] = {static_cast<uint32_t>(position), static_cast<uint32_t>(node),
                   (static_cast<uint32_t>(draw) & 0x00ffffffu) | (static_cast<uint32_t>(use) << 24), 0x56584e31u /* "VXN1" */};
  philox4x32_10(c, PhiloxKey{static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32)});
  const uint64_t bits = (static_cast<uint64_t>(c[0]) << 21) ^ (static_cast<uint64_t>(c[1]) >> 11);  // 53 bits
  return static_cast<double>(bits & ((1ull << 53) - 1)) * (1.0 / 9007199254740992.0);
}

}  // namespace vx::spec
