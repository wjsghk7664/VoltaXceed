#pragma once
// Bounds-checked 128-bit GGML type bitset (type IDs 0..127) with zero shift UB.
// Replaces raw uint64_t bitmasks where canonical IDs >= 64 (VTQ 64..69, MXFP8 70,
// VXQ 80..92, ATXQ 96..108, TXQ 112..117) previously risked shift-count UB or x86-64
// mod-64 aliasing against legacy GGML IDs 0..63.
#include <cstdint>

namespace vx::kern {

struct GgmlTypeBitset {
  uint64_t lo = 0;
  uint64_t hi = 0;

  static constexpr int kMaxTypes = 128;

  constexpr void set(int id) noexcept {
    if (id < 0 || id >= kMaxTypes) return;
    if (id < 64) {
      lo |= (uint64_t{1} << static_cast<unsigned>(id));
    } else {
      hi |= (uint64_t{1} << static_cast<unsigned>(id - 64));
    }
  }

  constexpr void clear(int id) noexcept {
    if (id < 0 || id >= kMaxTypes) return;
    if (id < 64) {
      lo &= ~(uint64_t{1} << static_cast<unsigned>(id));
    } else {
      hi &= ~(uint64_t{1} << static_cast<unsigned>(id - 64));
    }
  }

  constexpr bool test(int id) const noexcept {
    if (id < 0 || id >= kMaxTypes) return false;
    if (id < 64) return ((lo >> static_cast<unsigned>(id)) & uint64_t{1}) != 0;
    return ((hi >> static_cast<unsigned>(id - 64)) & uint64_t{1}) != 0;
  }

  constexpr bool any() const noexcept { return (lo | hi) != 0; }

  constexpr GgmlTypeBitset operator|(const GgmlTypeBitset& o) const noexcept {
    return GgmlTypeBitset{lo | o.lo, hi | o.hi};
  }
  constexpr GgmlTypeBitset operator&(const GgmlTypeBitset& o) const noexcept {
    return GgmlTypeBitset{lo & o.lo, hi & o.hi};
  }
  constexpr GgmlTypeBitset operator~() const noexcept {
    return GgmlTypeBitset{~lo, ~hi};
  }
  constexpr bool operator==(const GgmlTypeBitset& o) const noexcept = default;

  static constexpr GgmlTypeBitset all() noexcept { return GgmlTypeBitset{~uint64_t{0}, ~uint64_t{0}}; }
  static constexpr GgmlTypeBitset none() noexcept { return GgmlTypeBitset{0, 0}; }
  static constexpr GgmlTypeBitset from_lo(uint64_t m) noexcept { return GgmlTypeBitset{m, 0}; }
  static constexpr GgmlTypeBitset from_bits(uint64_t lo_m, uint64_t hi_m) noexcept {
    return GgmlTypeBitset{lo_m, hi_m};
  }
};

}  // namespace vx::kern
