#include "offload/cpu_lane.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace vx::offload;

namespace {
uint32_t xorshift32(uint32_t& s) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}

int run_case(bool act_q8) {
  constexpr int H = 256, FF = 512, NC = 8, MR = 4, E = 2, n_items = 4;
  Layout L;
  L.init(H, NC, MR);
  std::vector<uint8_t> shm(L.total + 64, 0);
  const uintptr_t p = reinterpret_cast<uintptr_t>(shm.data());
  View v{reinterpret_cast<uint8_t*>((p + 63) & ~uintptr_t{63}), L};

  LayerFmt lf{};
  lf.t_gu = 22u;   // IQ2_S (exercises Q8_64P q/d/bs cache under act_q8)
  lf.t_down = 8u;  // Q8_0
  lf.gu_row = 82;
  lf.down_row = (FF / 32) * 34;
  lf.slab_gu = static_cast<int64_t>(FF) * lf.gu_row;
  lf.slab_down = static_cast<int64_t>(H) * lf.down_row;
  lf.blob = 2 * lf.slab_gu + lf.slab_down;
  lf.nc = NC;
  for (int c = 0; c <= NC; ++c) lf.cb[c] = static_cast<uint16_t>(c * (FF / NC));

  uint32_t rng = act_q8 ? 0x12345678u : 0x87654321u;
  std::vector<uint8_t> blobs(static_cast<size_t>(E) * static_cast<size_t>(lf.blob));
  for (size_t i = 0; i < blobs.size(); ++i) blobs[i] = static_cast<uint8_t>(xorshift32(rng) & 0xffu);
  for (int e = 0; e < E; ++e) {
    uint8_t* b = blobs.data() + static_cast<size_t>(e) * static_cast<size_t>(lf.blob);
    for (int r = 0; r < 2 * FF; ++r) b[static_cast<size_t>(r) * lf.gu_row] = 0x00, b[static_cast<size_t>(r) * lf.gu_row + 1] = 0x38;
    for (int r = 0; r < H; ++r)
      for (int blk = 0; blk < FF / 32; ++blk)
        b[2 * lf.slab_gu + static_cast<size_t>(r) * lf.down_row + static_cast<size_t>(blk) * 34] = 0x00,
        b[2 * lf.slab_gu + static_cast<size_t>(r) * lf.down_row + static_cast<size_t>(blk) * 34 + 1] = 0x38;
  }
  std::vector<HostExpert> ex(E);
  for (int e = 0; e < E; ++e) ex[e].blob = blobs.data() + static_cast<size_t>(e) * static_cast<size_t>(lf.blob);
  for (int a = 0; a < kAreas; ++a) {
    AreaHdr* h = v.hdr(a);
    h->n_items = n_items, h->n_chunks = NC, h->n_units = n_items * NC, h->n_rows = MR;
    for (int k = 0; k < n_items; ++k) h->slot[k] = static_cast<uint8_t>(k);
  }

  CpuLaneConfig cfg;
  cfg.p_cpus.resize(4);
  cfg.act_q8 = act_q8;
  cfg.spin_us = 200;
  CpuLane lane(cfg, v, {lf}, E, ex, H, FF);
  lane.start();

  const int item_rows[n_items][4] = {{0, 1, -1, -1}, {1, 2, 3, -1}, {0, 1, 2, 3}, {0, 1, -1, -1}};
  const int item_T[n_items] = {2, 3, 4, 2};
  std::vector<double> ref_part(static_cast<size_t>(NC) * kItemRows * H);
  std::vector<float> ref_x(static_cast<size_t>(kItemRows) * H), ref_h(static_cast<size_t>(kItemRows) * lane.max_nn());

  for (uint32_t step = 1; step <= 24; ++step) {
    const int a = static_cast<int>(step & 3u);
    const uint64_t gen = (step % 3u == 0u) ? static_cast<uint64_t>(step * 2u - 3u) : static_cast<uint64_t>(step * 2u);
    std::atomic_ref<uint64_t>(*v.claim(a)).store(static_cast<uint64_t>(step) << 32, std::memory_order_release);
    std::atomic_ref<uint64_t>(*v.fin(a)).store(static_cast<uint64_t>(step) << 32, std::memory_order_release);
    for (int r = 0; r < MR; ++r)
      for (int i = 0; i < H; ++i)
        v.x(a, r)[i] = static_cast<float>(static_cast<int32_t>(xorshift32(rng) % 2001) - 1000) * 1e-3f;
    AreaHdr* h = v.hdr(a);
    h->epoch = step, h->area_generation = gen;
    for (int k = 0; k < n_items; ++k) {
      *v.item(a, k) = {0, k % E, step, static_cast<uint16_t>(item_T[k]), 0, step, {}};
      for (int r = 0; r < item_T[k]; ++r) v.rows(a, k)[r] = {item_rows[k][r], static_cast<int16_t>(r), 0, 1.0f};
      for (int c = 0; c < NC; ++c) v.desc(a, k, c)->ticket = step, v.desc(a, k, c)->take = 0;
    }
    std::atomic_ref<uint32_t>(h->prog).store(step, std::memory_order_release);
    std::atomic_ref<uint32_t>(v.g()->prog).store(step, std::memory_order_release);
    const std::atomic_ref<uint64_t> fn(*v.fin(a));
    while (static_cast<uint32_t>(fn.load(std::memory_order_acquire)) < h->n_units) {}

    for (int k = 0; k < n_items; ++k) {
      const int T = item_T[k];
      for (int r = 0; r < T; ++r) std::memcpy(ref_x.data() + static_cast<size_t>(r) * H, v.x(a, item_rows[k][r]), sizeof(float) * H);
      for (int c = 0; c < NC; ++c)
        lane.compute_chunk(0, k % E, c, ref_x.data(), H, T, ref_part.data() + static_cast<size_t>(c) * kItemRows * H, H, ref_h.data());
      for (int r = 0; r < T; ++r)
        for (int i = 0; i < H; ++i) {
          double acc = ref_part[static_cast<size_t>(r) * H + i];
          for (int c = 1; c < NC; ++c) acc += ref_part[(static_cast<size_t>(c) * kItemRows + r) * H + i];
          const float expected = static_cast<float>(acc), got = v.sum(a, k, r)[i];
          if (std::memcmp(&expected, &got, sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL act_q8=%d step=%u k=%d r=%d i=%d expected=%g got=%g\n", act_q8 ? 1 : 0, step, k, r, i, expected, got);
            lane.stop();
            return 1;
          }
        }
    }
  }
  lane.stop();
  lane.rethrow_if_faulted();
  return lane.stats().late_writes == 0 ? 0 : 1;
}
}  // namespace

int main() {
  if (run_case(true) != 0 || run_case(false) != 0) return 1;
  std::puts("cpu_lane_cache_fixture: PASS");
  return 0;
}
