// Device weight memory that outlives one Engine instance (multi-arm benchmark runs with --arms):
// within one process the next engine takes over the immutable weights the previous one uploaded - S1's
// dense arena, the drafter's MTP tensors and its resident experts, the quantized draft head - instead of uploading them again,
// so only the S3 re-placement moves weights between arms. Each block is keyed by what it holds (layout and source); a
// block is lent to one engine at a time. Off (the default, and every run without --arms) take() finds nothing and give()
// frees: today's behaviour.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace vx::gpu {

struct WeightCache {
  struct Item {
    std::string key;
    void* d = nullptr;
    size_t bytes = 0;
    bool lent = false;
    std::vector<uint8_t> hc_up_positive;  // optional proof for immutable dense Q8 buffers, in dense-list order
    int dev = -1;
  };
  std::mutex mu;
  std::vector<Item> items;
  bool on = false;
  size_t taken = 0, given = 0;  // blocks handed over / kept, for the bench report
};
inline WeightCache& weight_cache() {
  static WeightCache c;
  return c;
}
inline bool weight_cache_on() {
  auto& c = weight_cache();
  std::lock_guard<std::mutex> g(c.mu);
  return c.on;
}
// The block cached under `key` with exactly `bytes`, now lent to the caller; nullptr when there is none (a block of the
// same key and another size is freed: the layout changed).
inline void* weight_cache_take(const std::string& key, size_t bytes, std::vector<uint8_t>* hc_up_positive = nullptr) {
  if (hc_up_positive) hc_up_positive->clear();
  int dev = -1;
  cudaGetDevice(&dev);
  auto& c = weight_cache();
  std::lock_guard<std::mutex> g(c.mu);
  if (!c.on) return nullptr;
  for (size_t i = 0; i < c.items.size(); ++i) {
    auto& it = c.items[i];
    if (it.key != key || it.lent || it.dev != dev) continue;
    if (it.bytes != bytes) {
      cudaFree(it.d);
      c.items.erase(c.items.begin() + static_cast<std::ptrdiff_t>(i));
      return nullptr;
    }
    if (hc_up_positive) *hc_up_positive = it.hc_up_positive;
    it.lent = true;
    ++c.taken;
    return it.d;
  }
  return nullptr;
}
// An engine is done with a weight block it uploaded or took: kept for the next engine while the cache is on, else freed.
inline void weight_cache_give(const std::string& key, void* d, size_t bytes, const std::vector<uint8_t>* hc_up_positive = nullptr) noexcept {
  if (!d) return;
  try {
    auto& c = weight_cache();
    std::lock_guard<std::mutex> g(c.mu);
    for (size_t i = 0; i < c.items.size(); ++i) {
      auto& it = c.items[i];
      if (it.d != d) continue;
      if (!c.on) {
        int cur_dev = -1;
        (void)cudaGetDevice(&cur_dev);
        if (it.dev >= 0 && it.dev != cur_dev) (void)cudaSetDevice(it.dev);
        (void)cudaFree(it.d);
        if (cur_dev >= 0 && it.dev != cur_dev) (void)cudaSetDevice(cur_dev);
        c.items.erase(c.items.begin() + static_cast<std::ptrdiff_t>(i));
        return;
      }
      if (hc_up_positive) it.hc_up_positive = *hc_up_positive;
      it.lent = false;
      return;
    }
    if (!c.on) {
      (void)cudaFree(d);
      return;
    }
    int dev = -1;
    (void)cudaGetDevice(&dev);
    c.items.push_back({key, d, bytes, false, hc_up_positive ? *hc_up_positive : std::vector<uint8_t>{}, dev});
    ++c.given;
  } catch (...) {
    (void)cudaFree(d);
  }
}
// Free every block no engine holds (the end of a bundle) and switch the cache on or off.
inline void weight_cache_reset(bool on) noexcept {
  auto& c = weight_cache();
  std::lock_guard<std::mutex> g(c.mu);
  int cur_dev = -1;
  (void)cudaGetDevice(&cur_dev);
  int active_dev = cur_dev;
  for (size_t i = c.items.size(); i-- > 0;)
    if (!c.items[i].lent) {
      if (c.items[i].dev >= 0 && c.items[i].dev != active_dev) {
        (void)cudaSetDevice(c.items[i].dev);
        active_dev = c.items[i].dev;
      }
      (void)cudaFree(c.items[i].d);
      c.items.erase(c.items.begin() + static_cast<std::ptrdiff_t>(i));
    }
  if (cur_dev >= 0 && active_dev != cur_dev) (void)cudaSetDevice(cur_dev);
  c.on = on;
}
// 64-bit FNV-1a of a layout description (the cache keys)
inline unsigned long long weight_key_hash(const std::string& s) {
  unsigned long long h = 1469598103934665603ull;
  for (unsigned char ch : s) h = (h ^ ch) * 1099511628211ull;
  return h;
}

}  // namespace vx::gpu
