#pragma once
// Persistent disk cache for load-time Q8_0 -> K-quant (Q4_K / Q5_K / Q6_K) dense & head requantization.
// Cuts repeated startup time on 8-12 GB cards (where VX_AUTO_VRAM_PLAN Rung 5b or manual VX_DENSE_RQ /
// VX_HEAD_RQ requantizes Q8_0 matrices) from ~10-15s of CPU work down to <0.5s sequential NVMe reads.
//
// Controlled by VX_RQ_CACHE (default "1"; set "0"/"off"/"false" to disable; VX_RQ_CACHE_DIR overrides path).

#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <string>
#include <string_view>

#include "kern/dense_hcq8.h"
#include "platform/platform.h"

namespace vx::kern::dense {

inline bool rq_cache_enabled() {
  const char* s = std::getenv("VX_RQ_CACHE");
  if (!s || !*s) return true;
  std::string v(s);
  for (char& ch : v) {
    if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
  }
  return !(v == "0" || v == "off" || v == "false" || v == "no");
}

inline std::filesystem::path rq_cache_dir() {
  if (const auto custom = platform::env_utf8("VX_RQ_CACHE_DIR"); custom && !custom->empty()) {
    return platform::utf8_path(*custom);
  }
  const std::filesystem::path base = platform::cache_dir();
  if (base.empty()) return {};
  return base / "rq_cache";
}

struct RqCacheKey128 {
  uint64_t hi = 0;
  uint64_t lo = 0;
};

inline RqCacheKey128 rq_cache_hash_key(std::string_view key) noexcept {
  // Independent 64-bit FNV-1a + splitmix-seeded second lane (128-bit collision resistance).
  uint64_t h1 = 14695981039346656037ULL;
  uint64_t h2 = 0x9e3779b97f4a7c15ULL;
  for (unsigned char c : key) {
    h1 ^= static_cast<uint64_t>(c);
    h1 *= 1099511628211ULL;
    h2 ^= static_cast<uint64_t>(c) + 0x9e3779b97f4a7c15ULL + (h2 << 6) + (h2 >> 2);
    h2 *= 0xbf58476d1ce4e5b9ULL;
  }
  h1 ^= h1 >> 33;
  h1 *= 0xff51afd7ed558ccdULL;
  h1 ^= h1 >> 33;
  h2 ^= h2 >> 30;
  h2 *= 0x94d049bb133111ebULL;
  h2 ^= h2 >> 31;
  return {h1, h2};
}

struct RqCacheHeader {
  char magic[8];
  uint64_t key_hi;
  uint64_t key_lo;
  uint64_t payload_bytes;
};
static_assert(sizeof(RqCacheHeader) == 32, "RqCacheHeader must be 32 bytes");

inline bool rq_cache_try_load(const std::filesystem::path& dir, const RqCacheKey128& k,
                              uint8_t* dst, size_t dst_bytes) noexcept {
  if (dir.empty() || !dst || dst_bytes == 0) return false;
  try {
    const std::filesystem::path fp = dir / std::format("{:016x}_{:016x}.vxrq", k.hi, k.lo);
    std::error_code ec;
    if (!std::filesystem::is_regular_file(fp, ec) || ec) return false;
    const uint64_t fsz = std::filesystem::file_size(fp, ec);
    if (ec || fsz != sizeof(RqCacheHeader) + static_cast<uint64_t>(dst_bytes)) return false;
    std::ifstream in(fp, std::ios::binary);
    if (!in) return false;
    RqCacheHeader hdr{};
    in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!in || std::memcmp(hdr.magic, "VXRQ0002", 8) != 0 ||
        hdr.key_hi != k.hi || hdr.key_lo != k.lo || hdr.payload_bytes != static_cast<uint64_t>(dst_bytes)) {
      return false;
    }
    in.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(dst_bytes));
    return static_cast<bool>(in) && in.gcount() == static_cast<std::streamsize>(dst_bytes);
  } catch (...) {
    return false;
  }
}

inline bool rq_cache_try_store(const std::filesystem::path& dir, const RqCacheKey128& k,
                               const uint8_t* data, size_t bytes) noexcept {
  if (dir.empty() || !data || bytes == 0) return false;
  try {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) return false;
    static std::atomic<uint64_t> seq{0};
    const uint64_t id = seq.fetch_add(1, std::memory_order_relaxed);
    const std::filesystem::path dst_fp = dir / std::format("{:016x}_{:016x}.vxrq", k.hi, k.lo);
    const std::filesystem::path tmp_fp = dir / std::format("{:016x}_{:016x}.{}.tmp", k.hi, k.lo, id);
    RqCacheHeader hdr{};
    std::memcpy(hdr.magic, "VXRQ0002", 8);
    hdr.key_hi = k.hi;
    hdr.key_lo = k.lo;
    hdr.payload_bytes = static_cast<uint64_t>(bytes);
    {
      std::ofstream out(tmp_fp, std::ios::binary | std::ios::trunc);
      if (!out) return false;
      out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
      out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(bytes));
      out.flush();
      if (!out) {
        out.close();
        std::filesystem::remove(tmp_fp, ec);
        return false;
      }
    }
    std::filesystem::rename(tmp_fp, dst_fp, ec);
    if (ec) {
      // On Windows rename over an existing destination may fail if raced by another worker; remove & retry once.
      std::error_code ec2;
      std::filesystem::remove(dst_fp, ec2);
      ec.clear();
      std::filesystem::rename(tmp_fp, dst_fp, ec);
      if (ec) {
        std::filesystem::remove(tmp_fp, ec2);
        return false;
      }
    }
    return true;
  } catch (...) {
    return false;
  }
}

inline std::string rq_cache_build_key_str(std::string_view path_id, uint64_t file_size, int64_t mtime_ns,
                                          int tp_rank, int tp_world, int k_heads, int full_k_heads, int vd, int g_ratio,
                                          std::string_view tensor_name, uint64_t abs_offset, uint64_t tensor_nbytes,
                                          uint32_t src_type, int shard_kind, int shard_a, int shard_b,
                                          int shard_base_row, int shard_sub_rows,
                                          int nr, int nc, uint32_t dst_type, size_t dst_bytes) {
  return std::format(
      "VXRQ2|{}|{}|{}|tp={}/{}|gdn={}:{}:{}:{}|{}|{}|{}|{}|{}:{}:{}:{}:{}|{}x{}|{}|{}",
      path_id, file_size, mtime_ns,
      tp_rank, tp_world, k_heads, full_k_heads, vd, g_ratio,
      tensor_name, abs_offset, tensor_nbytes, src_type,
      shard_kind, shard_a, shard_b, shard_base_row, shard_sub_rows,
      nr, nc, dst_type, dst_bytes);
}

inline bool requant_q8_0_mat_cached(const uint8_t* src, int nr, int nc, uint32_t dst_type,
                                    uint8_t* dst, std::string_view cache_key_str,
                                    bool* cache_hit_out = nullptr) {
  if (cache_hit_out) *cache_hit_out = false;
  const size_t dst_rb = requant_k_row_bytes(dst_type, nc);
  if (nr <= 0 || nc <= 0 || (nc % 256) != 0 || dst_rb == 0) return false;
  const size_t dst_bytes = static_cast<size_t>(nr) * dst_rb;
  const bool use_cache = rq_cache_enabled() && !cache_key_str.empty();
  std::filesystem::path dir;
  RqCacheKey128 key{};
  if (use_cache) {
    dir = rq_cache_dir();
    key = rq_cache_hash_key(cache_key_str);
    if (rq_cache_try_load(dir, key, dst, dst_bytes)) {
      if (cache_hit_out) *cache_hit_out = true;
      return true;
    }
  }
  requant_q8_0_mat_parallel(src, nr, nc, dst_type, dst);
  if (use_cache) {
    (void)rq_cache_try_store(dir, key, dst, dst_bytes);
  }
  return true;
}

}  // namespace vx::kern::dense
