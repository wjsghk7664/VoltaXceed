// S5 page-cache reuse, see page_cache.h.
#include "tier/page_cache.h"

#include <algorithm>
#include <cstddef>
#include <limits>

#include "core/error.h"
#include "platform/platform.h"

#if defined(__linux__)
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cstdio>
#endif

namespace vx::tier {

Residency residency(const std::filesystem::path& p, uint64_t off, uint64_t len, uint64_t grain) {
  Residency r;
  r.off = off, r.len = len, r.grain = std::max<uint64_t>(grain, 4096);
  if (len == 0 || off > std::numeric_limits<uint64_t>::max() - len ||
      len > std::numeric_limits<uint64_t>::max() - (r.grain - 1))
    return r;
  const uint64_t n = (len + r.grain - 1) / r.grain;
  r.cached.assign(static_cast<size_t>(n), 0);
#if defined(__linux__)
  const int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return r;
  struct FdGuard {
    int fd;
    ~FdGuard() { if (fd >= 0) ::close(fd); }
  } fd_guard{fd};
  const long pg_s = sysconf(_SC_PAGESIZE);
  if (pg_s <= 0) return r;
  const uint64_t pg = static_cast<uint64_t>(pg_s);
  const uint64_t a = off / pg * pg, b = off + len;
  if (b - a > std::numeric_limits<uint64_t>::max() - (pg - 1)) return r;
  // one bit per page of [a, b), filled in pieces of 1 GiB (the mapping only names the pages; mincore faults none in)
  std::vector<uint8_t> page((b - a + pg - 1) / pg, 0);
  constexpr uint64_t kPiece = 1ull << 30;
  std::vector<unsigned char> vec;
  bool ok = true;
  for (uint64_t s = a; s < b; s += kPiece) {
    const uint64_t mlen = (std::min(b, s + kPiece) - s + pg - 1) / pg * pg;
    void* m = mmap(nullptr, mlen, PROT_READ, MAP_SHARED, fd, static_cast<off_t>(s));
    if (m == MAP_FAILED) {
      ok = false;
      break;
    }
    struct MapGuard {
      void* p;
      size_t n;
      ~MapGuard() { if (p && p != MAP_FAILED) munmap(p, n); }
    } map_guard{m, static_cast<size_t>(mlen)};
    vec.assign(mlen / pg, 0);
    if (mincore(m, mlen, vec.data()) == 0) {
      for (uint64_t k = 0; k < mlen / pg && (s - a) / pg + k < page.size(); ++k) page[(s - a) / pg + k] = vec[k] & 1;
    } else {
      ok = false;
      break;
    }
  }
  if (!ok) return r;
  for (uint64_t k = 0; k < page.size(); ++k)
    if (page[k]) {
      const uint64_t p0 = std::max(off, a + k * pg), p1 = std::min(b, a + (k + 1) * pg);
      r.cached_bytes += p1 > p0 ? p1 - p0 : 0;
    }
  for (uint64_t g = 0; g < n; ++g) {
    const uint64_t g0 = off + g * r.grain, g1 = std::min(b, g0 + r.grain);
    bool all = true;
    for (uint64_t at = g0 / pg * pg; at < g1 && all; at += pg) all = page[(at - a) / pg] != 0;
    r.cached[static_cast<size_t>(g)] = all ? 1 : 0;
  }
  r.known = true;
#else
  (void)p;
#endif
  return r;
}

BufferedFile::BufferedFile(const std::filesystem::path& p) {
#if defined(__linux__)
  const int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) fail("tier: cannot open {}", platform::path_to_utf8(p));
  fd_ = fd;
#elif defined(_WIN32)
  HANDLE h = CreateFileW(p.wstring().c_str(), GENERIC_READ,
                         FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                         nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (h == INVALID_HANDLE_VALUE) fail("tier: cannot open {}", platform::path_to_utf8(p));
  fd_ = reinterpret_cast<intptr_t>(h);
#else
  std::FILE* f = platform::fopen_utf8(platform::path_to_utf8(p), "rb");
  if (!f) fail("tier: cannot open {}", platform::path_to_utf8(p));
  fd_ = reinterpret_cast<intptr_t>(f);
#endif
}

BufferedFile::~BufferedFile() {
#if defined(__linux__)
  if (fd_ >= 0) ::close(static_cast<int>(fd_));
#elif defined(_WIN32)
  if (fd_ != -1 && reinterpret_cast<HANDLE>(fd_) != INVALID_HANDLE_VALUE) {
    CloseHandle(reinterpret_cast<HANDLE>(fd_));
  }
#else
  if (fd_ != -1) std::fclose(reinterpret_cast<std::FILE*>(fd_));
#endif
}

uint64_t BufferedFile::read(uint64_t off, uint64_t len, void* dst) const {
#if defined(__linux__)
  uint64_t got = 0;
  while (got < len) {
    const ssize_t n = ::pread(static_cast<int>(fd_), static_cast<uint8_t*>(dst) + got, len - got, static_cast<off_t>(off + got));
    if (n < 0) {
      if (errno == EINTR) continue;
      fail("tier: read error at {}", off + got);
    }
    if (n == 0) break;
    got += static_cast<uint64_t>(n);
  }
  return got;
#elif defined(_WIN32)
  HANDLE h = reinterpret_cast<HANDLE>(fd_);
  uint64_t got = 0;
  constexpr DWORD kMaxChunk = 64u << 20;
  while (got < len) {
    const uint64_t pos = off + got;
    const DWORD want = static_cast<DWORD>(std::min<uint64_t>(len - got, kMaxChunk));
    OVERLAPPED ov{};
    ov.Offset = static_cast<DWORD>(pos & 0xffffffffull);
    ov.OffsetHigh = static_cast<DWORD>(pos >> 32);
    DWORD rd = 0;
    if (!ReadFile(h, static_cast<uint8_t*>(dst) + got, want, &rd, &ov)) {
      const DWORD err = GetLastError();
      if (err == ERROR_HANDLE_EOF) break;
      fail("tier: read error at {} (win32 {})", pos, static_cast<unsigned long>(err));
    }
    if (rd == 0) break;
    got += static_cast<uint64_t>(rd);
  }
  return got;
#else
  std::FILE* f = reinterpret_cast<std::FILE*>(fd_);
  if (fseeko(f, static_cast<off_t>(off), SEEK_SET) != 0) fail("tier: seek error at {}", off);
  return std::fread(dst, 1, len, f);
#endif
}

void BufferedFile::drop(uint64_t off, uint64_t len) const {
#if defined(__linux__)
  posix_fadvise(static_cast<int>(fd_), static_cast<off_t>(off), static_cast<off_t>(len), POSIX_FADV_DONTNEED);
#else
  (void)off;
  (void)len;
#endif
}

}  // namespace vx::tier
