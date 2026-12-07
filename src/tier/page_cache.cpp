// S5 page-cache reuse, see page_cache.h.
#include "tier/page_cache.h"

#include <algorithm>
#include <cstddef>
#include <limits>

#include "core/error.h"

#if defined(__linux__)
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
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
  if constexpr (sizeof(size_t) < sizeof(uint64_t)) {
    if (n > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) return r;
  }
  if (n > static_cast<uint64_t>(r.cached.max_size())) return r;
  r.cached.assign(static_cast<size_t>(n), 0);
#if defined(__linux__)
  const int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return r;
  struct FdGuard {
    int fd;
    ~FdGuard() { if (fd >= 0) ::close(fd); }
  } fd_guard{fd};
  struct stat st{};
  if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) return r;
  const uint64_t file_size = static_cast<uint64_t>(st.st_size);
  if (off >= file_size || len > file_size - off) return r;
  const long pg_s = ::sysconf(_SC_PAGESIZE);
  if (pg_s <= 0) return r;
  const uint64_t pg = static_cast<uint64_t>(pg_s);
  const uint64_t a = (off / pg) * pg;
  const uint64_t b = off + len;
  if (b - a > std::numeric_limits<uint64_t>::max() - (pg - 1)) return r;
  // Stream mincore() pieces (up to 1 GiB each) directly into r.cached and r.cached_bytes
  // so temporary scratch memory stays O(kPiece / pg) (<= 256 KiB on 4 KiB pages).
  constexpr uint64_t kPiece = 1ull << 30;
  const uint64_t piece = (kPiece >= pg) ? (kPiece / pg) * pg : pg;
  std::fill(r.cached.begin(), r.cached.end(), uint8_t{1});
  std::vector<unsigned char> vec;
  bool ok = true;
  uint64_t s = a;
  while (s < b) {
    const uint64_t span = std::min<uint64_t>(b - s, piece);
    if (span > std::numeric_limits<uint64_t>::max() - (pg - 1)) {
      ok = false;
      break;
    }
    const uint64_t mlen = ((span + pg - 1) / pg) * pg;
    if constexpr (sizeof(size_t) < sizeof(uint64_t)) {
      if (mlen > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        ok = false;
        break;
      }
    }
    if (mlen > static_cast<uint64_t>(vec.max_size()) ||
        s > static_cast<uint64_t>(std::numeric_limits<off_t>::max())) {
      ok = false;
      break;
    }
    void* m = ::mmap(nullptr, static_cast<size_t>(mlen), PROT_READ, MAP_SHARED, fd, static_cast<off_t>(s));
    if (m == MAP_FAILED) {
      ok = false;
      break;
    }
    struct MapGuard {
      void* p;
      size_t n;
      ~MapGuard() { if (p && p != MAP_FAILED) ::munmap(p, n); }
    } map_guard{m, static_cast<size_t>(mlen)};
    const size_t n_pages = static_cast<size_t>(mlen / pg);
    vec.assign(n_pages, 0);
    if (::mincore(m, static_cast<size_t>(mlen), vec.data()) != 0) {
      ok = false;
      break;
    }
    for (size_t k = 0; k < n_pages; ++k) {
      const uint64_t pg0 = s + static_cast<uint64_t>(k) * pg;
      if (pg0 >= b) break;
      const uint64_t ov0 = std::max(off, pg0);
      const uint64_t ov1 = pg0 + std::min<uint64_t>(b - pg0, pg);
      if (ov1 <= ov0) continue;
      if ((vec[k] & 1u) != 0u) {
        r.cached_bytes += ov1 - ov0;
      } else {
        const uint64_t g0 = (ov0 - off) / r.grain;
        const uint64_t g1 = (ov1 - 1 - off) / r.grain;
        const uint64_t g_end = std::min<uint64_t>(g1, n - 1);
        for (uint64_t g = g0; g <= g_end; ++g) {
          r.cached[static_cast<size_t>(g)] = 0;
        }
      }
    }
    s += span;
  }
  if (!ok) {
    std::fill(r.cached.begin(), r.cached.end(), uint8_t{0});
    r.cached_bytes = 0;
    return r;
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
  if (fd < 0) fail("tier: cannot open {}", p.string());
  fd_ = fd;
#elif defined(_WIN32)
  HANDLE h = CreateFileW(p.wstring().c_str(), GENERIC_READ,
                         FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                         nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (h == INVALID_HANDLE_VALUE) fail("tier: cannot open {}", p.string());
  fd_ = reinterpret_cast<intptr_t>(h);
#else
  std::FILE* f = std::fopen(p.string().c_str(), "rb");
  if (!f) fail("tier: cannot open {}", p.string());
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
  if (len == 0) return 0;
  if (off > std::numeric_limits<uint64_t>::max() - len) fail("tier: read range overflow at {}", off);
#if defined(__linux__)
  uint64_t got = 0;
  constexpr uint64_t kMaxChunk = 1ull << 30;
  while (got < len) {
    const uint64_t pos = off + got;
    if (pos > static_cast<uint64_t>(std::numeric_limits<off_t>::max())) {
      fail("tier: read offset out of range at {}", pos);
    }
    const size_t want = static_cast<size_t>(std::min<uint64_t>(len - got, kMaxChunk));
    const ssize_t n = ::pread(static_cast<int>(fd_), static_cast<uint8_t*>(dst) + got, want, static_cast<off_t>(pos));
    if (n < 0) {
      if (errno == EINTR) continue;
      fail("tier: read error at {}", pos);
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
  uint64_t got = 0;
  constexpr uint64_t kMaxChunk = 1ull << 30;
  while (got < len) {
    const uint64_t pos = off + got;
    if (pos > static_cast<uint64_t>(std::numeric_limits<off_t>::max())) {
      fail("tier: read offset out of range at {}", pos);
    }
    if (fseeko(f, static_cast<off_t>(pos), SEEK_SET) != 0) fail("tier: seek error at {}", pos);
    const size_t want = static_cast<size_t>(std::min<uint64_t>(len - got, kMaxChunk));
    const size_t rd = std::fread(static_cast<uint8_t*>(dst) + got, 1, want, f);
    if (rd == 0) {
      if (std::ferror(f)) fail("tier: read error at {}", pos);
      break;
    }
    got += static_cast<uint64_t>(rd);
  }
  return got;
#endif
}

void BufferedFile::drop(uint64_t off, uint64_t len) const {
#if defined(__linux__)
  if (len == 0 || off > static_cast<uint64_t>(std::numeric_limits<off_t>::max())) return;
  const uint64_t max_len = static_cast<uint64_t>(std::numeric_limits<off_t>::max()) - off;
  const uint64_t safe_len = std::min<uint64_t>(len, max_len);
  if (safe_len == 0) return;
  (void)::posix_fadvise(static_cast<int>(fd_), static_cast<off_t>(off), static_cast<off_t>(safe_len), POSIX_FADV_DONTNEED);
#else
  (void)off;
  (void)len;
#endif
}

}  // namespace vx::tier
