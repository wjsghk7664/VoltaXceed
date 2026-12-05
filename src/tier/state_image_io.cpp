// Existing StateImage raw SSD IO shared by base-state movement and S2 opaque snapshot storage.
#include "tier/state_api.h"
#include "tier/ssd_io.h"
#include "core/error.h"
#include "platform/platform.h"
#include <algorithm>
#include <cerrno>
#include <fstream>
#include <limits>

#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace vx::tier {

uint64_t state_image_storage_bytes(uint64_t bytes) {
  if (!bytes || bytes > std::numeric_limits<uint64_t>::max() - (kAlign - 1) ||
      bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
    fail("tier: invalid state image byte count {}", bytes);
  return align_up(bytes);
}

void state_image_spill(StateImage& img, const std::filesystem::path& file) {
  const uint64_t padded = state_image_storage_bytes(img.bytes);
  if (!img.ram || file.empty() || reinterpret_cast<uintptr_t>(img.ram.get()) % kAlign)
    fail("tier: state image spill needs aligned RAM and a file path");
  const double t0 = static_cast<double>(platform::now_ns()) * 1e-9;
  // Prepare the host path before the file operation: publication below then has no allocating assignment.
  std::filesystem::path saved_file = file;
  std::filesystem::path tmp_file = file;
  tmp_file += ".tmp." + std::to_string(platform::now_ns());
  struct TmpGuard {
    const std::filesystem::path& p;
    bool keep = false;
    ~TmpGuard() {
      if (!keep) {
        std::error_code ec;
        std::filesystem::remove(p, ec);
      }
    }
  } tmp_guard{tmp_file};
#if defined(__linux__)
  bool direct = true;
  int fd = ::open(tmp_file.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_DIRECT | O_CLOEXEC, 0644);
  if (fd < 0 && (errno == EINVAL || errno == EOPNOTSUPP || errno == EPERM)) {
    direct = false;
    fd = ::open(tmp_file.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
  }
  if (fd < 0) fail("tier: cannot write the state image {} (errno {})", file.string(), errno);
  try {
    for (uint64_t offset = 0; offset < padded;) {
      const size_t want = static_cast<size_t>(std::min<uint64_t>(4u << 20, padded - offset));
      const ssize_t n = ::pwrite(fd, img.ram.get() + offset, want, static_cast<off_t>(offset));
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0 || (direct && static_cast<uint64_t>(n) % kAlign))
        fail("tier: write error in state image {}", file.string());
      offset += static_cast<uint64_t>(n);
    }
    if (::fdatasync(fd) != 0) fail("tier: sync error in state image {}", file.string());
  } catch (...) {
    ::close(fd);
    throw;
  }
  if (::close(fd) != 0) fail("tier: close error in state image {}", file.string());
  if (::rename(tmp_file.c_str(), file.c_str()) != 0)
    fail("tier: atomic rename failed for state image {} (errno {})", file.string(), errno);
  tmp_guard.keep = true;
#elif defined(_WIN32)
  HANDLE h = CreateFileW(tmp_file.wstring().c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (h == INVALID_HANDLE_VALUE)
    fail("tier: cannot write the state image {} (win32 {})", file.string(), static_cast<unsigned long>(GetLastError()));
  try {
    for (uint64_t offset = 0; offset < padded;) {
      const DWORD want = static_cast<DWORD>(std::min<uint64_t>(4u << 20, padded - offset));
      DWORD wrote = 0;
      if (!WriteFile(h, img.ram.get() + offset, want, &wrote, nullptr) || wrote == 0)
        fail("tier: write error in state image {} (win32 {})", file.string(), static_cast<unsigned long>(GetLastError()));
      offset += wrote;
    }
    if (!FlushFileBuffers(h))
      fail("tier: flush error in state image {} (win32 {})", file.string(), static_cast<unsigned long>(GetLastError()));
  } catch (...) {
    CloseHandle(h);
    throw;
  }
  if (!CloseHandle(h))
    fail("tier: close error in state image {} (win32 {})", file.string(), static_cast<unsigned long>(GetLastError()));
  if (!MoveFileExW(tmp_file.wstring().c_str(), file.wstring().c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
    fail("tier: atomic rename failed for state image {} (win32 {})", file.string(), static_cast<unsigned long>(GetLastError()));
  tmp_guard.keep = true;
#else
  std::ofstream stream(tmp_file, std::ios::binary | std::ios::trunc);
  if (!stream) fail("tier: cannot write the state image {}", file.string());
  for (uint64_t offset = 0; offset < padded;) {
    const uint64_t count = std::min<uint64_t>(4u << 20, padded - offset);
    stream.write(reinterpret_cast<const char*>(img.ram.get() + offset), static_cast<std::streamsize>(count));
    if (!stream) fail("tier: write error in state image {}", file.string());
    offset += count;
  }
  stream.flush();
  if (!stream) fail("tier: flush error in state image {}", file.string());
  stream.close();
  if (!stream) fail("tier: close error in state image {}", file.string());
  std::error_code ec;
  std::filesystem::rename(tmp_file, file, ec);
  if (ec) fail("tier: atomic rename failed for state image {}: {}", file.string(), ec.message());
  tmp_guard.keep = true;
#endif
  img.file.swap(saved_file);
  img.file_bytes = padded;
  img.write_s = static_cast<double>(platform::now_ns()) * 1e-9 - t0;
  img.ram.reset();
}

void state_image_read(const StateImage& img, uint8_t* dst, uint64_t capacity) {
  const uint64_t padded = state_image_storage_bytes(img.bytes);
  if (img.file.empty() || img.file_bytes != padded || !dst || capacity < padded ||
      reinterpret_cast<uintptr_t>(dst) % kAlign)
    fail("tier: invalid state image SSD read destination or size");
  SsdQueue queue(16);
  const int file = queue.open(img.file);
  if (queue.file_size(file) < padded) fail("tier: truncated state image {}", img.file.string());
  for (uint64_t offset = 0; offset < padded; offset += 4u << 20) {
    SsdRead read;
    read.file = file;
    read.off = offset;
    read.len = static_cast<uint32_t>(std::min<uint64_t>(4u << 20, padded - offset));
    read.dst = dst + offset;
    read.tag = offset;
    queue.submit(read);
  }
  bool failed = false;
  uint64_t completed = 0;
  std::vector<SsdDone> done;
  while (queue.in_flight() > 0 || queue.queued() > 0) {
    queue.poll(done, true);
    for (const auto& item : done) {
      const uint64_t expected = std::min<uint64_t>(4u << 20, padded - item.tag);
      failed |= item.res < 0 || static_cast<uint64_t>(item.res) != expected;
      ++completed;
    }
    done.clear();
  }
  if (failed || completed != (padded + (4u << 20) - 1) / (4u << 20))
    fail("tier: short or failed read in state image {}", img.file.string());
}

}  // namespace vx::tier
