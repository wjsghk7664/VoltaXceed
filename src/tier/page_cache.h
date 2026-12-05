#pragma once
// Cold-start OS page-cache inspection and buffered read helpers.
//  - residency(): Linux mmap + mincore over a file range (pages are not touched: nothing is read in, nothing evicted),
//    summarized in runs of `grain` bytes. On Windows, residency is unknown and reported as uncached.
//  - BufferedFile: a range whose pages are resident in the OS page cache is read with an ordinary positional read at
//    RAM bandwidth, while uncached ranges go to the O_DIRECT SSD queue. drop() calls posix_fadvise(DONTNEED) on ranges
//    read through the page cache so bytes are not held twice (pinned pool + OS page cache); because DONTNEED affects
//    all processes sharing the file, dropping is opt-in.
#include <cstdint>
#include <filesystem>
#include <vector>

namespace vx::tier {

struct Residency {
  uint64_t off = 0, len = 0, grain = 0;
  std::vector<uint8_t> cached;   // per grain: 1 = every page of it cached
  uint64_t cached_bytes = 0;     // pages cached (exact, page granularity)
  bool known = false;            // false = the OS cannot say (Windows)
};
Residency residency(const std::filesystem::path& p, uint64_t off, uint64_t len, uint64_t grain = 2ull << 20);

class BufferedFile {
 public:
  explicit BufferedFile(const std::filesystem::path& p);
  ~BufferedFile();
  BufferedFile(const BufferedFile&) = delete;
  BufferedFile& operator=(const BufferedFile&) = delete;
  uint64_t read(uint64_t off, uint64_t len, void* dst) const;   // ordinary (cached) positional read
  void drop(uint64_t off, uint64_t len) const;                   // posix_fadvise(DONTNEED); no-op on Windows

 private:
  intptr_t fd_ = -1;
};

}  // namespace vx::tier
