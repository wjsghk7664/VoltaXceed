#pragma once
// a fixed 64K subset of the existing Q4_K drafter head. IDs stay in the target vocabulary.
#include <charconv>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

#include "core/error.h"
#include "platform/platform.h"
#include "serve/sha256.h"

namespace vx::spec::internal {

constexpr int kDraftVocab64k = 65536;
struct DraftVocab {
  std::vector<int32_t> ids;
  std::string sha256;
};

inline DraftVocab parse_draft_vocab(std::string_view bytes, int vocab) {
  DraftVocab result;
  result.ids.reserve(kDraftVocab64k);
  const char* p = bytes.data();
  const char* end = p + bytes.size();
  const auto space = [](char c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; };
  while (p != end) {
    while (p != end && space(*p)) ++p;
    if (p == end) break;
    int32_t id = -1;
    const auto parsed = std::from_chars(p, end, id);
    if (parsed.ec != std::errc{} || parsed.ptr == p || (parsed.ptr != end && !space(*parsed.ptr)))
      fail("spec: draft-vocab must contain whitespace-separated integer IDs");
    if (id < 0 || id >= vocab) fail("spec: draft-vocab ID {} outside [0, {})", id, vocab);
    if (!result.ids.empty() && id <= result.ids.back())
      fail("spec: draft-vocab IDs must be unique and strictly increasing");
    if (result.ids.size() == kDraftVocab64k) fail("spec: draft-vocab requires exactly 65536 IDs");
    result.ids.push_back(id);
    p = parsed.ptr;
  }
  if (result.ids.size() != kDraftVocab64k) fail("spec: draft-vocab requires exactly 65536 IDs, got {}", result.ids.size());
  result.sha256 = serve::sha256_hex(bytes.data(), bytes.size());
  return result;
}

inline DraftVocab read_draft_vocab(const std::string& path, int vocab) {
  std::ifstream file(platform::utf8_path(path), std::ios::binary);
  if (!file) fail("spec: cannot read draft-vocab {}", path);
  const std::string bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  if (file.bad()) fail("spec: cannot finish reading draft-vocab {}", path);
  return parse_draft_vocab(bytes, vocab);
}

}  // namespace vx::spec::internal
