#pragma once
// SHA-256 (FIPS 180-4) for file checks (vx fetch-mtp --check against the manifest's sha256).
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

namespace vx::serve {
std::string sha256_hex(const void* data, size_t n);
std::string sha256_file(const std::filesystem::path& f);  // "" if the file cannot be read
std::string sha256_file_range(const std::filesystem::path& f, uint64_t offset, uint64_t nbytes);  // "" on read/bounds error
}  // namespace vx::serve
