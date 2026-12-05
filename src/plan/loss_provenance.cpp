#include "plan/loss_provenance.h"

#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <nlohmann/json.hpp>

namespace vx::plan {
std::vector<VerifiedShardIdentity> load_loss_provenance(
    const std::string& metadata_path, const std::string& metadata_sha256,
    offload::loss::DigestFn hash) {
  if (!hash || !offload::loss::is_sha256(metadata_sha256))
    throw std::invalid_argument("fixed-loss provenance: metadata SHA-256/provider required");
  std::ifstream input(metadata_path, std::ios::binary);
  if (!input) throw std::invalid_argument("fixed-loss provenance: cannot open metadata receipt");
  const std::string bytes{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
  if (input.bad() || hash(bytes.data(), bytes.size()) != metadata_sha256)
    throw std::invalid_argument("fixed-loss provenance: metadata read or SHA-256 mismatch");
  const auto metadata = nlohmann::json::parse(bytes);
  const auto& weights = metadata.at("weights");
  if (!weights.is_array() || weights.empty())
    throw std::invalid_argument("fixed-loss provenance: ordered weights array required");
  std::vector<VerifiedShardIdentity> result;
  result.reserve(weights.size());
  for (const auto& weight : weights) {
    if (!weight.at("bytes").is_number_unsigned())
      throw std::invalid_argument("fixed-loss provenance: unsigned shard byte count required");
    VerifiedShardIdentity shard;
    shard.filename = std::filesystem::path(weight.at("file").get<std::string>()).filename().string();
    shard.sha256 = weight.at("sha256").get<std::string>();
    shard.bytes = weight.at("bytes").get<uint64_t>();
    if (shard.filename.empty() || !shard.bytes || !offload::loss::is_sha256(shard.sha256))
      throw std::invalid_argument("fixed-loss provenance: malformed shard receipt");
    result.push_back(std::move(shard));
  }
  return result;
}
}  // namespace vx::plan
