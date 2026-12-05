#pragma once
#include "plan/loss_identity.h"

namespace vx::plan {
// Read an existing, hash-pinned metadata receipt. This verifies the small receipt,
// not the large model payloads; loss_model_identity binds its ordered shard list
// to the actual mapped files and tensor table before placement.
std::vector<VerifiedShardIdentity> load_loss_provenance(
    const std::string& metadata_path, const std::string& metadata_sha256,
    offload::loss::DigestFn);
}  // namespace vx::plan
