#pragma once
// CUDAXceed Universal Dense / VLM (`Xceed-Dense`) serving/CLI/benchmark backend.
// Wraps `axd::engine::HybridDenseEngine` (Volta VTQ 1.0 HMMA.884, Ampere FITQ 1.0 / FITQ-128 IMMA,
// Blackwell 5th-gen NVFP4 / W4A4 / MXFP8, 3-Way VRAM + PCIe DMA + Dual-NUMA AVX2 FFN Split, Paged KV)
// under the unified `vx::serve::Backend` interface (`vx serve`, `vx chat`, `vx bench`).
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "serve/backend.h"

namespace vx::serve {

std::unique_ptr<Backend> make_dense_backend(
    const std::string& model_path,
    const std::vector<int32_t>& eos_tokens,
    const std::map<std::string, std::string>& opt,
    std::string& notes);

}  // namespace vx::serve
