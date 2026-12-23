#pragma once
// VoltaXceed DeepSeek-V4.1 (`sm_70`) serving/CLI/benchmark backend.
// Supports VTQ GGUF v3 (`VTQ_T2..T5`), 0-Conversion Raw HuggingFace Safetensors (`FP4_E2M1_X2` + `FP8_E4M3` + `BF16`),
// and `.vxds` shards under the unified `vx::serve::Backend` interface (`vx serve`, `vx chat`, `vx bench`).
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "serve/backend.h"

namespace vx::serve {

struct VocabData;

std::unique_ptr<Backend> make_ds41_backend(
    const std::string& model_path,
    const std::vector<int32_t>& eos_tokens,
    const std::map<std::string, std::string>& opt,
    std::string& notes,
    const VocabData* preloaded_vocab = nullptr);

}  // namespace vx::serve
