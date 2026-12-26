// SPDX-License-Identifier: MIT
#pragma once
// Hy4.1-flash (`hy_v4_flash`) Serving Backend (`vx::serve::Backend`) & CLI Entry Points.
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "gguf/gguf.h"
#include "model/qwen4exp.h"
#include "serve/backend.h"

namespace vx::hy4 {

std::unique_ptr<serve::Backend> make_gpu_backend(
    const gguf::ModelFiles& mf,
    const model::ModelBinding& mb,
    const std::vector<int32_t>& eos_tokens,
    const std::map<std::string, std::string>& opt,
    std::string& notes);

int run_cli_run(const gguf::ModelFiles& mf,
                const model::ModelBinding& mb,
                const std::map<std::string, std::string>& opt);

int run_cli_prefill(const gguf::ModelFiles& mf,
                    const model::ModelBinding& mb,
                    const std::map<std::string, std::string>& opt);

int run_cli_kcheck(int device);

}  // namespace vx::hy4
