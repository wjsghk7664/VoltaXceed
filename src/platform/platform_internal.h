#pragma once
// Shared between the OS back ends; not part of the platform API.
#include <string>

#include "platform/platform.h"

namespace vx::platform {

void cpu_vendor_model(std::string& vendor, std::string& model);
CoreKind intel_core_kind_here();  // Intel hybrid core type of the calling thread's CPU

}  // namespace vx::platform
