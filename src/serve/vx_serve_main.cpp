// Standalone entry point for serving CLI subcommands. CUDA builds link the GPU backend (gpu_backend.cpp);
// host-only builds run against the mock backend.
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

#include "cli/multicall.h"
#include "platform/platform.h"
#include "serve/cli.h"

#if defined(VX_SERVE_GPU) || defined(VX_HAVE_CUDA)
namespace vx::serve {
const GpuHooks* gpu_hooks();  // gpu_backend.cpp
}
#endif

namespace vx::cli {
int vx_serve_main(int argc, char** argv) {
  const auto utf8_cli = vx::platform::init_cli_utf8(argc, argv);
  if (argc < 2) {
    vx::serve::usage();
    return 1;
  }
  const std::string_view cmd_sv(argv[1]);
  if (cmd_sv == "-h" || cmd_sv == "--help" || cmd_sv == "help") {
    vx::serve::usage();
    return 0;
  }
#if defined(VX_SERVE_GPU) || defined(VX_HAVE_CUDA)
  const vx::serve::GpuHooks* gpu = vx::serve::gpu_hooks();
#else
  const vx::serve::GpuHooks* gpu = nullptr;
#endif
  const int rc = vx::serve::command(argv[1], argc, argv, gpu);
  if (rc == -1) {
    vx::serve::usage();
    return 1;
  }
  return rc;
}
}  // namespace vx::cli

#if !defined(VX_MULTICALL_EMBED)
int main(int argc, char** argv) {
  return vx::cli::vx_serve_main(argc, argv);
}
#endif
