// Standalone entry point for serving CLI subcommands. CUDA builds link the GPU backend (gpu_backend.cpp);
// host-only builds run against the mock backend.
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#endif

#include "serve/cli.h"

#if defined(VX_SERVE_GPU)
namespace vx::serve {
const GpuHooks* gpu_hooks();  // gpu_backend.cpp
}
#endif

int main(int argc, char** argv) {
#if defined(_WIN32)
  SetConsoleCP(CP_UTF8);
  SetConsoleOutputCP(CP_UTF8);
  std::vector<std::string> u8_args;
  std::vector<char*> u8_argv;
  int wargc = 0;
  if (LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &wargc)) {
    u8_args.reserve(static_cast<size_t>(wargc));
    u8_argv.reserve(static_cast<size_t>(wargc) + 1);
    for (int i = 0; i < wargc; ++i) {
      const int n = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, nullptr, 0, nullptr, nullptr);
      std::string s(n > 0 ? static_cast<size_t>(n - 1) : 0, '\0');
      if (n > 1) WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, s.data(), n, nullptr, nullptr);
      u8_args.push_back(std::move(s));
    }
    LocalFree(wargv);
    for (auto& s : u8_args) u8_argv.push_back(s.data());
    u8_argv.push_back(nullptr);
    argc = static_cast<int>(u8_args.size());
    argv = u8_argv.data();
  }
#endif
  if (argc < 2) {
    vx::serve::usage();
    return 1;
  }
  const std::string_view cmd_sv(argv[1]);
  if (cmd_sv == "-h" || cmd_sv == "--help" || cmd_sv == "help") {
    vx::serve::usage();
    return 0;
  }
#if defined(VX_SERVE_GPU)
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
