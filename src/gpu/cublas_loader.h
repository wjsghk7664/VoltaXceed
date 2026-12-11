#pragma once
// Shared runtime dynamic loader for cuBLAS (libcublas.so.12/13 on Linux, cublas64_12/13.dll on Windows).
// Used by both TP+EP dense prefill (tpep_cublas.cuh) and DFlash2 speculative drafting (dflash2_engine.cuh)
// so both paths discover standard CUDA toolkits, distro packages, FHS ../lib tarballs, and VX_CUBLAS_LIB consistently.

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif

#include <climits>
#include <cstdlib>
#include <string>

namespace vx::gpu {

inline void* dlopen_cublas(const void* anchor_sym = nullptr) {
#if defined(_WIN32)
  auto try_open = [](const char* path) -> void* {
    if (!path || !*path) return nullptr;
    return reinterpret_cast<void*>(LoadLibraryA(path));
  };
  if (void* h = try_open(std::getenv("VX_CUBLAS_LIB"))) return h;
  static constexpr const char* kDllNames[] = {
      "cublas64_13.dll",
      "cublas64_12.dll",
  };
  for (const char* name : kDllNames) {
    if (void* h = try_open(name)) return h;
  }
#ifdef VX_CUDA_BIN_DIR
  {
    const std::string cdir(VX_CUDA_BIN_DIR);
    for (const char* sub : {"\\x64\\cublas64_13.dll", "\\cublas64_13.dll",
                            "\\x64\\cublas64_12.dll", "\\cublas64_12.dll"}) {
      if (void* h = try_open((cdir + sub).c_str())) return h;
    }
  }
#endif
  for (const char* env_k : {"CUDA_PATH", "CUDA_HOME", "CUDAToolkit_ROOT"}) {
    const char* base = std::getenv(env_k);
    if (!base || !*base) continue;
    for (const char* sub : {"\\bin\\x64\\cublas64_13.dll", "\\bin\\cublas64_13.dll",
                            "\\bin\\x64\\cublas64_12.dll", "\\bin\\cublas64_12.dll"}) {
      if (void* h = try_open((std::string(base) + sub).c_str())) return h;
    }
  }
  {
    char mod_path[MAX_PATH] = {};
    if (GetModuleFileNameA(nullptr, mod_path, MAX_PATH) > 0) {
      std::string dir(mod_path);
      const auto slash = dir.find_last_of("\\/");
      if (slash != std::string::npos) {
        dir.resize(slash);
        for (const char* suf : {"\\cublas64_13.dll", "\\cublas64_12.dll",
                                "\\..\\lib\\cublas64_13.dll", "\\..\\lib\\cublas64_12.dll"}) {
          if (void* h = try_open((dir + suf).c_str())) return h;
        }
      }
    }
  }
  (void)anchor_sym;
  return nullptr;
#else
  auto try_open = [](const char* path) -> void* {
    if (!path || !*path) return nullptr;
    return dlopen(path, RTLD_LAZY | RTLD_LOCAL);
  };
  static constexpr const char* kSonames[] = {
      "libcublas.so.12",
      "libcublas.so.13",
      "libcublas.so",
  };
  auto try_dir = [&](const std::string& dir) -> void* {
    if (dir.empty()) return nullptr;
    for (const char* so : kSonames) {
      if (void* h = try_open((dir + "/" + so).c_str())) return h;
    }
    return nullptr;
  };
  if (void* h = try_open(std::getenv("VX_CUBLAS_LIB"))) return h;
  for (const char* so : kSonames) {
    if (void* h = try_open(so)) return h;
  }
  for (const char* env_k : {"CUDA_HOME", "CUDA_PATH", "CUDAToolkit_ROOT"}) {
    const char* base = std::getenv(env_k);
    if (!base || !*base) continue;
    for (const char* sub : {"/lib64", "/lib", "/targets/x86_64-linux/lib"}) {
      if (void* h = try_dir(std::string(base) + sub)) return h;
    }
  }
  // Check adjacent to executable (bin/ and FHS ../lib/) before system fallback paths.
  {
    char exe_buf[PATH_MAX] = {};
    const ssize_t n = readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
    if (n > 0) {
      exe_buf[n] = '\0';
      std::string dir(exe_buf);
      const auto slash = dir.rfind('/');
      if (slash != std::string::npos) {
        dir.resize(slash);
        if (void* h = try_dir(dir)) return h;
        if (void* h = try_dir(dir + "/../lib")) return h;
      }
    }
  }
  if (anchor_sym) {
    Dl_info dli{};
    if (dladdr(anchor_sym, &dli) && dli.dli_fname) {
      std::string dir(dli.dli_fname);
      const auto slash = dir.rfind('/');
      if (slash != std::string::npos) {
        dir.resize(slash);
        if (void* h = try_dir(dir)) return h;
        if (void* h = try_dir(dir + "/../lib")) return h;
      }
    }
  }
  static constexpr const char* kFallbackDirs[] = {
      "/usr/local/cuda/lib64",
      "/usr/local/cuda/targets/x86_64-linux/lib",
      "/usr/local/cuda-12.9/lib64",
      "/usr/local/cuda-12.8/lib64",
      "/usr/local/cuda-12.6/lib64",
      "/usr/local/cuda-12/lib64",
      "/usr/lib/x86_64-linux-gnu",
      "/usr/lib64",
  };
  for (const char* dir : kFallbackDirs) {
    if (void* h = try_dir(dir)) return h;
  }
  return nullptr;
#endif
}

inline void* dlsym_cublas(void* lib, const char* name) {
  if (!lib || !name) return nullptr;
#if defined(_WIN32)
  return reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(lib), name));
#else
  return dlsym(lib, name);
#endif
}

inline void dlclose_cublas(void* lib) noexcept {
  if (!lib) return;
#if defined(_WIN32)
  FreeLibrary(reinterpret_cast<HMODULE>(lib));
#else
  dlclose(lib);
#endif
}

}  // namespace vx::gpu
