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
#include <vector>

#if (defined(VX_CUDA_VERSION_MAJOR) && VX_CUDA_VERSION_MAJOR >= 13) || \
    (defined(CUDART_VERSION) && CUDART_VERSION >= 13000)
#define VX_CUBLAS_PREFER_13 1
#else
#define VX_CUBLAS_PREFER_13 0
#endif

namespace vx::gpu {

inline void* dlopen_cublas(const void* anchor_sym = nullptr) {
#if defined(_WIN32)
  auto utf8_to_wide = [](const std::string& s) -> std::wstring {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) return {};
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
  };
  auto env_wide = [](const wchar_t* name) -> std::wstring {
    DWORD need = GetEnvironmentVariableW(name, nullptr, 0);
    if (need == 0) return {};
    std::wstring w(static_cast<size_t>(need), L'\0');
    const DWORD got = GetEnvironmentVariableW(name, w.data(), need);
    if (got == 0 || got >= need) return {};
    w.resize(static_cast<size_t>(got));
    return w;
  };
  auto try_open_w = [](const std::wstring& path) -> void* {
    if (path.empty()) return nullptr;
    std::wstring norm = path;
    for (wchar_t& ch : norm) if (ch == L'/') ch = L'\\';
    if (norm.find(L'\\') != std::wstring::npos) {
      if (HMODULE h = LoadLibraryExW(norm.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH)) {
        return reinterpret_cast<void*>(h);
      }
    }
    return reinterpret_cast<void*>(LoadLibraryW(norm.c_str()));
  };
  if (void* h = try_open_w(env_wide(L"VX_CUBLAS_LIB"))) return h;
#if VX_CUBLAS_PREFER_13
  static constexpr const wchar_t* kDllNames[] = {L"cublas64_13.dll", L"cublas64_12.dll"};
#else
  static constexpr const wchar_t* kDllNames[] = {L"cublas64_12.dll", L"cublas64_13.dll"};
#endif
  for (const wchar_t* name : kDllNames) {
    if (void* h = try_open_w(name)) return h;
  }
#ifdef VX_CUDA_BIN_DIR
  {
    const std::wstring cdir = utf8_to_wide(std::string(VX_CUDA_BIN_DIR));
    for (const wchar_t* dll : kDllNames) {
      if (void* h = try_open_w(cdir + L"\\x64\\" + dll)) return h;
      if (void* h = try_open_w(cdir + L"\\" + dll)) return h;
    }
  }
#endif
  for (const wchar_t* env_k : {L"CUDA_PATH", L"CUDA_HOME", L"CUDAToolkit_ROOT"}) {
    const std::wstring base = env_wide(env_k);
    if (base.empty()) continue;
    for (const wchar_t* dll : kDllNames) {
      if (void* h = try_open_w(base + L"\\bin\\x64\\" + dll)) return h;
      if (void* h = try_open_w(base + L"\\bin\\" + dll)) return h;
    }
  }
  {
    std::wstring mod_path(MAX_PATH, L'\0');
    for (;;) {
      const DWORD n = GetModuleFileNameW(nullptr, mod_path.data(), static_cast<DWORD>(mod_path.size()));
      if (n == 0) { mod_path.clear(); break; }
      if (n < mod_path.size() - 1) { mod_path.resize(n); break; }
      if (mod_path.size() >= 32768) { mod_path.clear(); break; }
      mod_path.resize(mod_path.size() * 2);
    }
    const auto slash = mod_path.find_last_of(L"\\/");
    if (slash != std::wstring::npos) {
      const std::wstring dir = mod_path.substr(0, slash);
      for (const wchar_t* dll : kDllNames) {
        if (void* h = try_open_w(dir + L"\\" + dll)) return h;
        if (void* h = try_open_w(dir + L"\\..\\lib\\" + dll)) return h;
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
#if VX_CUBLAS_PREFER_13
  static constexpr const char* kSonames[] = {
      "libcublas.so.13",
      "libcublas.so.12",
      "libcublas.so",
  };
#else
  static constexpr const char* kSonames[] = {
      "libcublas.so.12",
      "libcublas.so.13",
      "libcublas.so",
  };
#endif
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
#if VX_CUBLAS_PREFER_13
      "/usr/local/cuda-13.2/lib64",
      "/usr/local/cuda-13.1/lib64",
      "/usr/local/cuda-13.0/lib64",
      "/usr/local/cuda-13/lib64",
      "/usr/local/cuda-12.9/lib64",
      "/usr/local/cuda-12.8/lib64",
      "/usr/local/cuda-12.6/lib64",
      "/usr/local/cuda-12/lib64",
#else
      "/usr/local/cuda-12.9/lib64",
      "/usr/local/cuda-12.8/lib64",
      "/usr/local/cuda-12.6/lib64",
      "/usr/local/cuda-12/lib64",
      "/usr/local/cuda-13.2/lib64",
      "/usr/local/cuda-13.1/lib64",
      "/usr/local/cuda-13.0/lib64",
      "/usr/local/cuda-13/lib64",
#endif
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
