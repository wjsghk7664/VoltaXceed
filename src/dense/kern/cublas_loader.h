#pragma once
// Dynamic runtime loader for cuBLAS (`libcublas.so.12/13` on Linux, `cublas64_12/13.dll` on Windows).
// Powers Volta `sm_70` (Tesla V100 16GB/32GB) peak 115+ TFLOPS `HMMA.884` (`cublasGemmEx` `CUDA_R_16F -> CUDA_R_32F`)
// prefill GEMMs with zero build-time shared-library dependency and seamless fallback to built-in WMMA kernels.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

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
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>

namespace axd::kern::gpu {

struct DynamicCublas {
  using Handle = void*;
  using Status = int;

  static constexpr int kOpN = 0;                 // CUBLAS_OP_N
  static constexpr int kOpT = 1;                 // CUBLAS_OP_T
  static constexpr int kR32F = 0;                // CUDA_R_32F
  static constexpr int kR16F = 2;                // CUDA_R_16F
  static constexpr int kCompute32F = 68;         // CUBLAS_COMPUTE_32F
  static constexpr int kGemmDefaultTensorOp = 99;// CUBLAS_GEMM_DEFAULT_TENSOR_OP
  static constexpr int kTensorOpMath = 1;        // CUBLAS_TENSOR_OP_MATH

  std::mutex mu;
  bool init_tried = false;
  bool ok = false;
  void* lib = nullptr;
  Handle handles[16] = {};

  Status (*create_fn)(Handle*) = nullptr;
  Status (*destroy_fn)(Handle) = nullptr;
  Status (*set_stream_fn)(Handle, cudaStream_t) = nullptr;
  Status (*set_math_fn)(Handle, int) = nullptr;
  Status (*gemm_ex_fn)(Handle, int, int, int, int, int, const void*,
                       const void*, int, int, const void*, int, int,
                       const void*, void*, int, int, int, int) = nullptr;

  static void* open_library() {
#if defined(_WIN32)
    auto try_open_w = [](const std::wstring& wp, bool is_full_path) -> void* {
      if (wp.empty()) return nullptr;
      HMODULE h = is_full_path ? LoadLibraryExW(wp.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH)
                               : LoadLibraryW(wp.c_str());
      return reinterpret_cast<void*>(h);
    };
    auto get_env_w = [](const wchar_t* name) -> std::wstring {
      DWORD len = GetEnvironmentVariableW(name, nullptr, 0);
      if (len == 0) return {};
      std::wstring out(len, L'\0');
      DWORD got = GetEnvironmentVariableW(name, out.data(), len);
      if (got == 0 || got >= len) return {};
      out.resize(got);
      return out;
    };
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 13000)
    static constexpr const wchar_t* kDlls[] = {L"cublas64_13.dll", L"cublas64_12.dll"};
#else
    static constexpr const wchar_t* kDlls[] = {L"cublas64_12.dll", L"cublas64_13.dll"};
#endif
    for (const wchar_t* ek : {L"BXD_CUBLAS_LIB", L"ADX_CUBLAS_LIB", L"AXD_CUBLAS_LIB", L"VXD_CUBLAS_LIB", L"VX_CUBLAS_LIB"}) {
      if (auto v = get_env_w(ek); !v.empty()) {
        if (void* h = try_open_w(v, true)) return h;
      }
    }
    // Check executable directory first so portable zip bundles resolve their colocated cuBLAS DLLs immediately.
    {
      wchar_t exe_buf[32768] = {};
      const DWORD n = GetModuleFileNameW(nullptr, exe_buf, static_cast<DWORD>(sizeof(exe_buf) / sizeof(exe_buf[0])));
      if (n > 0 && n < static_cast<DWORD>(sizeof(exe_buf) / sizeof(exe_buf[0]))) {
        std::wstring dir(exe_buf, n);
        const size_t sep = dir.find_last_of(L"\\/");
        if (sep != std::wstring::npos) {
          dir.resize(sep);
          for (const wchar_t* dll : kDlls) {
            if (void* h = try_open_w(dir + L"\\" + dll, true)) return h;
          }
        }
      }
    }
    for (const wchar_t* dll : kDlls) {
      if (void* h = try_open_w(dll, false)) return h;
    }
    for (const wchar_t* ek : {L"CUDA_PATH", L"CUDA_HOME", L"CUDAToolkit_ROOT"}) {
      const std::wstring base = get_env_w(ek);
      if (base.empty()) continue;
      for (const wchar_t* dll : kDlls) {
        if (void* h = try_open_w(base + L"\\bin\\" + dll, true)) return h;
        if (void* h = try_open_w(base + L"\\bin\\x64\\" + dll, true)) return h;
      }
    }
    return nullptr;
#else
    auto try_open = [](const char* p) -> void* {
      return (p && *p) ? dlopen(p, RTLD_LAZY | RTLD_LOCAL) : nullptr;
    };
    for (const char* ek : {"BXD_CUBLAS_LIB", "ADX_CUBLAS_LIB", "AXD_CUBLAS_LIB", "VXD_CUBLAS_LIB", "VX_CUBLAS_LIB"}) {
      if (void* h = try_open(std::getenv(ek))) return h;
    }
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 13000)
    static constexpr const char* kSonames[] = {"libcublas.so.13", "libcublas.so.12", "libcublas.so"};
#else
    static constexpr const char* kSonames[] = {"libcublas.so.12", "libcublas.so.13", "libcublas.so"};
#endif
    for (const char* so : kSonames) {
      if (void* h = try_open(so)) return h;
    }
    auto try_dir = [&](const std::string& dir) -> void* {
      if (dir.empty()) return nullptr;
      for (const char* so : kSonames) {
        if (void* h = try_open((dir + "/" + so).c_str())) return h;
      }
      return nullptr;
    };
#if defined(VXD_CUDATOOLKIT_LIBDIR)
    if (void* h = try_dir(VXD_CUDATOOLKIT_LIBDIR)) return h;
#endif
    for (const char* env_k : {"CUDA_HOME", "CUDA_PATH", "CUDAToolkit_ROOT"}) {
      const char* base = std::getenv(env_k);
      if (!base || !*base) continue;
      for (const char* sub : {"/lib64", "/lib", "/targets/x86_64-linux/lib", "/targets/sbsa-linux/lib"}) {
        if (void* h = try_dir(std::string(base) + sub)) return h;
      }
    }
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
    static constexpr const char* kFallbackDirs[] = {
        "/usr/local/cuda/lib64",
        "/usr/local/cuda/targets/x86_64-linux/lib",
        "/usr/local/cuda/targets/sbsa-linux/lib",
        "/usr/local/cuda-13.3/lib64",
        "/usr/local/cuda-13.2/lib64",
        "/usr/local/cuda-13.1/lib64",
        "/usr/local/cuda-13.0/lib64",
        "/usr/local/cuda-13/lib64",
        "/usr/local/cuda-12.9/lib64",
        "/usr/local/cuda-12.8/lib64",
        "/usr/local/cuda-12.6/lib64",
        "/usr/local/cuda-12/lib64",
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib/aarch64-linux-gnu",
        "/usr/lib64",
    };
    for (const char* dir : kFallbackDirs) {
      if (void* h = try_dir(dir)) return h;
    }
    return nullptr;
#endif
  }

  static void* load_sym(void* h, const char* name) {
    if (!h || !name) return nullptr;
#if defined(_WIN32)
    return reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(h), name));
#else
    return dlsym(h, name);
#endif
  }

  bool ensure_loaded_locked() {
    if (init_tried) return ok;
    init_tried = true;
    for (const char* dk : {"BXD_DISABLE_CUBLAS", "ADX_DISABLE_CUBLAS", "AXD_DISABLE_CUBLAS", "VXD_DISABLE_CUBLAS", "VX_DISABLE_CUBLAS"}) {
      if (const char* dis = std::getenv(dk); dis && dis[0] == '1') {
        return false;
      }
    }
    lib = open_library();
    if (!lib) return false;
    create_fn = reinterpret_cast<decltype(create_fn)>(load_sym(lib, "cublasCreate_v2"));
    destroy_fn = reinterpret_cast<decltype(destroy_fn)>(load_sym(lib, "cublasDestroy_v2"));
    set_stream_fn = reinterpret_cast<decltype(set_stream_fn)>(load_sym(lib, "cublasSetStream_v2"));
    set_math_fn = reinterpret_cast<decltype(set_math_fn)>(load_sym(lib, "cublasSetMathMode"));
    gemm_ex_fn = reinterpret_cast<decltype(gemm_ex_fn)>(load_sym(lib, "cublasGemmEx"));
    ok = (create_fn && destroy_fn && set_stream_fn && gemm_ex_fn);
    return ok;
  }

  Handle handle_for_device_locked(int dev) {
    if (dev < 0 || dev >= 16) return nullptr;
    if (!handles[dev]) {
      Handle h = nullptr;
      if (create_fn(&h) != 0 || !h) return nullptr;
      if (set_math_fn) (void)set_math_fn(h, kTensorOpMath);
      handles[dev] = h;
    }
    return handles[dev];
  }

  bool available() {
    std::lock_guard<std::mutex> lk(mu);
    return ensure_loaded_locked();
  }

  bool warmup(int dev = -1) {
    std::lock_guard<std::mutex> lk(mu);
    if (!ensure_loaded_locked()) return false;
    if (dev < 0) (void)cudaGetDevice(&dev);
    return handle_for_device_locked(dev) != nullptr;
  }

  // Row-major: Y[M, N] (ldy) = alpha * X[M, K] (ldx) * W[N, K]^T (ldw) + beta * Y[M, N]
  bool gemm_f16_tn_f32(cudaStream_t stream,
                       int N, int M, int K,
                       float alpha,
                       const __half* d_w_f16, int ldw,
                       const __half* d_x_f16, int ldx,
                       float beta,
                       float* d_y, int ldy) {
    if (N <= 0 || M <= 0 || K <= 0 || (N & 7) != 0 || (K & 7) != 0 || (ldw & 7) != 0 || (ldx & 7) != 0) return false;
    std::lock_guard<std::mutex> lk(mu);
    if (!ensure_loaded_locked()) return false;
    int dev = 0;
    (void)cudaGetDevice(&dev);
    Handle h = handle_for_device_locked(dev);
    if (!h) return false;
    if (set_stream_fn(h, stream) != 0) return false;
    const Status st = gemm_ex_fn(h,
                                 kOpT, kOpN,
                                 N, M, K,
                                 &alpha,
                                 d_w_f16, kR16F, ldw,
                                 d_x_f16, kR16F, ldx,
                                 &beta,
                                 d_y, kR32F, ldy,
                                 kCompute32F,
                                 kGemmDefaultTensorOp);
    return st == 0;
  }
};

inline DynamicCublas& dynamic_cublas() {
  static DynamicCublas inst;
  return inst;
}

}  // namespace axd::kern::gpu
