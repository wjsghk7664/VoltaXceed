// Parts of the platform layer that are the same on every OS: cpuid and the clock.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "platform/platform_internal.h"

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define VX_PLAT_X86 1
#if defined(_MSC_VER)
#include <intrin.h>
#include <immintrin.h>
#else
#include <cpuid.h>
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
#define VX_PLAT_ARM64 1
#if defined(__linux__)
#include <fstream>
#include <sys/auxv.h>
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1UL << 20)
#endif
#elif defined(_WIN32)
#include <windows.h>
#ifndef PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE
#define PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE 43
#endif
#endif
#endif

namespace vx::platform {
#if defined(VX_PLAT_X86)
namespace {

struct Regs { uint32_t a = 0, b = 0, c = 0, d = 0; };

Regs cpuid(uint32_t leaf, uint32_t sub = 0) {
  Regs r;
#if defined(_MSC_VER)
  int v[4];
  __cpuidex(v, static_cast<int>(leaf), static_cast<int>(sub));
  r = {static_cast<uint32_t>(v[0]), static_cast<uint32_t>(v[1]), static_cast<uint32_t>(v[2]), static_cast<uint32_t>(v[3])};
#else
  __cpuid_count(leaf, sub, r.a, r.b, r.c, r.d);
#endif
  return r;
}

uint64_t xgetbv0() {
#if defined(_MSC_VER)
  return _xgetbv(0);
#else
  uint32_t lo, hi;
  __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
  return (static_cast<uint64_t>(hi) << 32) | lo;
#endif
}

}  // namespace
#endif

IsaFlags isa_flags() {
  IsaFlags f;
#if defined(VX_PLAT_X86)
  const uint32_t max_leaf = cpuid(0).a;
  if (max_leaf < 1) return f;
  const Regs l1 = cpuid(1);
  f.sse42 = l1.c & (1u << 20);
  const bool osxsave = l1.c & (1u << 27);
  const uint64_t xcr0 = osxsave ? xgetbv0() : 0;
  const bool ymm_os = (xcr0 & 0x6) == 0x6;           // XMM + YMM state saved by the OS
  const bool zmm_os = (xcr0 & 0xe6) == 0xe6;         // + opmask, ZMM_Hi256, Hi16_ZMM
  f.avx = ymm_os && (l1.c & (1u << 28));
  f.fma = f.avx && (l1.c & (1u << 12));
  f.f16c = f.avx && (l1.c & (1u << 29));
  if (max_leaf >= 7) {
    const Regs l7 = cpuid(7, 0);
    f.avx2 = f.avx && (l7.b & (1u << 5));
    f.avx512f = zmm_os && (l7.b & (1u << 16));
    f.avx512dq = f.avx512f && (l7.b & (1u << 17));
    f.avx512bw = f.avx512f && (l7.b & (1u << 30));
    f.avx512vl = f.avx512f && (l7.b & (1u << 31));
    f.avx512vnni = f.avx512f && (l7.c & (1u << 11));
    if (l7.a >= 1) {
      const Regs l71 = cpuid(7, 1);
      f.avxvnni = f.avx2 && (l71.a & (1u << 4));
      f.avx512bf16 = f.avx512f && (l71.a & (1u << 5));
    }
  }
#elif defined(VX_PLAT_ARM64)
  f.neon = true;  // Mandatory in ARMv8-A AArch64
#if defined(__ARM_FEATURE_DOTPROD)
  f.arm_dotprod = true;
#endif
#if defined(__linux__)
  if (::getauxval(AT_HWCAP) & HWCAP_ASIMDDP) f.arm_dotprod = true;
#elif defined(_WIN32)
  if (::IsProcessorFeaturePresent(PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE)) f.arm_dotprod = true;
#endif
#endif
  return f;
}

// Vendor and brand string, shared by both OS back ends.
void cpu_vendor_model(std::string& vendor, std::string& model) {
#if defined(VX_PLAT_X86)
  const Regs v = cpuid(0);
  char ven[13] = {};
  std::memcpy(ven, &v.b, 4);
  std::memcpy(ven + 4, &v.d, 4);
  std::memcpy(ven + 8, &v.c, 4);
  vendor = ven;
  char brand[49] = {};
  if (cpuid(0x80000000).a >= 0x80000004) {
    for (uint32_t i = 0; i < 3; ++i) {
      const Regs r = cpuid(0x80000002 + i);
      std::memcpy(brand + 16 * i, &r, 16);
    }
  }
  model = brand;
  while (!model.empty() && model.back() == ' ') model.pop_back();
  while (!model.empty() && model.front() == ' ') model.erase(model.begin());
#elif defined(VX_PLAT_ARM64)
  vendor = "ARM64";
  model = "AArch64";
#if defined(__linux__)
  std::ifstream ci("/proc/cpuinfo");
  std::string line;
  while (std::getline(ci, line)) {
    const auto trim_val = [&](const std::string& s) {
      const auto pos = s.find(':');
      if (pos == std::string::npos) return std::string{};
      std::string v = s.substr(pos + 1);
      while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
      while (!v.empty() && (v.back() == ' ' || v.back() == '\t' || v.back() == '\r')) v.pop_back();
      return v;
    };
    if (line.rfind("CPU implementer", 0) == 0) {
      const std::string imp = trim_val(line);
      if (!imp.empty()) vendor = "ARM64 (" + imp + ")";
    } else if (line.rfind("model name", 0) == 0 || line.rfind("Model", 0) == 0) {
      const std::string md = trim_val(line);
      if (!md.empty()) model = md;
    }
  }
#endif
#else
  vendor = "unknown";
  model = "unknown";
#endif
}

// Intel hybrid core type of the calling thread's CPU (leaf 0x1A): 0x40 = Core (P), 0x20 = Atom (E).
CoreKind intel_core_kind_here() {
#if defined(VX_PLAT_X86)
  if (cpuid(0).a < 0x1a) return CoreKind::Unknown;
  if (!(cpuid(7, 0).d & (1u << 15))) return CoreKind::Unknown;  // "Hybrid" bit
  const uint32_t type = cpuid(0x1a).a >> 24;
  if (type == 0x40) return CoreKind::Performance;
  if (type == 0x20) return CoreKind::Efficiency;
#endif
  return CoreKind::Unknown;
}

uint64_t now_ns() {
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   std::chrono::steady_clock::now().time_since_epoch())
                                   .count());
}

const char* storage_kind_name(StorageKind k) {
  switch (k) {
    case StorageKind::NVMe: return "NVMe";
    case StorageKind::SataSsd: return "SATA/SAS SSD";
    case StorageKind::Hdd: return "HDD";
    case StorageKind::Network: return "network";
    case StorageKind::Other: return "other";
    default: return "unknown";
  }
}

// Adapted from Strata (src/apps/generate.cpp, Copyright (c) 2026 Niko1221 and the Strata contributors, MIT License):
// When VX_CUDA_EAGER_LOAD=1 is set, force eager CUDA module loading before the first CUDA call so kernel modules are
// loaded before the expert cache fills VRAM; always warn if CUDA_LAUNCH_BLOCKING=1 is active.
void ensure_cuda_runtime_env() {
  static const bool done = [] {
    const char* eager = std::getenv("VX_CUDA_EAGER_LOAD");
    const char* ml = std::getenv("CUDA_MODULE_LOADING");
    if (eager && std::strcmp(eager, "1") == 0 && (!ml || !*ml)) {
#if defined(_WIN32)
      _putenv_s("CUDA_MODULE_LOADING", "EAGER");
#else
      setenv("CUDA_MODULE_LOADING", "EAGER", 0);
#endif
    }
    const char* lb = std::getenv("CUDA_LAUNCH_BLOCKING");
    if (lb && std::strcmp(lb, "1") == 0) {
      std::fprintf(stderr,
                   "vx: warning: CUDA_LAUNCH_BLOCKING=1 is set in the environment; asynchronous H2D/compute overlap and "
                   "pipeline throughput will be severely degraded.\n");
    }
    return true;
  }();
  (void)done;
}

const char* build_id() noexcept {
#if defined(VX_BUILD_ID)
  return VX_BUILD_ID;
#else
  return "unknown";
#endif
}

}  // namespace vx::platform
