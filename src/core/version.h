#pragma once
// Centralized CUDAXceed / architecture fork version & diagnostic banner helpers.

#include <cstdio>
#include <string>

#ifndef VX_VERSION_STR
#define VX_VERSION_STR "1.0.1"
#endif

#ifndef CX_VERSION_STR
#define CX_VERSION_STR VX_VERSION_STR
#endif

#ifndef CX_BRAND_NAME
#define CX_BRAND_NAME "CUDAXceed"
#endif

#ifndef CX_BRAND_SLUG
#define CX_BRAND_SLUG "cudaxceed"
#endif

#ifndef VX_GIT_SHA
#define VX_GIT_SHA "unknown"
#endif

#ifndef VX_COMPILED_CUDA_ARCHS
#define VX_COMPILED_CUDA_ARCHS "none"
#endif

namespace vx {

inline std::string cuda_version_tag() {
#if defined(VX_HAVE_CUDA) || defined(AXD_HAVE_CUDA)
#if defined(VX_CUDA_VERSION_MAJOR) && defined(VX_CUDA_VERSION_MINOR)
  return std::to_string(VX_CUDA_VERSION_MAJOR) + "." + std::to_string(VX_CUDA_VERSION_MINOR);
#else
  return "ON";
#endif
#else
  return "OFF";
#endif
}

inline void print_version_banner(const char* build_id_str, const char* arch_packs_csv) {
  const char* bid = (build_id_str && *build_id_str) ? build_id_str : VX_GIT_SHA;
  const char* packs = (arch_packs_csv && *arch_packs_csv) ? arch_packs_csv : "none";
  const std::string cuda_tag = cuda_version_tag();
  const char* sms = (cuda_tag == "OFF") ? "none" : VX_COMPILED_CUDA_ARCHS;
  std::printf("%s %s (git:%s, build:%s)\n", CX_BRAND_NAME, VX_VERSION_STR, VX_GIT_SHA, bid);
  std::printf("CUDA: %s | Arch packs: %s | Compiled SMs: %s\n", cuda_tag.c_str(), packs, sms);
}

}  // namespace vx
