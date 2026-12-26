#pragma once

// Architecture-safe minBlocksPerMultiprocessor clamping for multi-arch CUDA builds.
// Preserves the exact requested min_blks on every architecture whose hardware SM thread
// capacity accommodates (threads * min_blks), while clamping down only where
// (threads * min_blks) exceeds hardware maxThreadsPerMultiProcessor
// (Turing sm_75 = 1024; Ampere sm_86 / Orin sm_87 / Ada sm_89 / Blackwell sm_120+ = 1536)
// so ptxas never emits out-of-range .minnctapersm warnings/errors under -Werror=all-warnings.
#if defined(__CUDA_ARCH__)
  #if __CUDA_ARCH__ == 750
    #define VX_ARCH_MAX_THREADS_PER_SM 1024
  #elif (__CUDA_ARCH__ == 860) || (__CUDA_ARCH__ == 870) || (__CUDA_ARCH__ == 890) || (__CUDA_ARCH__ >= 1200)
    #define VX_ARCH_MAX_THREADS_PER_SM 1536
  #else
    #define VX_ARCH_MAX_THREADS_PER_SM 2048
  #endif
#else
  #define VX_ARCH_MAX_THREADS_PER_SM 2048
#endif

#define VX_CLAMP_MIN_BLOCKS(threads, min_blks) \
  ((((min_blks) * (threads)) <= VX_ARCH_MAX_THREADS_PER_SM) \
       ? (min_blks) \
       : ((VX_ARCH_MAX_THREADS_PER_SM / (threads)) > 0 ? (VX_ARCH_MAX_THREADS_PER_SM / (threads)) : 1))
