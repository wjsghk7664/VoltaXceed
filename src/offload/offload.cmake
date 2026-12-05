# S3 offloading core (src/offload): the host modules outside the engine's CUDA translation unit (engine hook v1: the
# engine-side part comes in through src/gpu/tracks.cuh -> offload/engine_track.cuh). Included by the top CMakeLists.
# Note: x86 SIMD (AVX2 / AVX-VNNI / AVX512-VNNI / AVX512-VBMI) and ARM64 SIMD (NEON / SDOT / I8MM) use per-function
# target attributes/pragmas and runtime CPUID/XGETBV/AT_HWCAP2 guards (never global -mavx512f or /arch:AVX512).
target_sources(vxhost PRIVATE
  ${CMAKE_CURRENT_LIST_DIR}/cpu_kernels.cpp
  ${CMAKE_CURRENT_LIST_DIR}/cpu_lane.cpp
  ${CMAKE_CURRENT_LIST_DIR}/market_dyn.cpp
  ${CMAKE_CURRENT_LIST_DIR}/sched.cpp
  ${CMAKE_CURRENT_LIST_DIR}/s3_registry.cpp)
