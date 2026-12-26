# SPDX-License-Identifier: MIT
# CUDAXceed Hy4.1-flash (`hy_v4_flash`) cross-platform host & all-5-arch CUDA targets.
# Native specialized across Volta sm_70, Turing sm_75, Ampere sm_80/86, Ada sm_89, and Blackwell sm_120a.
# Supports VTQ 1.0 GGUF (VTQ_T2..T5), FITQ 1.0 (.fitq), standard GGUF (Q4_K/Q8_0/BF16),
# 0-VRAM Engram, Hybrid Gated-MLA + Compressed DSA Indexer, LatentMoE, and DFly2.1 (v1 + v2).

add_library(vxhy4_host STATIC
  src/hy4/hy4_engram.cpp
  src/hy4/hy4_cpu_moe.cpp
)
target_include_directories(vxhy4_host PUBLIC src)
target_include_directories(vxhy4_host SYSTEM PRIVATE third_party)
if(MSVC)
  target_compile_options(vxhy4_host PRIVATE /wd4324 /wd4100 /wd4244 /wd4267 /wd4456 /wd4458)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64")
    set_source_files_properties(
      src/hy4/hy4_cpu_moe.cpp
      src/hy4/hy4_engram.cpp
      PROPERTIES COMPILE_OPTIONS "/arch:AVX2"
    )
  endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  set_source_files_properties(
    src/hy4/hy4_cpu_moe.cpp
    src/hy4/hy4_engram.cpp
    PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-mfma;-mf16c"
  )
endif()
if(UNIX)
  find_package(Threads REQUIRED)
  target_link_libraries(vxhy4_host PUBLIC Threads::Threads)
endif()
if(CX_ENABLE_DS41 AND TARGET vxds_host)
  target_link_libraries(vxhy4_host PUBLIC vxds_host)
endif()
target_link_libraries(vxhost PUBLIC vxhy4_host)

if(VX_CUDA)
  add_library(vxhy4_cuda STATIC
    src/hy4/hy4_kernels.cu
    src/hy4/hy4_mla.cu
    src/hy4/hy4_dfly.cu
    src/hy4/hy4_engine.cu
    src/hy4/hy4_backend.cpp
  )
  set_source_files_properties(
    src/hy4/hy4_engine.cu
    PROPERTIES LANGUAGE CXX
  )
  if(MSVC)
    target_compile_options(vxhy4_cuda PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:/wd4324 /wd4100 /wd4244 /wd4267 /wd4456 /wd4458>
      $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/wd4324,/wd4100,/wd4244,/wd4267,/wd4456,/wd4458>
    )
  endif()
  target_include_directories(vxhy4_cuda PUBLIC src)
  target_include_directories(vxhy4_cuda SYSTEM PRIVATE third_party)
  target_link_libraries(vxhy4_cuda PUBLIC vxhy4_host vxspec vxserve vxhost CUDA::cudart_static)
  if(CX_ENABLE_DS41 AND TARGET vxds_cuda)
    target_link_libraries(vxhy4_cuda PUBLIC vxds_cuda)
  endif()
  target_link_libraries(vxcuda PUBLIC vxhy4_cuda)
endif()
