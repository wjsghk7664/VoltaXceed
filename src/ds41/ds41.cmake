# VoltaXceed DeepSeek-V4.1 (`deepseek_v41`) host & Volta `sm_70` CUDA targets.
# Supports VTQ GGUF v3 (`VTQ_T2..T5`), 0-Conversion Raw HF Safetensors (`FP4_E2M1_X2` + `FP8_E4M3` + `BF16`), and `.vxds`.
add_library(vxds_host STATIC
  src/ds41/vxds_format.cpp
  src/ds41/ds41_engram.cpp
  src/ds41/ds41_cpu_moe.cpp
  src/ds41/ds41_qsfp.cpp
)
target_include_directories(vxds_host PUBLIC src)
target_include_directories(vxds_host SYSTEM PRIVATE third_party)
if(MSVC)
  target_compile_options(vxds_host PRIVATE /wd4324)
endif()
if(UNIX AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  set_source_files_properties(
    src/ds41/ds41_cpu_moe.cpp
    src/ds41/ds41_engram.cpp
    PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-mfma;-mf16c"
  )
elseif(MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  set_source_files_properties(
    src/ds41/ds41_cpu_moe.cpp
    src/ds41/ds41_engram.cpp
    PROPERTIES COMPILE_OPTIONS "/arch:AVX2"
  )
endif()
if(UNIX)
  find_package(Threads REQUIRED)
  target_link_libraries(vxds_host PUBLIC Threads::Threads)
endif()
target_link_libraries(vxhost PUBLIC vxds_host)

if(VX_CUDA)
  if(UNIX AND NOT APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    add_library(vxds_cuda STATIC
      src/ds41/ds41_kernels.cu
      src/ds41/ds41_kernels_vtq.cu
      src/ds41/ds41_gpu_sampler.cu
      src/ds41/ds41_expert_pool.cu
      src/ds41/ds41_remote_aux.cu
      src/ds41/ds41_remote_pp.cu
      src/ds41/ds41_engine.cu
      src/serve/ds41_backend.cpp
    )
    set_source_files_properties(
      src/ds41/ds41_expert_pool.cu
      src/ds41/ds41_remote_aux.cu
      src/ds41/ds41_remote_pp.cu
      src/ds41/ds41_engine.cu
      PROPERTIES LANGUAGE CXX
    )
    target_include_directories(vxds_cuda PUBLIC src)
    target_include_directories(vxds_cuda SYSTEM PRIVATE third_party)
    target_link_libraries(vxds_cuda PUBLIC vxds_host vxspec vxhost CUDA::cudart_static)
  else()
    add_library(vxds_cuda STATIC
      src/serve/ds41_backend.cpp
    )
    target_include_directories(vxds_cuda PUBLIC src)
    target_link_libraries(vxds_cuda PUBLIC vxds_host vxspec vxhost)
  endif()
  target_link_libraries(vxcuda PUBLIC vxds_cuda)
endif()
