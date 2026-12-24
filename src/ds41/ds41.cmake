# CUDAXceed DeepSeek-V4.1 (`deepseek_v41`) cross-platform host & multi-SM CUDA targets.
# Native specialized on Volta `sm_70` (HMMA.884 / VTQ Quadpair) and portable-compatible across
# Turing / Ampere / Ada / Hopper / Blackwell (`sm_75..sm_121a`) on Linux & Windows (x86_64 & ARM64).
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
  target_compile_options(vxds_host PRIVATE /wd4324 /wd4100 /wd4244 /wd4267 /wd4456 /wd4458)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64")
    set_source_files_properties(
      src/ds41/ds41_cpu_moe.cpp
      src/ds41/ds41_engram.cpp
      PROPERTIES COMPILE_OPTIONS "/arch:AVX2"
    )
  endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  set_source_files_properties(
    src/ds41/ds41_cpu_moe.cpp
    src/ds41/ds41_engram.cpp
    PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-mfma;-mf16c"
  )
endif()
if(UNIX)
  find_package(Threads REQUIRED)
  target_link_libraries(vxds_host PUBLIC Threads::Threads)
endif()
target_link_libraries(vxhost PUBLIC vxds_host)

if(VX_CUDA)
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
  if(MSVC)
    target_compile_options(vxds_cuda PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:/wd4324 /wd4100 /wd4244 /wd4267 /wd4456 /wd4458>
      $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/wd4324,/wd4100,/wd4244,/wd4267,/wd4456,/wd4458>
    )
  endif()
  target_include_directories(vxds_cuda PUBLIC src)
  target_include_directories(vxds_cuda SYSTEM PRIVATE third_party)
  target_link_libraries(vxds_cuda PUBLIC vxds_host vxspec vxhost CUDA::cudart_static)
  target_link_libraries(vxcuda PUBLIC vxds_cuda)
endif()
