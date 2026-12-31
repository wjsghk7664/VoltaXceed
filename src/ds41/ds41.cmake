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
target_link_libraries(vxds_host PUBLIC vxhost)
target_link_libraries(vxhost PUBLIC vxds_host)
if(NOT VX_CUDA)
  target_compile_definitions(vxds_host PRIVATE VX_DS41_HOST_ONLY=1)
endif()

if(VX_CUDA)
  add_library(vxds_cuda STATIC
    src/ds41/ds41_kernels.cu
    src/ds41/ds41_kernels_vtq.cu
    src/ds41/ds41_gpu_sampler.cu
    src/ds41/ds41_expert_pool.cu
    src/ds41/ds41_remote_aux.cu
    src/ds41/ds41_remote_pp.cu
    src/ds41/ds41_engine.cu
    src/ds41/ds41_fitq2_engine.cu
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
  target_compile_definitions(vxds_cuda PRIVATE VX_HAVE_CUDA=1)
  target_include_directories(vxds_cuda PUBLIC src)
  target_include_directories(vxds_cuda SYSTEM PRIVATE third_party)
  target_link_libraries(vxds_cuda PUBLIC vxfitq2_cuda vxds_host vxspec vxhost CUDA::cudart_static)
  if("hopper" IN_LIST CX_ACTIVE_ARCH_PACKS AND CX_HOPPER_CUDA_ARCHS)
    add_library(vxds_hopper STATIC
      src/arch/hopper/hopper_ds41_sm90.cu
    )
    set_target_properties(vxds_hopper PROPERTIES
      CUDA_ARCHITECTURES "${CX_HOPPER_CUDA_ARCHS}"
    )
    if(MSVC)
      target_compile_options(vxds_hopper PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/wd4324,/wd4100,/wd4244,/wd4267,/wd4456,/wd4458>
      )
    endif()
    target_compile_definitions(vxds_hopper PRIVATE VX_HAVE_CUDA=1)
    target_include_directories(vxds_hopper BEFORE PRIVATE "${CMAKE_SOURCE_DIR}/src/arch")
    target_include_directories(vxds_hopper PUBLIC "${CMAKE_SOURCE_DIR}/src")
    target_include_directories(vxds_hopper SYSTEM PRIVATE third_party)
    target_link_libraries(vxds_hopper PUBLIC vxds_host vxhost CUDA::cudart_static)
    target_link_libraries(vxds_cuda PUBLIC vxds_hopper)
  endif()
  target_link_libraries(vxcuda PUBLIC vxds_cuda)
endif()
