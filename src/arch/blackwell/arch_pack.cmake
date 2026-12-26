# BlackwellXceed (sm_120a Consumer RTX 50xx / RTX PRO 6000 + sm_121a Grace Blackwell GB10 DGX Spark)
# MoE architecture optimization pack:
#   - 5th-gen Tensor Core block-scaled NVFP4 (`scale_vec::4X.ue4m3`) & MXFP4 (`scale_vec::2X.ue8m0`)
#   - Full-rate MXFP8 (`scale_vec::1X.ue8m0`) for VTQ 1.0 & DeepSeek-V4.1 32x32 FP8
#   - 1-cycle `cvt.rn.f16x2.e2m1x2` & `e4m3x2` grouped MoE decode/SpecTree (Qwen4, Qwen3.8-Flash-Next, Mistral 5, DS4.1)
target_sources(vxhost PRIVATE "${CMAKE_CURRENT_LIST_DIR}/arch_registry_hook.cpp")

if(CX_ENABLE_MOE_MODELS AND TARGET vxcuda AND CX_BLACKWELL_CUDA_ARCHS)
  add_library(vxcuda_blackwell STATIC
    "${CMAKE_CURRENT_LIST_DIR}/bw_moe_kernels_sm120.cu"
    "${CMAKE_CURRENT_LIST_DIR}/bw_mistral5_sm120.cu"
  )
  set_target_properties(vxcuda_blackwell PROPERTIES
    CUDA_ARCHITECTURES "${CX_BLACKWELL_CUDA_ARCHS}"
  )
  target_compile_definitions(vxcuda_blackwell PRIVATE VX_HAVE_CUDA=1)
  target_include_directories(vxcuda_blackwell BEFORE PRIVATE "${CMAKE_SOURCE_DIR}/src/arch")
  target_include_directories(vxcuda_blackwell PUBLIC "${CMAKE_SOURCE_DIR}/src")
  target_link_libraries(vxcuda_blackwell PUBLIC vxhost CUDA::cudart_static)
  target_link_libraries(vxcuda PUBLIC vxcuda_blackwell)
endif()

if(CX_ENABLE_MOE_MODELS AND TARGET vxds_cuda AND CX_BLACKWELL_CUDA_ARCHS)
  add_library(vxds_blackwell STATIC
    "${CMAKE_CURRENT_LIST_DIR}/bw_ds41_sm120.cu"
  )
  set_target_properties(vxds_blackwell PROPERTIES
    CUDA_ARCHITECTURES "${CX_BLACKWELL_CUDA_ARCHS}"
  )
  target_compile_definitions(vxds_blackwell PRIVATE VX_HAVE_CUDA=1)
  target_include_directories(vxds_blackwell BEFORE PRIVATE "${CMAKE_SOURCE_DIR}/src/arch")
  target_include_directories(vxds_blackwell PUBLIC "${CMAKE_SOURCE_DIR}/src")
  target_link_libraries(vxds_blackwell PUBLIC vxds_host vxhost CUDA::cudart_static)
  target_link_libraries(vxds_cuda PUBLIC vxds_blackwell)
endif()
