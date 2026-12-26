# Ampere (sm_80 GA100 + sm_86/87 GA10x + sm_80+ forward-compatible Tensor Core / IMMA) architecture pack
target_sources(vxhost PRIVATE "${CMAKE_CURRENT_LIST_DIR}/arch_registry_hook.cpp")
if(CX_ENABLE_MOE_MODELS AND TARGET vxcuda AND CX_AMPERE_CUDA_ARCHS)
  add_library(vxcuda_ampere STATIC
    "${CMAKE_CURRENT_LIST_DIR}/pf_imma_sm86.cu"
    "${CMAKE_CURRENT_LIST_DIR}/pf_attn_gdn_sm86.cu"
  )
  set_target_properties(vxcuda_ampere PROPERTIES
    CUDA_ARCHITECTURES "${CX_AMPERE_CUDA_ARCHS}"
  )
  target_compile_definitions(vxcuda_ampere PRIVATE VX_HAVE_CUDA=1)
  target_include_directories(vxcuda_ampere BEFORE PRIVATE "${CMAKE_SOURCE_DIR}/src/arch")
  target_include_directories(vxcuda_ampere PUBLIC "${CMAKE_SOURCE_DIR}/src")
  target_link_libraries(vxcuda_ampere PUBLIC vxhost CUDA::cudart_static)
  target_link_libraries(vxcuda PUBLIC vxcuda_ampere)
endif()
