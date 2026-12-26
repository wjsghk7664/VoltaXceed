# SPDX-License-Identifier: MIT
# Turing (sm_75 TU102/TU104/TU106/TU116: Quadro RTX 8000/6000, Titan RTX, RTX 2080 Ti, T4) architecture pack
target_sources(vxhost PRIVATE "${CMAKE_CURRENT_LIST_DIR}/arch_registry_hook.cpp")
if(CX_ENABLE_MOE_MODELS AND TARGET vxcuda AND CX_TURING_CUDA_ARCHS)
  add_library(vxcuda_turing STATIC
    "${CMAKE_CURRENT_LIST_DIR}/pf_imma_sm75.cu"
    "${CMAKE_CURRENT_LIST_DIR}/pf_attn_gdn_sm75.cu"
  )
  set_target_properties(vxcuda_turing PROPERTIES
    CUDA_ARCHITECTURES "${CX_TURING_CUDA_ARCHS}"
  )
  target_compile_definitions(vxcuda_turing PRIVATE VX_HAVE_CUDA=1)
  target_include_directories(vxcuda_turing BEFORE PRIVATE "${CMAKE_SOURCE_DIR}/src/arch")
  target_include_directories(vxcuda_turing PUBLIC "${CMAKE_SOURCE_DIR}/src")
  target_link_libraries(vxcuda_turing PUBLIC vxhost CUDA::cudart_static)
  target_link_libraries(vxcuda PUBLIC vxcuda_turing)
endif()
