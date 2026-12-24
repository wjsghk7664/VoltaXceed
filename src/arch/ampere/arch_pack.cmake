# Ampere (sm_80 GA100 + sm_86/87 GA10x + sm_80+ forward-compatible Tensor Core / IMMA) architecture pack
target_sources(vxhost PRIVATE "${CMAKE_CURRENT_LIST_DIR}/arch_registry_hook.cpp")
if(CX_ENABLE_MOE_MODELS AND TARGET vxcuda AND CX_AMPERE_CUDA_ARCHS)
  set(_CX_AMP_CU_SRCS
    "${CMAKE_CURRENT_LIST_DIR}/pf_imma_sm86.cu"
    "${CMAKE_CURRENT_LIST_DIR}/pf_attn_gdn_sm86.cu"
  )
  set_source_files_properties(${_CX_AMP_CU_SRCS} PROPERTIES
    CUDA_ARCHITECTURES "${CX_AMPERE_CUDA_ARCHS}"
  )
  target_sources(vxcuda PRIVATE ${_CX_AMP_CU_SRCS})
endif()
