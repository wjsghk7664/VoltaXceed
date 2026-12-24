# Gemma 4 MoE (26B-A4B) Ampere sm_80/sm_86 native execution engine + DFlash drafter (src/gemma4).
# Include from top-level CMakeLists.txt after src/mistral5/mistral5.cmake so vxcuda provides
# Gemma 4 CUDA kernels, DFlash block-diffusion drafter, serving backend, and CLI runners.
if(VX_CUDA)
  target_sources(vxcuda PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/gemma4_kernels.cu
    ${CMAKE_CURRENT_LIST_DIR}/gemma4_dflash.cu
    ${CMAKE_CURRENT_LIST_DIR}/gemma4_engine.cu
    ${CMAKE_CURRENT_LIST_DIR}/gemma4_backend.cpp
  )
endif()
