# Mistral 5 / NemoChonk Volta sm_70 execution engine (src/mistral5).
# mistral5_cpu_moe.cpp is host-only (zero CUDA dependencies) so vxhost and host unit tests
# compile and verify the AVX2/scalar S3 CPU MoE pool on both Linux and Windows builds.
target_sources(vxhost PRIVATE
  ${CMAKE_CURRENT_LIST_DIR}/mistral5_cpu_moe.cpp
)

if(VX_CUDA)
  target_sources(vxcuda PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/mistral5_kernels.cu
    ${CMAKE_CURRENT_LIST_DIR}/mistral5_engine.cu
    ${CMAKE_CURRENT_LIST_DIR}/mistral5_engine_load.cu
    ${CMAKE_CURRENT_LIST_DIR}/mistral5_engine_collectives.cu
    ${CMAKE_CURRENT_LIST_DIR}/mistral5_engine_moe.cu
    ${CMAKE_CURRENT_LIST_DIR}/mistral5_engine_decode.cu
    ${CMAKE_CURRENT_LIST_DIR}/mistral5_engine_spec.cu
    ${CMAKE_CURRENT_LIST_DIR}/mistral5_backend.cpp
  )
endif()
