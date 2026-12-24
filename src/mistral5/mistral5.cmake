# Mistral 5 / NemoChonk Volta sm_70 execution engine (src/mistral5).
# mistral5_cpu_moe.cpp and mistral5_remote_aux_proto.cpp are host-only (zero CUDA dependencies)
# so vxhost and host unit tests compile and verify the AVX2/scalar S3 CPU MoE pool and 40GbE
# RemoteAux wire protocol / 3-tier placement planners on both Linux and Windows builds.
target_sources(vxhost PRIVATE
  ${CMAKE_CURRENT_LIST_DIR}/mistral5_cpu_moe.cpp
  ${CMAKE_CURRENT_LIST_DIR}/mistral5_remote_aux_proto.cpp
  ${CMAKE_CURRENT_LIST_DIR}/mistral5_pp_client.cpp
)

if(VX_CUDA)
  target_compile_definitions(vxhost PRIVATE VX_M5_HAVE_CUDA_WORKER=1)
  target_sources(vxcuda PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/mistral5_kernels.cu
    ${CMAKE_CURRENT_LIST_DIR}/mistral5_remote_aux.cu
    ${CMAKE_CURRENT_LIST_DIR}/mistral5_pp_worker.cu
    ${CMAKE_CURRENT_LIST_DIR}/mistral5_engine.cu
    ${CMAKE_CURRENT_LIST_DIR}/mistral5_engine_load.cu
    ${CMAKE_CURRENT_LIST_DIR}/mistral5_engine_collectives.cu
    ${CMAKE_CURRENT_LIST_DIR}/mistral5_engine_moe.cu
    ${CMAKE_CURRENT_LIST_DIR}/mistral5_engine_decode.cu
    ${CMAKE_CURRENT_LIST_DIR}/mistral5_engine_spec.cu
    ${CMAKE_CURRENT_LIST_DIR}/mistral5_backend.cpp
  )
endif()
