# Mistral 5 / NemoChonk unified execution engines (src/mistral5):
# - Host CPU kernels & 40GbE RemoteAux wire protocol live in vxhost so both CUDA hybrid offload and
#   host-only CTest builds (-DVX_CUDA=OFF) compile and verify them cleanly on Linux and Windows.
# - Primary CUDA engine (`vx::mistral5`): FITQ 1.0 + AVX-VNNI + Pixtral Vision + REAP + Ada sm_89 +
#   Blackwell sm_120 FP4 + ragged Flash-422B + Heterogeneous Multi-GPU Asymmetric EP.
# - Modular VTQ CUDA engine (`vx::mistral5::vtq_mod`): Volta sm_70 HMMA.884 + Wave 6C-2 VTQ_NM +
#   40GbE RemoteAux + 1-Graph MTP/DFlash2/DMTP + LoRA hot-load.
target_sources(vxhost PRIVATE
  ${CMAKE_CURRENT_LIST_DIR}/mistral5_fitq1_cpu.cpp
  ${CMAKE_CURRENT_LIST_DIR}/mistral5_mxfp4_cpu.cpp
  ${CMAKE_CURRENT_LIST_DIR}/mistral5_cpu_moe.cpp
  ${CMAKE_CURRENT_LIST_DIR}/mistral5_remote_aux_proto.cpp
  ${CMAKE_CURRENT_LIST_DIR}/vtq_mod/mistral5_pp_client.cpp
)

# Include from top-level CMakeLists.txt after src/serve/serve.cmake and
# `target_link_libraries(vxcuda PUBLIC vxserve)` so vx, vx-serve, and vx-prefill
# all receive both Mistral 5 CUDA engines, backend dispatcher, and CLI helpers through vxcuda.
if(VX_CUDA)
  target_compile_definitions(vxhost PRIVATE VX_M5_HAVE_CUDA_WORKER=1)
  target_sources(vxcuda PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/mistral5_fitq1.cu
    ${CMAKE_CURRENT_LIST_DIR}/mistral5_kernels.cu
    ${CMAKE_CURRENT_LIST_DIR}/mistral5_engine.cu
    ${CMAKE_CURRENT_LIST_DIR}/mistral5_backend.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mistral5_remote_aux.cu
    ${CMAKE_CURRENT_LIST_DIR}/vtq_mod/mistral5_pp_worker.cu
    ${CMAKE_CURRENT_LIST_DIR}/vtq_mod/mistral5_kernels.cu
    ${CMAKE_CURRENT_LIST_DIR}/vtq_mod/mistral5_engine.cu
    ${CMAKE_CURRENT_LIST_DIR}/vtq_mod/mistral5_engine_load.cu
    ${CMAKE_CURRENT_LIST_DIR}/vtq_mod/mistral5_engine_collectives.cu
    ${CMAKE_CURRENT_LIST_DIR}/vtq_mod/mistral5_engine_moe.cu
    ${CMAKE_CURRENT_LIST_DIR}/vtq_mod/mistral5_engine_decode.cu
    ${CMAKE_CURRENT_LIST_DIR}/vtq_mod/mistral5_engine_spec.cu
    ${CMAKE_CURRENT_LIST_DIR}/vtq_mod/mistral5_backend.cpp
  )
endif()
