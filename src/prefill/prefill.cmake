# S4 prefill (module 4g): the vx-prefill tool. Included from the top-level CMakeLists.txt after the vxhost / vxcuda
# targets (engine hook v1). The engine-side part (src/prefill/engine_track.cuh with pf_engine.cuh and src/kern/pf_*.cuh)
# is compiled inside src/gpu/engine.cu through src/gpu/tracks.cuh.
if(VX_CUDA AND NOT VX_MULTICALL)
  add_executable(vx-prefill ${CMAKE_CURRENT_LIST_DIR}/vx_pf_main.cpp ${CMAKE_CURRENT_LIST_DIR}/../cli/vx_pf_cmd.cpp)
  target_compile_definitions(vx-prefill PRIVATE VX_HAVE_CUDA=1)
  target_link_libraries(vx-prefill PRIVATE vxcuda vxhost)
endif()
