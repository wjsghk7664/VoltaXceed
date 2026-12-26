# S2 speculation (module 4f): host library + the vx-spec tool. Included from the top-level CMakeLists.txt after the
# vxhost / vxcuda targets (engine hook v1). The engine-side part (src/spec/engine_track.cuh with tree_ops.cuh) is
# compiled inside src/gpu/engine.cu through src/gpu/tracks.cuh.
add_library(vxspec STATIC
  src/spec/sampler.cpp
  src/spec/prose.cpp
  src/spec/tree.cpp
  src/spec/selftest.cpp
  src/spec/drafter_file.cpp
  src/spec/lang_guard.cpp
  src/spec/dmtp_policy.cpp
)
target_include_directories(vxspec PUBLIC src)
target_link_libraries(vxspec PUBLIC vxhost)

if(VX_CUDA)
  # vxcuda (engine.cu) holds the S2 engine and needs the S2 host library (sampler, tree, drafter file)
  target_link_libraries(vxcuda PUBLIC vxspec)
endif()

if(NOT VX_MULTICALL)
  add_executable(vx-spec src/spec/vx_spec_main.cpp)
  target_link_libraries(vx-spec PRIVATE vxspec)
  if(VX_CUDA)
    target_sources(vx-spec PRIVATE src/spec/vx_spec_gpu.cpp)
    target_compile_definitions(vx-spec PRIVATE VX_HAVE_CUDA=1)
    target_link_libraries(vx-spec PRIVATE vxcuda)
  endif()
endif()
