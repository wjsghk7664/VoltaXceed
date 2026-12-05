# S7 multi-card caller and planner. S2's controller is compiled into vxcuda's engine translation unit, so every
# executable that links that engine needs these definitions (vx, vx-spec, vx-prefill, vx-tier and vx-serve).
if(VX_CUDA)
  target_sources(vxcuda PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/multi_engine.cpp
    ${CMAKE_CURRENT_LIST_DIR}/split_plan.cpp)
else()
  target_sources(vxhost PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/split_plan.cpp)
  target_compile_definitions(vxhost PRIVATE VX_HOST_ONLY_STUBS=1)
endif()
