# S5 memory tier (src/tier): host modules (RAM market, SSD queue, pinned arenas, page cache, expert tier) in the host
# library. The engine-side part (tier/ssd_gate.cuh, tier/s3_bridge.cuh) is compiled inside src/gpu/engine.cu through the
# S3 track (offload/engine_track.cuh). Included by the top CMakeLists.
target_sources(vxhost PRIVATE
  ${CMAKE_CURRENT_LIST_DIR}/ssd_io.cpp
  ${CMAKE_CURRENT_LIST_DIR}/ram_market.cpp
  ${CMAKE_CURRENT_LIST_DIR}/pinned.cpp
  ${CMAKE_CURRENT_LIST_DIR}/page_cache.cpp
  ${CMAKE_CURRENT_LIST_DIR}/expert_tier.cpp
  ${CMAKE_CURRENT_LIST_DIR}/ple_tier.cpp)
target_sources(vxhost PRIVATE
  ${CMAKE_CURRENT_LIST_DIR}/state_image_io.cpp
  ${CMAKE_CURRENT_LIST_DIR}/slot_state_store.cpp)
if(VX_CUDA AND NOT VX_MULTICALL)
  # vx-tier: SSD rate, pinned register limit, page-cache residency, request state between tiers (src/tier/vx_tier_main.cpp)
  add_executable(vx-tier ${CMAKE_CURRENT_LIST_DIR}/vx_tier_main.cpp)
  target_compile_definitions(vx-tier PRIVATE VX_HAVE_CUDA=1)
  target_link_libraries(vx-tier PRIVATE vxcuda)
endif()
