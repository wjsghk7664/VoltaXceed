# Serving layer (src/serve): included from the top-level CMakeLists.txt after spec.cmake. The
# engine-side part (src/serve/engine_track.cuh: slot snapshots) is compiled inside src/gpu/engine.cu through
# src/gpu/tracks.cuh. Borrowed libraries (third_party/: nlohmann json, minja, cpp-httplib, llama.cpp GBNF / unicode
# tables, all MIT) build without our warning flags.
include(${CMAKE_CURRENT_LIST_DIR}/serve_sources.cmake)
add_library(vxserve_tp STATIC ${VX_SERVE_THIRD_PARTY})
target_include_directories(vxserve_tp SYSTEM PUBLIC ${VX_TP_DIR} ${VX_TP_DIR}/llama)
if(MSVC)
  target_compile_options(vxserve_tp PRIVATE /W0 /bigobj)
else()
  target_compile_options(vxserve_tp PRIVATE -w)
endif()
add_library(vxserve STATIC ${VX_SERVE_SOURCES})
target_include_directories(vxserve PUBLIC src)
target_include_directories(vxserve SYSTEM PUBLIC ${VX_TP_DIR})
target_link_libraries(vxserve PUBLIC vxspec vxhost vxserve_tp)
if(WIN32)
  target_link_libraries(vxserve PUBLIC ws2_32 secur32 crypt32)
elseif(UNIX)
  target_link_libraries(vxserve PUBLIC ${CMAKE_DL_LIBS})
endif()
# Standalone serving executable (serve / chat / ctl / plan / probe / bench / fetch-mtp / export-tokenizer);
# when VX_MULTICALL=ON, vx embeds vx_serve_main and installs vx-serve as a relative symlink to vx.
if(NOT VX_MULTICALL)
  add_executable(vx-serve src/serve/vx_serve_main.cpp)
  target_link_libraries(vx-serve PRIVATE vxserve)
  if(VX_CUDA)
    target_sources(vx-serve PRIVATE src/serve/gpu_backend.cpp)
    target_compile_definitions(vx-serve PRIVATE VX_SERVE_GPU=1)
    target_link_libraries(vx-serve PRIVATE vxcuda)
  endif()
endif()
