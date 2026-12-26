# Serving layer (src/serve) sources, shared by the full engine build (serve.cmake) and host-only test builds.
# Every .cpp in this folder except the entry points; borrowed code adapted for VoltaXceed lives in third_party/llama/vx_*.cpp
# (compiled without our warning flags, origin noted in each file).
file(GLOB VX_SERVE_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_LIST_DIR}/*.cpp)
list(FILTER VX_SERVE_SOURCES EXCLUDE REGEX "(vx_serve_main|gpu_backend|ds41_backend|dense_backend)\\.cpp$")
set(VX_TP_DIR ${CMAKE_CURRENT_LIST_DIR}/../../third_party)
file(GLOB VX_SERVE_TP_ADAPTED CONFIGURE_DEPENDS ${VX_TP_DIR}/llama/vx_*.cpp)
set(VX_SERVE_THIRD_PARTY ${VX_TP_DIR}/httplib/httplib.cpp ${VX_TP_DIR}/llama/unicode-data.cpp ${VX_SERVE_TP_ADAPTED})
