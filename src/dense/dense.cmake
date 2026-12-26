# CUDAXceed Universal Dense / VLM Engine (`vxdense_host` + `vxdense_cuda`).
# Unifies VoltaXceed-Dense (VTQ 1.0 sm_70, TP=2/TP=4 Extreme Collectives, Split-K Flash-Decoding),
# AmpereXceed-Dense (FITQ-128 & FITQ 1.0 INT4 TC / IMMA, 32-slot Continuous Batching, Paged KV, TP=2),
# AdaXceed-Dense (sm_89 zero-scratch NVFP4->FP8 QMMA, AdaPair-S8, 9.74x d512 prefill, zero-D2H SpecInfer),
# and BlackwellXceed-Dense (5th-gen NVFP4 / W4A4 / MXFP8 sm_120a / sm_121a, KvPagePool, PP/TP2).

add_library(vxdense_host STATIC
  src/dense/fitq/fitq_dense_model.cpp
  src/dense/gguf/gguf_writer.cpp
  src/dense/engine/kv_page_pool.cpp
  src/dense/tokenizer/tokenizer.cpp
  src/dense/model/dense_model.cpp
  src/dense/model/engram_adapter.cpp
  src/dense/model/lora.cpp
  src/dense/lora/lora_adapter.cpp
  src/dense/plan/dense_planner.cpp
  src/dense/kern/cpu_fitq_avx2.cpp
  src/dense/kern/cpu_fitq1_avx2.cpp
  src/dense/spec/batch_scheduler_core.cpp
  src/dense/spec/json_grammar.cpp
  src/dense/spec/prose.cpp
  src/dense/server/openai_server.cpp
  src/dense/server/protocol_adapters.cpp
  src/dense/ref/dense_ref.cpp
  src/dense/vision/vision_image.cpp
  src/dense/cli/bundle_hub.cpp
  src/dense/cli/axd_main.cpp
)
target_include_directories(vxdense_host BEFORE PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/dense")
target_include_directories(vxdense_host PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_include_directories(vxdense_host SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/third_party")
if(MSVC)
  target_compile_options(vxdense_host PRIVATE /wd4100 /wd4189 /wd4244 /wd4267 /wd4324 /wd4456 /wd4458)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64")
    target_compile_options(vxdense_host PRIVATE /arch:AVX2)
  endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  target_compile_options(vxdense_host PRIVATE -mavx2 -mfma -mf16c)
endif()
if(WIN32)
  target_link_libraries(vxdense_host PUBLIC shell32 secur32 crypt32)
endif()
target_link_libraries(vxdense_host PUBLIC vxhost)
if(VX_CUDA)
  target_compile_definitions(vxdense_host PUBLIC AXD_HAVE_CUDA=1 VXD_HAVE_CUDA=1 BXD_HAVE_CUDA=1 VX_HAVE_CUDA=1)
endif()

if(VX_CUDA)
  add_library(vxdense_cuda STATIC
    src/dense/quant/fitq_encoder_128.cu
    src/dense/quant/vtq_encoder_sm70.cu
    src/dense/kern/gpu_fitq1.cu
    src/dense/engine/hybrid_engine.cu
    src/dense/engine/fitq1_engine_backend.cu
    src/dense/engine/fitq1_tp2_backend.cu
    src/dense/engine/tp2_engine.cu
    src/dense/engine/pp_engine.cu
    src/dense/vision/vision_encoder.cu
    src/dense/spec/dflash_drafter.cu
    src/dense/spec/speculative.cpp
    src/dense/spec/batch_scheduler.cpp
    src/dense/cli/axd_kcheck.cu
  )
  target_include_directories(vxdense_cuda BEFORE PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/dense")
  target_include_directories(vxdense_cuda PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
  target_include_directories(vxdense_cuda SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/third_party")
  target_compile_definitions(vxdense_cuda PUBLIC AXD_HAVE_CUDA=1 VXD_HAVE_CUDA=1 BXD_HAVE_CUDA=1 VX_HAVE_CUDA=1)
  if(MSVC)
    target_compile_options(vxdense_cuda PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:/wd4100 /wd4189 /wd4244 /wd4267 /wd4324 /wd4456 /wd4458>
      $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/wd4100,/wd4189,/wd4244,/wd4267,/wd4324,/wd4456,/wd4458>
    )
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64")
      target_compile_options(vxdense_cuda PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/arch:AVX2>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/arch:AVX2>
      )
    endif()
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    target_compile_options(vxdense_cuda PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-mavx2 -mfma -mf16c>
      $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-mavx2,-mfma,-mf16c>
    )
  endif()
  target_link_libraries(vxdense_cuda PUBLIC vxdense_host CUDA::cudart_static)
  target_link_libraries(vxdense_host PUBLIC vxdense_cuda CUDA::cudart_static)
  if(TARGET vxserve)
    target_link_libraries(vxdense_cuda PUBLIC vxserve)
  endif()
  if(CX_ENABLE_MOE_MODELS AND TARGET vxcuda)
    target_sources(vxcuda PRIVATE src/serve/dense_backend.cpp)
    target_link_libraries(vxcuda PUBLIC vxdense_cuda)
    target_link_libraries(vxdense_cuda PUBLIC vxcuda)
  elseif(TARGET vxcuda)
    target_link_libraries(vxcuda PUBLIC vxdense_cuda)
    target_link_libraries(vxdense_cuda PUBLIC vxcuda)
  endif()
endif()

# Wave 3 Dense/VLM Hyper-W3 & Convergence Policy Fixture (host-runnable in both VX_CUDA=OFF and ON!)
enable_testing()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/dense_hyper_w3_fixture.cpp")
  add_executable(dense_hyper_w3_fixture tests/dense_hyper_w3_fixture.cpp)
  target_include_directories(dense_hyper_w3_fixture BEFORE PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/dense")
  target_include_directories(dense_hyper_w3_fixture SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/third_party")
  if(MSVC)
    target_compile_options(dense_hyper_w3_fixture PRIVATE /wd4100 /wd4189 /wd4244 /wd4267 /wd4324 /wd4456 /wd4458)
  endif()
  target_link_libraries(dense_hyper_w3_fixture PRIVATE vxdense_host)
  if(VX_CUDA)
    target_link_libraries(dense_hyper_w3_fixture PRIVATE vxdense_cuda)
  endif()
  add_test(NAME dense-hyper-w3-fixture COMMAND dense_hyper_w3_fixture)
endif()
