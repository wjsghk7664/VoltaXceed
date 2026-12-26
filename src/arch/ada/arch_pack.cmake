# Ada Lovelace (sm_89: Consumer RTX 4060..4090 & Workstation/DC L4 / L40S / RTX 6000 Ada)
# architecture optimization pack:
#   - Runtime adaptive telemetry & auto-tuner (`ada_policy.h` / `ada_l2_policy.cuh`): zero card-name hardcoding,
#     probes SM count, L2 cache size, max persisting L2 window, WDDM/TCC mode, and actual FP8 f32-vs-f16 MMA rate.
#   - Engine A (`adapair_s8_imma_sm89.cuh`): Zero-SMEM, Zero-Shuffle, Zero-xsum `AdaPair-S8` Direct-IMMA
#     (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`) accelerating VTQ 1.0 (`64..69`) & future ATQ 1.0 (`70..73`).
#   - Engine B (`ada_fp8_gemm_sm89.cuh`, `ada_nvfp4_e4m3_sm89.cuh`): Adaptive Full-Rate FP8 E4M3 Tensor Core
#     (`mma.m16n8k32.{f16|f32}.e4m3.e4m3` with K=128 FP32 promotion) & L2-resident QAT NVFP4 -> E4M3/128 bridge.
target_sources(vxhost PRIVATE "${CMAKE_CURRENT_LIST_DIR}/arch_registry_hook.cpp")
