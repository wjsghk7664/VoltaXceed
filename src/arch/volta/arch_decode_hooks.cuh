#pragma once
#if !defined(VX_ENGINE_TU)
#error "arch_decode_hooks.cuh defines TU-private __device__ globals (g_q8s_ss4, g_l1x_xpack, etc.) and must only be included from src/gpu/engine.cu"
#endif
// VoltaXceed sm_70 specialized decode hooks (hc_tc_volta + l1x_tc2_volta).
#include "hc_tc_volta.cuh"
