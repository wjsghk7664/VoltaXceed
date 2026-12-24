#pragma once
#include <cstdint>

#if defined(_WIN32) && defined(AXD_FITQ_DLL_EXPORT)
#define AXD_FITQ_API __declspec(dllexport)
#else
#define AXD_FITQ_API
#endif

extern "C" {
AXD_FITQ_API int fitq128_encode_q8_0(int gpu_id, int type, const void* q8_host, int64_t n_blocks,
                                     uint8_t* out_host, double* out_sqnr_db);
AXD_FITQ_API int fitq128_encode_f32(int gpu_id, int type, const float* f32_host, int64_t n_blocks,
                                    uint8_t* out_host, double* out_sqnr_db);
AXD_FITQ_API int fitq128_encode_bf16(int gpu_id, int type, const uint16_t* bf16_host, int64_t n_blocks,
                                     uint8_t* out_host, double* out_sqnr_db);
}
