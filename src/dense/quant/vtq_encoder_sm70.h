#pragma once
#include <cstdint>

#if defined(_WIN32) && defined(AXD_VTQ_DLL_EXPORT)
#define AXD_VTQ_API __declspec(dllexport)
#elif defined(__GNUC__) || defined(__clang__)
#define AXD_VTQ_API __attribute__((visibility("default")))
#else
#define AXD_VTQ_API
#endif

extern "C" {
AXD_VTQ_API int vtq128_encode_f32(int device, int type, const float* f32_host, int64_t n_blocks,
                                  uint8_t* out_host, double* out_sqnr_db);
AXD_VTQ_API int vtq128_encode_bf16(int device, int type, const uint16_t* bf16_host, int64_t n_blocks,
                                   uint8_t* out_host, double* out_sqnr_db);
AXD_VTQ_API int vtq128_encode_f16(int device, int type, const uint16_t* f16_host, int64_t n_blocks,
                                  uint8_t* out_host, double* out_sqnr_db);
AXD_VTQ_API int vtq128_encode_q8_0(int device, int type, const uint8_t* q8_host, int64_t n_blocks,
                                   uint8_t* out_host, double* out_sqnr_db);
AXD_VTQ_API int vtq128_encode_f32_ldlq(int device, int type, const float* f32_host, int m_rows, int k_cols,
                                       const float* hess_host, float ridge_rel,
                                       uint8_t* out_host, double* out_sqnr_db);
}
