// vx_formats.hpp - GGUF block formats of the routed experts (Qwen3.8-Flash-Next IQ3_S / UD-IQ4_XS packs).
//
// Layouts follow ggml-common.h (ggml 3cf03257); Q2_0 (type 42) is the GSQ-RCO fork's:
//   { fp16 d; uint8 qs[16] } = 64 values in 18 bytes, value = (code - 1) * d, code j at byte j/4, bits 2*(j%4).
// The block size 64 is fixed by the tensor sizes in the pack headers (640*2560*512 values = 235929600 bytes).
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace vx::cpu {

enum class QType : uint32_t { Q8_0 = 8, IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ4_NL = 20, IQ3_S = 21, IQ2_S = 22, IQ4_XS = 23, Q2_0 = 42, NL3_32 = 51, NL3_16 = 52, NL3_8 = 53, NL4_32 = 56, NL4_16 = 57 };

struct QInfo {
    int blk;     // values per block
    int bytes;   // bytes per block
    const char* name;
};

constexpr QInfo qinfo(QType t) {
    switch (t) {
        case QType::Q8_0: return {32, 34, "Q8_0"};
        case QType::IQ2_XXS: return {256, 66, "IQ2_XXS"};
        case QType::IQ2_XS: return {256, 74, "IQ2_XS"};
        case QType::IQ3_XXS: return {256, 98, "IQ3_XXS"};
        case QType::IQ4_NL: return {32, 18, "IQ4_NL"};
        case QType::IQ3_S: return {256, 110, "IQ3_S"};
        case QType::IQ2_S: return {256, 82, "IQ2_S"};
        case QType::IQ4_XS: return {256, 136, "IQ4_XS"};
        case QType::Q2_0: return {64, 18, "Q2_0"};
        case QType::NL3_32: return {256, 102, "NL3_32"};
        case QType::NL3_16: return {256, 106, "NL3_16"};
        case QType::NL3_8: return {256, 114, "NL3_8"};
        case QType::NL4_32: return {256, 134, "NL4_32"};
        case QType::NL4_16: return {256, 138, "NL4_16"};
    }
    return {0, 0, "?"};
}

inline bool qtype_supported(uint32_t id) {
    switch (id) {
        case 8: case 16: case 17: case 18: case 20: case 21: case 22: case 23: case 42: case 51: case 52: case 53: case 56: case 57: return true;
        default: return false;
    }
}

constexpr size_t row_bytes(QType t, int ncols) { return size_t(ncols / qinfo(t).blk) * size_t(qinfo(t).bytes); }

// Activation encoding each weight format consumes (int8 values + float scale per block):
//   Q8_256 : one scale per 256 values (ggml Q8_K-like) for the 256-value superblock formats
//   Q8_32  : one scale per 32 values (ggml Q8_0) for IQ4_NL and Q8_0
//   Q8_64P : one scale per 64 values, values permuted to the Q2_0 kernel's unpack order, plus block sums
enum class ActKind { Q8_256, Q8_32, Q8_64P };

constexpr ActKind act_kind(QType t) {
    switch (t) {
        case QType::IQ4_NL: case QType::Q8_0: return ActKind::Q8_32;
        case QType::Q2_0: return ActKind::Q8_64P;
        default: return ActKind::Q8_256;
    }
}
constexpr int act_blk(ActKind k) { return k == ActKind::Q8_256 ? 256 : k == ActKind::Q8_32 ? 32 : 64; }

inline uint16_t rd16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline uint32_t rd32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint64_t rd64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }

// Portable fp16 -> fp32 (exact, subnormals included). The kernels use F16C; the reference uses this.
inline float fp16_to_f32(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    float v = e == 0 ? std::ldexp(float(m), -24) : e == 31 ? (m ? NAN : INFINITY) : std::ldexp(float(m | 1024), e - 25);
    return (h & 0x8000) ? -v : v;
}

}  // namespace vx::cpu
