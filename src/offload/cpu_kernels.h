#pragma once
// 4b CPU worker kernels (S3): one 64-neuron chunk of a routed expert, straight from the GGUF blocks or from the CPU
// 4-bit odd code (R4), with fp32 activations.
//
// Why fp32 activations: the CPU lane must pass per-path reference verification (mean TF KL <= 0.001 and greedy match).
// Int8-activation kernels quantize x (relative RMS 1.2-3 %), making them a lossy opt-in candidate rather than exact.
// Here the weights are decoded into exact fp32 values (every d * f(s) * V product is exact in fp32), so the weights
// fed to the FMAs match src/quant/dequant.cpp (= ggml) and the GPU deq32 path bit-for-bit; only summation order differs.
// Batch invariance: every activation row uses independent accumulators and an identical instruction sequence regardless
// of T, so a row's result never depends on companion rows in the call.
//
// A chunk = neurons [n0, n0 + nn) of the expert (nn = 64 by default):
//   gate/up: rows n0 .. n0+nn of gate and up (ncols = d_model)        -> h[t][n] = silu(g) * u
//   down   : columns n0 .. n0+nn of every down row (nrows = d_model)   -> out[t][i] = sum_n down[i][n0 + n] * h[t][n]
// The expert result is the sum of its chunk partials in chunk order (the same order on CPU and GPU, offload/shared.h).
//
// Provenance: AVX2 grid decodes (sign-vector expansion, IQ3_S / IQ3_XXS / IQ2_S grid index assembly, IQ4_XS / IQ4_NL
// nibble lookup, Q2_0 unpack) and fp32 block accumulation share the layout of src/offload/e2cpu; grid tables come from
// ggml-common.h (src/quant/ggml_tables.h, MIT (c) 2023-2026 The ggml authors).
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace vx::offload::cpu {

enum class Isa : uint8_t { Scalar = 0, Avx2 = 1, Avx512 = 2, Neon = 3 };
inline constexpr bool is_x86_simd(Isa i) { return i == Isa::Avx2 || i == Isa::Avx512; }
inline constexpr bool is_simd(Isa i) { return i != Isa::Scalar; }
Isa select_isa();                 // cpuid at run time; VX_CPU_ISA=auto|avx512|avx2|neon|scalar forces one (tests)
const char* isa_name(Isa i);
bool arm64_has_sdot();            // ARM64 runtime DotProd (SDOT / vdotq_s32) capability (false on non-ARM64)
bool arm64_has_i8mm();            // ARM64 runtime Int8 Matrix Multiply (I8MM / vmmlaq_s32) capability (false on non-ARM64)

// Dedicated SIMD grid/block decoder query (ggml type ids). Gate/up: IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS,
// NL3_32/16/8 (+ R4 of the grid ones); down: IQ4_NL, Q2_0, Q8_0. On AVX2, chunk_gate_up and chunk_down also support
// all 30 GGUF formats via 32-element / 256-element block decode + AVX2 FMA accumulation.
bool fast_gu(uint32_t type);
bool fast_down(uint32_t type);

inline constexpr int kChunk = 64;     // neurons per chunk (64 = 2 IQ4_NL / Q8_0 blocks, 1 Q2_0 block of a down row)
inline constexpr int kMaxT = 8;       // activation rows per call

// ---- R4: lossless 4-bit odd-code re-encoding for CPU decode -------------------------------------------------------
// Lossless re-encoding of IQ3_S / IQ3_XXS / IQ2_S rows: per 256 values 128 code bytes (two nibbles, ggml Q4_K order)
// + a header (fp16 d bits + the source scale nibbles). Value = (d * f(s)) * V[n] exactly as ggml's dequant.
bool r4_supported(uint32_t type);
int r4_header_bytes(uint32_t type);   // 6 (one scale per 32) or 10 (one per 16)
// Re-encode `nrows` rows of `ncols` (multiple of 256). codes: nrows * ncols / 2 bytes, hdr: nrows * ncols / 256 * HB.
// Returns the number of values without a code (0 = lossless; non-zero indicates out-of-codebook values).
long r4_recode(uint32_t type, const uint8_t* rows, size_t row_bytes, int nrows, int ncols, uint8_t* codes, uint8_t* hdr);
// Exact fp32 decode of one R4 row (the load-time bit check compares it with quant::dequant_row).
void r4_decode_row(uint32_t type, const uint8_t* codes, const uint8_t* hdr, int ncols, float* y);

// ---- chunk kernels -------------------------------------------------------------------------------------------------
// Where a chunk's weights are. Raw: rows of the GGUF tensor. R4: codes / hdr planes of gate and up (down stays raw).
struct GuWeights {
  uint32_t type = 0;            // ggml type of gate and up
  const uint8_t* gate = nullptr;  // row n0 of gate (raw) / code row n0 (R4)
  const uint8_t* up = nullptr;
  size_t rb = 0;                // raw row bytes
  const uint8_t* gate_hdr = nullptr;  // R4 only: header row n0
  const uint8_t* up_hdr = nullptr;
  bool r4 = false;
  // NL3 (51-53, non-linear 3-bit gate / up format): rows live in 4-row groups (L4 layout) with no per-row address, so
  // store the matrix base pointers and first row index; gu_scalar decodes row row0 + n through quant::dequant_row_l4
  const uint8_t* gate_mat = nullptr;
  const uint8_t* up_mat = nullptr;
  int row0 = 0;
  // VTQ pre-swizzled [M=mat_rows x K=ncols] 8x128 Quadpair Super-Tile layout in S3 pinned RAM pool:
  bool qp = false;
  int mat_rows = 0;
};

// Accumulation. F64: the exact fp32 weight x fp32 activation products are summed in double and rounded to float once,
// as src/ref does (ref dot(): double sum, one float rounding). F32D: fp32 products and sums inside each 32-value block,
// the block sums widened and summed in double. F32: fp32 sums (fastest, matching the GPU kernel's error level). All
// three pass per-path reference verification, so they are exact grade and the lane's default is
// F32 (CpuLaneConfig); the functions' own default stays F64 for the host tests' reference comparisons.
enum class Accum : uint8_t { F64 = 0, F32 = 1, F32D = 2 };

// h[t * ldh + n] = silu(gate_n . x_t) * (up_n . x_t), n in [0, nn), t in [0, T). x row t at x + t * ldx (ncols floats).
void chunk_gate_up(Isa isa, const GuWeights& w, int nn, int ncols, const float* x, int ldx, int T, float* h, int ldh,
                   Accum acc = Accum::F64);
// out[t * ldo + i] = sum_{n < nn} down[i][n0 + n] * h[t * ldh + n], i in [0, nrows), kept in double (the expert result is
// the double sum of its chunk partials, rounded to float once). `down` points at the first block of column n0 in row 0,
// `rb` is the down row stride (bytes). nn must cover whole blocks.
void chunk_down(Isa isa, uint32_t type, const uint8_t* down, size_t rb, int nrows, int nn, const float* h, int ldh, int T,
                double* out, int ldo, Accum acc = Accum::F64, bool qp = false);

// Direct q8_1 stack-quantized activation entry points (uses ARM64 I8MM / SDOT on Grace/Spark/Graviton/Apple Silicon;
// forwards to Accum::F32 on non-ARM64). Also selectable inside chunk_gate_up / chunk_down via VX_ARM64_Q8=1.
void chunk_gate_up_q8(Isa isa, const GuWeights& w, int nn, int ncols, const float* x, int ldx, int T, float* h, int ldh);
void chunk_down_q8(Isa isa, uint32_t type, const uint8_t* down, size_t rb, int nrows, int nn, const float* h, int ldh, int T,
                   double* out, int ldo, bool qp = false);

// Byte offset of column n0 inside a down row of this format (whole blocks only), or -1.
long down_col_offset(uint32_t type, int n0);

// Software prefetch of the raw-block AVX2 kernels (F32 down rows, every gate/up row): gate/up `gu_rows` rows ahead
// (gate rows then up rows, one stream), down `down_rows` rows ahead (the chunk's column slice of each row). 0 = off.
// Timing only: the arithmetic is the same instruction sequence (bits unchanged). Process-wide, set before the lane starts.
void set_prefetch(int gu_rows, int down_rows);
// T = 1 fp32 gate/up (Accum::F32) through its own out-of-line function instead of the copy inlined into the AVX2 dispatcher
// (code generation only; bits unchanged). Process-wide, set before the lane starts (s3:gu_ni=1).
void set_gu_noinline(bool on);
// Down-projection group sparsity (lossy, opt-in): F32 AVX2 down skips each row's 32-neuron group when that row's max |h| < thr.
// Weight decode is shared and omitted only when every row skips; companions never change a row's arithmetic mask.
// 0 = off. Other ISA/accumulation paths do not apply this threshold. Process-wide, set before the lane starts.
void set_down_sparsity(float thr);

}  // namespace vx::offload::cpu
