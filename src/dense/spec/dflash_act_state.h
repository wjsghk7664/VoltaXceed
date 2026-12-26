#pragma once

#include <cstdint>

#include "core/ggml_types.h"
#include "quant/fitq.h"
#include "quant/vtq.h"

namespace axd::spec {

enum class DFlashActF16Kind : uint8_t {
  None = 0,
  RawF16,      // Unrotated FP16 activation (F16 / NVFP4 / MXFP4 / MXFP8)
  FitqRot128,  // BS=128 FWHT-rotated FP16 activation (Volta FITQ WMMA)
  VtqRot64,    // 2x64 Quadpair-rotated FP16 activation (VTQ TC / M=1 legacy QP)
};

enum class DFlashActXqKind : uint8_t {
  None = 0,
  Fitq,        // BS=128 FWHT-rotated INT8 activation (FITQ)
  VtqQp,       // 2x64 Quadpair INT8 activation (legacy VTQ IMMA / DP4A)
  VtqAdaPair,  // 2x64 AdaPair-S8 symmetric INT8 activation (Ada sm_89)
};

struct DFlashSharedActState {
  DFlashActF16Kind f16 = DFlashActF16Kind::None;
  DFlashActXqKind xq = DFlashActXqKind::None;
  bool xq_fitq = false;
};

struct DFlashActPrepPlan {
  bool run_quant_act = false;
  bool quant_vtq_r64 = false;
  bool quant_allow_adapair = false;
  bool run_cast_raw_f16 = false;
};

inline constexpr bool df_type_is_fitq(uint32_t t) {
  return vx::quant::fitq::is_fitq(static_cast<int>(t));
}

inline constexpr bool df_type_is_vtq(uint32_t t) {
  return vx::quant::vtq::is_vtq(static_cast<int>(t));
}

inline constexpr bool df_type_is_trellis128(uint32_t t) {
  return df_type_is_fitq(t) || df_type_is_vtq(t);
}

inline constexpr bool df_type_needs_raw_f16(uint32_t t) {
  return (t == static_cast<uint32_t>(vx::GgmlType::F16)) ||
         (t == static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4)) ||
         (t == static_cast<uint32_t>(vx::GgmlType::MXFP4)) ||
         (t == static_cast<uint32_t>(vx::GgmlType::MXFP8));
}

// Computes the minimal activation conversion required before running a linear projection of
// `weight_type` from a shared FP32 buffer `d_in`, updating `st` to reflect the resulting
// `d_x_rot_f16` representation and `d_xq` validity (including AdaPair-S8 vs legacy VTQ-QP).
inline DFlashActPrepPlan plan_dflash_shared_act(uint32_t weight_type,
                                                bool use_wmma_fp16,
                                                bool fitq_uses_wmma,
                                                bool has_d_xq,
                                                DFlashSharedActState& st,
                                                bool allow_adapair = false,
                                                int M = 16) {
  DFlashActPrepPlan plan;
  if (df_type_is_trellis128(weight_type)) {
    const bool is_vtq = df_type_is_vtq(weight_type);
    const bool vtq_uses_xq = is_vtq && !fitq_uses_wmma && has_d_xq &&
                             (allow_adapair || M >= 2 || !use_wmma_fp16);
    const DFlashActF16Kind want_f16 =
        use_wmma_fp16
            ? (is_vtq ? (vtq_uses_xq ? DFlashActF16Kind::None : DFlashActF16Kind::VtqRot64)
                      : (fitq_uses_wmma ? DFlashActF16Kind::FitqRot128 : DFlashActF16Kind::None))
            : DFlashActF16Kind::None;
    const DFlashActXqKind want_xq =
        (!fitq_uses_wmma && has_d_xq)
            ? (is_vtq ? (vtq_uses_xq ? (allow_adapair ? DFlashActXqKind::VtqAdaPair : DFlashActXqKind::VtqQp)
                                     : DFlashActXqKind::None)
                      : DFlashActXqKind::Fitq)
            : DFlashActXqKind::None;
    if ((want_f16 != DFlashActF16Kind::None && st.f16 != want_f16) ||
        (want_xq != DFlashActXqKind::None && st.xq != want_xq)) {
      plan.run_quant_act = true;
      plan.quant_vtq_r64 = is_vtq;
      plan.quant_allow_adapair = allow_adapair;
      if (want_f16 != DFlashActF16Kind::None) st.f16 = want_f16;
      if (want_xq != DFlashActXqKind::None) {
        st.xq = want_xq;
        st.xq_fitq = (st.xq == DFlashActXqKind::Fitq);
      }
    }
    return plan;
  }
  if (df_type_needs_raw_f16(weight_type) && use_wmma_fp16) {
    if (st.f16 != DFlashActF16Kind::RawF16) {
      plan.run_cast_raw_f16 = true;
      st.f16 = DFlashActF16Kind::RawF16;
    }
  }
  return plan;
}

}  // namespace axd::spec
