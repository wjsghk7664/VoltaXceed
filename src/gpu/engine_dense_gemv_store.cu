// Separate No-RDC CUDA translation unit for dense GEMV v2 (EpStore + t16 + shared_gu_silu_q8 + FITQ/VTQ EpStore).
#include "gpu/engine_tu_tables.cuh"
#include "kern/dense_gemv.cuh"
#include "kern/dense_gemv_store_extras.cuh"

namespace vx::gpu {
void dense_gemv_store_init_device_tables() { copy_deq_device_tables_tu(); }
}  // namespace vx::gpu

namespace vx::kern::fitq_k {
int& fitq_disable_dense_dp4a_tls() {
  static thread_local int v = 0;
  return v;
}
}  // namespace vx::kern::fitq_k

namespace vx::kern::dense {

int& gemv2_disable_sm61_dp4a_tls() {
  static thread_local int v = 0;
  return v;
}

void launch_gemv2(int type, const GemvArgs& a, int T, cudaStream_t st) {
  launch_gemv2_ep_impl<EpStore>(type, a, T, EpStore{}, st);
}

void launch_gemv2_t16(int type, const GemvArgs& a, cudaStream_t st) {
  launch_gemv2_t16_ep_impl<EpStore>(type, a, EpStore{}, st);
}

void launch_gemv2_ep(int type, const GemvArgs& a, int T, const EpStore& ep, cudaStream_t st) {
  launch_gemv2_ep_impl<EpStore>(type, a, T, ep, st);
}

void launch_gemv2_t16_ep(int type, const GemvArgs& a, const EpStore& ep, cudaStream_t st) {
  launch_gemv2_t16_ep_impl<EpStore>(type, a, ep, st);
}

void launch_gemv2_q6k_ks4(const GemvArgs& a, const Shape& s, int R, cudaStream_t st) {
  switch (R) {
    case 1: gemv2_launch_t<T_Q6_K, 1, EpStore>(a, s, st); break;
    case 2: gemv2_launch_t<T_Q6_K, 2, EpStore>(a, s, st); break;
    default: gemv2_launch_t<T_Q6_K, 4, EpStore>(a, s, st); break;
  }
}

template <int F, int T>
static inline bool gemv2_launch_wide_direct_push_t(
    const GemvArgs& a, const Shape& s, cudaStream_t st, const EpDirectPushLL16& ep) {
  if (!s.wide) return false;
  const int dp4a = gemv2_sm61_dp4a_flag();
#define VX_WDP(RW, KS) \
  if (s.rw == RW && s.ks == KS) { gemv2_wide_kernel<F, T, RW, KS, EpDirectPushLL16><<<s.blocks, 256, 0, st>>>(a, ep, dp4a); return true; }
  VX_WDP(1, 1) VX_WDP(1, 2) VX_WDP(1, 4) VX_WDP(1, 8) VX_WDP(2, 1) VX_WDP(2, 2) VX_WDP(2, 4) VX_WDP(2, 8)
#undef VX_WDP
  return false;
}

bool try_launch_gemv2_direct_push_ll16(int type, const GemvArgs& a, int T, const EpDirectPushLL16& ep, cudaStream_t st) {
  if (T < 1 || T > 4 || ep.world < 2 || ep.world > 4 || a.nseg != 1) return false;
  if (type != T_Q8S && type != T_Q8_0) return false;
  if (type == T_Q8S && ((a.ncols & 255) != 0 || (a.seg[0].row_bytes & 15) != 0 ||
                        (reinterpret_cast<uintptr_t>(a.seg[0].w) & 15u) != 0))
    return false;
  if (type == T_Q8_0 && ((a.ncols & 31) != 0)) return false;
  if (type == T_Q8S) {
    const Shape s = gemv2_shape<T_Q8S>(a.ncols, a.total_rows, T);
    if (!s.wide) return false;
    if (T == 1) return gemv2_launch_wide_direct_push_t<T_Q8S, 1>(a, s, st, ep);
    if (T == 2) return gemv2_launch_wide_direct_push_t<T_Q8S, 2>(a, s, st, ep);
    return gemv2_launch_wide_direct_push_t<T_Q8S, 4>(a, s, st, ep);
  }
  const Shape s = gemv2_shape<T_Q8_0>(a.ncols, a.total_rows, T);
  if (!s.wide) return false;
  if (T == 1) return gemv2_launch_wide_direct_push_t<T_Q8_0, 1>(a, s, st, ep);
  if (T == 2) return gemv2_launch_wide_direct_push_t<T_Q8_0, 2>(a, s, st, ep);
  return gemv2_launch_wide_direct_push_t<T_Q8_0, 4>(a, s, st, ep);
}

}  // namespace vx::kern::dense
