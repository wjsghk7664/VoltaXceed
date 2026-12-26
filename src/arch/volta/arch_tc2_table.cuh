#pragma once
// VoltaXceed sm_70 static Q6_K TC2 shape-class winner table (unsharded + TP-4 sharded).

namespace vx::arch::volta_tc2 {

inline bool tc2_static_winner(int type, int K, int M, int T,
                              int cc_major, int cc_minor,
                              bool out_r2_on, bool force_tc2) {
  (void)type;
  if (!(cc_major == 7 && cc_minor == 0) && !force_tc2) return false;
  if (K == 6144 && M == 2560) return T >= 4 || (T == 2 && out_r2_on);  // ssm_out / attn_output
  if (K == 1536 && M == 2560) return T >= 4;  // TP-4 ssm_out / attn_output
  if (K != 2560) return false;
  if (M == 248320) return true;               // head, R2/4/8
  if (M == 62080) return T >= 4;              // TP-4 head: R4 tc2v3 (-231us), R8 tc2 (-213us)
  if (M == 10240 || M == 12288) return T >= 4; // qkv / attn_q
  if (M == 3072) return T >= 2;               // TP-4 attn_q: R2/4/8 tc2v3
  if (M == 2560) return T >= 4;               // TP-4 attn_qkv: R4/8 tc2v3
  if (M == 1536) return T >= 2;               // TP-4 attn_gate: R2/4 tc2v3 (R8 via tc2x)
  if (M == 6144) return T == 4;               // attn_gate; R8 loses
  if (M == 640 || M == 512) return T == 8;    // shared gate / attn_k
  return false;
}

inline bool tc2_static_use_v3(int R, int K, int M, bool out_r2_on) {
  const bool out_r2 = R == 2 && K == 6144 && M == 2560 && out_r2_on;
  const bool tp4_r2 = R == 2 && K == 2560 && (M == 3072 || M == 1536);
  const bool tp4_r8 = R >= 5 && R <= 8 && K == 2560 && (M == 3072 || M == 2560);
  return (R >= 3 && R <= 4) || out_r2 || tp4_r2 || tp4_r8;
}

}  // namespace vx::arch::volta_tc2
