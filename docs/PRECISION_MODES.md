# Precision Modes & Default-On Lossy Optimizations

VoltaXceed separates numerical precision into explicit runtime modes (`--mode default|reproducible|exact|lossless|fast`, or `VX_MODE`).

Every active lossy optimization is printed in the startup notice (`vx plan --notice`, `vx serve`, `vx chat`).

Every bundled lever in `--mode fast` remains individually toggleable via per-feature flags:

- `--no-relax`, `--relax`, `--relax-prose`, `--route-tau`, `--pf-far-topk`, `--pf-far-near`, `--pf-lastdead`, `--opt-in`, `--disable`

---

## 1. Mode Summary

| Mode | KV Cache Default | Greedy Speculative `relax` | Autotuning & Work-Stealing | Kernel Selection Gate |
|---|---|---|---|---|
| **`--mode default`** *(default)* | `f16` | **OFF** (`0.0 / 0.0`, 100% lossless from `v0.4.2`) | Enabled | `Precision::Exact` + quality-gated `Lossy` + `gpu-kcheck` compat fallback |
| **`--mode fast`** | `f16` | **ON** (`R=0.30, prose=0.10`, `--opt-in relax`) | Enabled | Bundles `pf_hi` + `pf_far` + `pf_lastdead` + `relax` on `default` |
| **`--mode reproducible`** | `f16` | **OFF** (rejected if requested) | Disabled (fixed R-bucket batch-invariant reduction) | Deterministic `Exact` / compat kernels (draft depth defaults to `0`) |
| **`--mode lossless`** | **`f32`** (enforced on Qwen4 & Mistral 5) | **OFF** (rejected if requested) | Disabled | Zero lossy kernels; `Precision::Exact` + lossless `gpu-kcheck` fallback |
| **`--mode exact`** | **`f32`** (enforced on Qwen4 & Mistral 5) | **OFF** (rejected if requested) | Disabled | **Only** `Precision::Exact` verified `KL <= 0.001` on `sm_70` (`Unverified` needs `--verify`) |

- **`--mode default` Notes**: Opt into relaxed greedy acceptance via `--mode fast` or `--relax`. All active model/kernel approximations are reported in `/v1/status` (`backend.lossy`).
- **`--mode fast` Overrides**: Every lever stays individually overridable (`--no-relax`, `--relax`, `--disable pf_far`, `--pf-far-topk 0`, `--pf-lastdead 0`, `--route-tau F`).
- **`--mode lossless` Coverage**: Zero lossy kernels or features; allows `Precision::Exact` plus lossless `gpu-kcheck` fallback (`VTQ_T2..T5`, `FITQ_T2..T5`, `F16`, `BF16`, etc.).

---

## 2. Details of `--mode default` Lossy Entries

All default-on approximations below were measured against the CPU FP32 reference on Volta `sm_70`.

Measurements use the historical pre-release 28-segment internal evaluation corpus (~6,400 positions), compared against the `--mode exact` gate of `KL <= 0.001`:

- **Runtime Kernel Approximations**:
  - **`FP16` KV cache**: `KL = 0.00678`.
  - **`pf_hi` 1-pass FP16 Tensor-Core S4 prefill** (`KL = 0.00987`, `fp16-KV clean 0.02612 vs 0.02784`):
    - Default-ON in `--mode default` starting in `v0.4.4`, unlocking full-speed Volta dense + routed MoE cuBLAS Tensor Core prefill for `VTQ`/`FITQ` and standard `llama.cpp` GGUFs.
    - Disable via `--disable pf_hi`, `VX_PF_HILO=1`, or `VX_PF_HI=0`.
    - Automatically OFF in `--mode exact`, `--mode lossless`, `--mode reproducible`, and `--check-invariance`.
  - **`pf_gdn_gch`**: Chunked FP16-state GDN prefill recurrence with lossless FP32 overflow fallback (`KL = 0.01233`).
  - **`hc_q8`**: INT8 Hyper-Connection state mixing (`KL = 0.0266`).
  - **`h6_combine_u`**: Fused MoE combine + Hyper-Connection decoder (`KL = 0.00043..0.00067` across `R = 1..8`).
  - **`hc3` INT8-activation grouped MoE experts** (`IQ2_*` / `IQ3_*` / `NL3` / `FITQ`):
    - `KL = 0.0436` measured on `IQ3` (`FITQ` shares the `dp4a` path pending dedicated KL certification).
    - `VTQ_T2..T5` instead runs through `0-ULP` FP16 Direct-`HMMA.884` Tensor Core kernels.
    - `Q8_0` (`VX_HC3_Q8=1`) and `IQ4_XS`/`Q4_K` (`VX_HC3_IQ4_Q4K=1`) are OFF by default.
  - **`fitq-dense-dp4a`**: INT8 `dp4a` GEMV for `FITQ` dense weights in `Mode::Default` (pending dedicated KL certification).
    - Automatically switches to exact FP32 in `Mode::Reproducible`, `Mode::Exact`, batch-invariant runs, and `vx gpu-kcheck` FP32 checks.

- **Offloading-Only Pruning (Automatically OFF When All Experts Fit in VRAM)**:
  - **`q2_r7`**: Cold-expert window tail-skip when offloading (`fv < 0.98`, `KL = 0.0556`).
  - **`cpu-act-q8`**: Host AVX2 INT8 activations for `IQ`-family routed experts on `<= 20 GiB`, SSD-tier, or narrow-link (`<= 4.5 GB/s`) offloading (`KL = 0.0164`).
  - **`s3_tail_depth_r6`**: Tree-depth cold-miss pruning strictly on non-tier `13..20 GiB` cards with `0.15 <= fv < 0.38` (`KL = 0.0740`).
  - **`q2_live_r7`**: SSD demand-miss tail-skip (`KL = 0.0459`).

- **Short-Prefill `CertainChain` Routing & Terminal-Layer Dead-Row Skip (`VX_PF_LASTDEAD=1`)**:
  - **Short-prefill `CertainChain` routing**: Active only in non-reproducible `--mode default` (bypassed in `reproducible`/`exact` whenever S4 is available).
    - Non-SSD RAM offload auto-calibrates in `32..256` (override via `VX_PF_SHORT_MAX`).
    - SSD-tier defaults to `32`; all-VRAM `TP+EP`/`Hybrid` uses `VX_PF_TPEP_SHORT_MAX` (default `256`).
  - **`VX_PF_LASTDEAD=1`**: Skips MoE/FFN computation on unused non-logit rows of the terminal prefill layer while keeping all KV caches and final-token logits intact.
    - Default ON in `default`/`fast` mode; override via `--pf-lastdead 0` or `VX_PF_LASTDEAD=0`.
    - Automatically OFF in `exact`/`lossless`/`reproducible`, multi-stage non-terminal PP stages, or `DFlash2`/MTP tap consumers.

- **Dynamic VRAM Budget Planner (`VX_AUTO_VRAM_PLAN=1`, Default ON in `--mode default`)**:
  - **Tier 0 Surplus GPUs**: When the full model + FP16 KV cache fit in VRAM, `VX_AUTO_VRAM_PLAN=1` applies **Rung 0** (FP16 KV untouched, zero dense/`lm_head` requantization).
  - **VRAM-Squeezed GPUs (`--mode default`)**: Automatically steps through **Rung 1–5** to preserve S3 routed-expert headroom and reports every active lever in the startup notice:
    - Lossless levers run first: `host_emb`/`host_cb`/`Q4` drafter, `64K` draft vocab, and 1-buffer S4 prefill workspace.
    - Lossy levers activate only if needed to avoid VRAM starvation: `Int8`/`Q4` KV cache (Rung 3–4) and `Q5_K`/`Q4_K`/`Q6_K` dense/`lm_head` requantization (Rung 5).
  - **Explicit Controls**:
    - `VX_AUTO_VRAM_PLAN=lossless`: Restricts auto-planning to lossless levers only (never auto-selects `Int8`/`Q4` KV or dense/head requantization).
    - `VX_AUTO_VRAM_PLAN=0`: Disables the auto VRAM planner completely.
    - Individual rung blocks: Pass `--disable kv_int8`, `--disable kv_q4`, `--disable dense_rq`, `--disable head_rq`, or explicit `--kv f16`.
    - `--mode exact`, `--mode lossless`, and `--mode reproducible` **always** stay at Tier 0 (zero auto KV compression or requantization).

---

## 3. Speculative Verification: Strict Lossless vs Relaxed Greedy

- **Strict Lossless Verification**:
  - Default in `v0.4.2` `--mode default`, and always enforced under `--no-relax`, `--mode exact`, `--mode lossless`, `--mode reproducible`, and `temperature > 0`.
  - Also enforced for `tools` requests (unless explicitly overridden) and grammar-constrained output (`json_schema`, `json_object`, GBNF, or forced `tool_choice`).
  - Only tokens matching the target model's exact argmax (or exact rejection-sampling distribution for `temperature > 0`) are accepted.

- **Relaxed Greedy Acceptance (`--mode fast` or `--relax 0.30`, `prose=0.10`, Adaptive by Default via `VX_ADAPTIVE_RELAX=1`)**:
  - **Opt-in from `v0.4.2`**: Activated via `--mode fast`, `--opt-in relax`, or explicit `--relax R` (unshaped greedy `temperature = 0` only).
    - `--mode default` keeps `relax_r = 0.0, relax_r_prose = 0.0`, so speculative acceptance is 100% lossless by default.
  - **Adaptive per-request control (`VX_ADAPTIVE_RELAX=1`, default ON when relax is enabled)**:
    - Dynamically tightens or bypasses relaxed acceptance: `0.0` at `>= 0.76` exact-hit ratio, linear tightening over `[0.68, 0.76)`.
    - Applies downstream backoff when `>= 4` post-relax windows show `>= 0.68 / 0.85` zero-accept collapse.
    - Runs an 8-window periodic probe for domain shifts while guaranteeing `eff_relax_r` is **never looser than `base_r`**.
    - Eliminates static-relax slowdowns on structured domains while preserving relax gains on prose/free JSON (`VX_ADAPTIVE_RELAX=0` restores static `base_r`).
  - **Not strictly lossless**: Accepts a draft token when the target model assigns it high probability within the effective threshold.
  - **How to opt out (when `--mode fast` or `--relax` is active)**: Pass `--no-relax`, `--relax 0`, `--disable relax`, set `VX_DEFAULT_RELAX=0`, or pass `"vx_relax": 0` per HTTP request.

### Concurrent Speculative Depth Rules

- **`TP+EP` Full-VRAM Sequential 1-Layer MTP**:
  - Caps `2..4` active decoders to `<= 3` draft nodes and `>= 5` to `<= 1`.
  - Standalone `DFlash2-B16` auto-scales fair-share draft depth (`VX_TPEP_FAIR_M2` / `VX_TPEP_FAIR_M4`) and supports 64-slot Dual-GPU sharding via `VX_DFLASH2_DEVICE2`.
- **Non-`TP+EP` Single-Lane (`residency >= 0.45`)**:
  - Caps `3..4` decoders to `<= 1` and `>= 5` to `0` by default.
  - `VX_SERVE_MULTI_SPEC=1` unlocks `<= 1` for `5..8` when non-tier `residency >= 0.80`.
- **2-Lane `PP` Offloading (`residency < 0.999`)**:
  - Caps `>= 3` decoders per lane (`>= 5` total) to `0` by default.
  - `VX_SERVE_MULTI_SPEC=1` unlocks `<= 1` for `3..4` per lane when `residency >= 0.80` and `rows >= 8`.
  - Low-residency offloading (`residency < 0.45`) stays at `0` for `>= 3` decoders.

---

## 4. Opt-In Lossy Features (`OFF` by Default Unless Auto-Selected on VRAM-Squeezed `--mode default`, Rejected in `exact`/`lossless`/`reproducible`)

- **`--opt-in kv_k16v8` / `--opt-in kv_int8` / `--opt-in kv_k8v4` / `--opt-in kv_q4`** (with explicit `--kv k16v8|i8|k8v4|q4`):
  - Enables 7-mode runtime KV compression (`q4` uses pure `sm_70`-safe Hadamard NVFP4 + default-on TurboQuant 1-bit QJL K-cache sidecar `VX_KV_QJL=1`).
  - Explicit manual `--kv` compression requires `--mode default` + matching `--opt-in`.
  - On VRAM-squeezed `--mode default` GPUs, `VX_AUTO_VRAM_PLAN=1` may auto-step to `i8`/`q4` at Rung 3–4.
    - Block auto-stepping via `VX_AUTO_VRAM_PLAN=lossless` / `0`, `--kv f16`, or `--disable kv_int8` / `--disable kv_q4`.
  - *Note*: `mistral5` supports `--kv f16|f32|auto` only; `k32`, `k16v8`, `i8`, `k8v4`, and `q4` are rejected explicitly.
- **`--opt-in kv_k32`** (with `--kv k32`): FP32 K + FP16 V KV cache.
- **`--opt-in gdn-fp16`**: IEEE FP16 GDN recurrent state compression (`VX_GDN_STATE_FP16=1` requires `--opt-in gdn-fp16`).
- **`--opt-in hobbit`**: Mixed-precision `Q4_0` shadow expert offloading for cold routed experts on high-bit (`> 5 bpw`) models.
- **`VX_FITQ_CPU_I8=1`**: Opt-in AVX2 INT8 activation CPU expert lane for `FITQ`/`VTQ` offload (`0` default uses exact FP32 activations).
- **`VX_DENSE_RQ=<fmt>` / `VX_HEAD_RQ=<fmt>`**:
  - Manual opt-in load-time dense projection / `lm_head` requantization (`q4_k`, `q5_k`, `q6_k`, etc.; requires `--mode default`, rejected in `exact`/`lossless`/`reproducible`).
  - On VRAM-squeezed `--mode default` GPUs, `VX_AUTO_VRAM_PLAN=1` may auto-step to Rung 5 requantization.
    - Block auto-stepping via `VX_AUTO_VRAM_PLAN=lossless` / `0` or `--disable dense_rq` / `--disable head_rq`.
- **`--opt-in tail-vram`**: Allow tail-skip on VRAM-resident experts.
- **`--opt-in pf_hi`**:
  - S4 prefill `pf_hi` is Default-ON in `--mode default` starting in `v0.4.4`.
  - Explicit `--opt-in pf_hi` enables 1-pass FP16 Tensor-Core GEMM for `R = 17..63` batched dense decode verification (`VX_DENSE_R_GEMM=1`), or re-enables S4 `pf_hi` if `VX_PF_HI_DEFAULT=0`.
  - Bypassed automatically in `--mode exact`, `--mode lossless`, `--mode reproducible`, `--check-invariance`, or `--disable pf_hi`.
- **`--opt-in relax`**: Lifts the `0.30` floor for aggressive `--relax` / `"vx_relax"` thresholds.
- **`--route-tau <T>` / `VX_ROUTE_TAU=<T>`** (feature `route-tau`):
  - Dynamic MoE routing gate threshold (`w_k < tau * sum(w)`, always preserving the highest-weight slot with no renormalisation) across both S3 decode and S4 prefill.
- **`--pf-far-topk <K>` / `--pf-far-near <N>`** (feature `pf_far`):
  - Far-context prefill MoE top-k pruning outside the protected near-tail window (`auto-enabled` in `--mode fast`; `--pf-far-topk 0` disables).

---

## 5. `--mode exact` Certified Kernel Coverage (`KL <= 0.001` on `sm_70`)

- **`gemv` (10 formats)**: `Q6_K`, `BF16`, `F32`, `Q2_0`, `IQ3_S`, `IQ4_XS`, `Q4_K`, `Q5_K`, `Q8_0`, `IQ4_NL`
- **`pf_gemm_hilo` (14 GGUF + `NL3_32`/`NL3_8` + 3 `_L4` formats)**: `F32`, `BF16`, `Q8_0`, `IQ4_NL`, `Q2_0`, `IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`
- **`expert_gate_up` (9 formats)**: `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `Q8_0`, `NL3_32`, `NL3_8`
- **`expert_down` (3 formats)**: `IQ4_NL`, `Q2_0`, `Q8_0`
- **`AVX2` host CPU offload**: `s3_cpu_gu` (9 formats) / `s3_cpu_down` (3 formats)
- **`qwen4exp` `Precision::Unverified` Formats**:
  - Includes `VTQ_T2..T5` and `FITQ_T2..T5` pending end-to-end `--mode exact` KL certification.
  - Require `--verify` in `--mode exact`, or run out of the box in `--mode default` / `--mode reproducible` after passing `vx gpu-kcheck`.
- **Mistral 5 (`mistral5`) Mode Summary**:
  - **KV Modes**: `--kv` supports `f16|f32|auto` only (other KV compression modes are rejected).
  - **`--mode exact`**: Runs directly on `VTQ_T2..T5` without `--verify` (`graph=off`, FP32 router, `f32` KV, `bit_diffs = 0` across all 3 `vx gpu-kcheck --mode exact` gates).
  - **`--mode reproducible`**: Runs `graph=on` (when all-VRAM resident) + FP32 router + deterministic `LL8` collectives (`bit_diffs = 0`, `C=4` batch-invariant).
  - **`--mode default`**: Enables `f16` KV, `LL128_BF16` (on verified 4-GPU NVLink2 cliques), FP16 router, `VX_M5_DYN_CACHE=1`, multi-slot `VX_M5_FUSED_MTP=1`, and `VX_ADAPTIVE_RELAX=1`.

### Public Reproducible `--mode exact` Certification Criteria (`qwen4exp`)

Older pre-release verdicts in `src/kern/registry.cpp` citing `"28-segment evaluation (6,392 positions)"` remain as historical records from an internal corpus not bundled in the repository.

**All new and contributor-submitted `Precision::Exact` certifications use the committed, `SHA256SUMS.txt`-verified public prompt suites in `benchmarks/prompts/`** (see `src/kern/registry.h`):

1. **Teacher-forced KL gate (`<= 0.001`)**:
   - Measure `vx run --mode exact --verify --kl-ref ... --kl-dump ...` against `vx ref` (CPU FP32 reference) with equal `--gen 32` passed to both.
   - `Qwen4-35B-A3B` suite: `benchmarks/prompts/qwen4_35b/bench12/p00..p11.tok` + `calib4/p00..p03.tok`.
   - `Qwen3.8-Flash-Next` suite: 12-prompt suite + 4-domain suite `{prose_en_c26,prose_ko_c52,code_en_c00,struct_en_c61}.tok` in `benchmarks/prompts/qwen38_flash_next/`.
2. **4-prompt greedy match**:
   - `100%` identical generated token IDs (`32/32 × 4 = 128/128`) and argmax agreement across the 4 check prompts (isolated routing top-k tie-flips are noted, not drift).
3. **Bitwise batch invariance (`R = 1..8`)**:
   - `0` bit differences across all `27` solo-vs-batch comparisons via `vx run --mode exact --verify --max-requests 8 --max-rows 8 --check-invariance`.
4. **Explicit provenance**:
   - Name the exact committed public prompt set(s) in `Verdict::check_set`.
   - Record hardware/build details (`GPU model`, CUDA version, `-DVX_WERROR=ON`, commit SHA, and any expert misses or CPU paths exercised) in `Verdict::source` and the PR description.

```bash
# Example public Exact certification command (pass matching --gen 32 to both vx ref and vx run)
for p in benchmarks/prompts/qwen4_35b/calib4/p0{0,1,2,3}.tok; do
  ./build-volta/vx ref "$MODEL" --tokens-file "$p" --gen 32 \
    --logits-out "/tmp/ref_$(basename "$p" .tok).f32"
done

CALIB_PROMPTS="benchmarks/prompts/qwen4_35b/calib4/p00.tok"
CALIB_PROMPTS+=",benchmarks/prompts/qwen4_35b/calib4/p01.tok"
CALIB_PROMPTS+=",benchmarks/prompts/qwen4_35b/calib4/p02.tok"
CALIB_PROMPTS+=",benchmarks/prompts/qwen4_35b/calib4/p03.tok"

./build-volta/vx run "$MODEL" \
  --prompts "$CALIB_PROMPTS" \
  --gen 32 --mode exact --verify --max-requests 8 --max-rows 8 \
  --kl-ref /tmp/ref_p00.f32,/tmp/ref_p01.f32,/tmp/ref_p02.f32,/tmp/ref_p03.f32 \
  --kl-dump /tmp/exact_calib4.tsv --check-invariance
```
