# CUDAXceed v1.1.3 Release Notes — Multi-Architecture Specialized Quantization Roofline (`VXQ` / `ATXQ` / `TXQ` / `HXQ` / `XQ-KV v2` / `FITQ 2.0 MoE`) across Volta, Ampere & Hopper (`sm_70` / `sm_86` / `sm_90a`)

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.1.3.ko.md">한국어</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.1.3.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.1.3.ja.md">日本語</a>
</p>

**CUDAXceed v1.1.3** delivers a full two-phase, real-silicon physical-roofline optimization pass across CUDAXceed's dedicated quantization formats (**`VXQ`**, **`ATXQ`**, **`TXQ`**, **`HXQ WGMMA+TMA`**, **`XQ-KV v2`**, and **`FITQ 2.0 MoE & Dense`**), verified on **`Tesla V100-SXM2-16GB` (`sm_70`)**, **`RTX 3060 12GB` (`sm_86`)**, and **`H100 80GB HBM3` (`sm_90a`)** with `0 B` local spills across 6 architectures (`sm_70/75/80/86/89/90a`) and `0 failure(s)` across all synthetic and end-to-end lossless parity checks.

---

## 1. Release Highlights

### 1.1 Hopper `sm_90a` Dedicated Quantization Roofline (`1× H100 80GB HBM3`, `132 SMs`)

- **4-Stage TMA 2D+1D `HXQ WGMMA` (`src/arch/hopper/hxq_wgmma_sm90.cuh`)**:
  - Replaced `5.24M` serialized global `LDG` scale loads inside the K-loop (`70.3%` `stalled_long_scoreboard` on `ncu`) with 4-stage TMA 1D SMEM scale pipelines (`0` global `LDG`s and `0` branches in the consumer K-loop), raising Tensor Core active utilization `5.5×` (`6.75% → 37.22%`, up to `~680 TOPS` on GateUp).
  - Added 4-stage `128×256` 2× A-reuse super-kernel (`k_hxq_wgmma_s8_128x256_tma_sm90<OutSegT, CONST_B_SCALE>`) with `199 KiB` SMEM, `2:2` `I2F:exact22` promotion balance, compact `unroll 1` `OutSeg4` boundary epilogue, and a `CONST_B_SCALE=true` fast path for `TXQ` that skips K-loop `b_sc` TMA loads and `64` `FMUL`s per tile.
- **High-SM (`sm_cnt >= 80`) Occupancy & Crossover Tuning (`src/dense/kern/gpu_fitq_sm86.cuh`)**:
  - Raised `kFitqLmArgmaxMaxChunks` (`256 → 1024`) with a strided multi-pass `stage2` reduction, raised the Hopper 2-pass WGMMA crossover (`M >= 32 → M >= 128`, `VX_HXQ_HOPPER_MIN_M`), added 8-warp Split-K (`VXQ`/`ATXQ`) and 4× CTA occupancy (`TXQ` `GateUp`) for `M=1`, and set A/B-proven `M=33..64` L2-resident defaults (`VX_XQ_M64_TILE`: `mode=2` for `VXQ`/`ATXQ`, `mode=0` for `TXQ`).
- **Verified `1× H100 80GB HBM3` (`sm_90a`, `Qwen3-8B`, INT8 KV, `T=0.0`, `lossless=yes`)**:

| Format | Scenario | Baseline (Cycle 0) | v1.1.3 (Final) | Speedup / Delta |
| :--- | :--- | ---: | ---: | ---: |
| **`VXQ_T2`** (`2.43 bpw`) | `M=1` Decode (agg / pure) | `308.3 / 347.6 tok/s` (`TTFT 49.4 ms`) | **`381.2 / 408.5 tok/s`** (`TTFT 13.2 ms`) | **+23.6% / +17.5%** (`3.74×` TTFT) |
| **`VXQ_T2`** (`2.43 bpw`) | `~5K` Prefill TTFT | `783.6 ms` | **`208.3 ms`** (`~24.0K tok/s`) | **`3.76×`** |
| **`VXQ_T2`** (`2.43 bpw`) | `C=64` Decode (agg / pure) | `1,903.8 / 2,237.3 tok/s` | **`3,229.9 / 5,597.6 tok/s`** | **`2.50×` pure_dec** |
| **`ATXQ_T2`** (`2.43 bpw`) | `M=1` Decode (agg / pure) | `259.4 / 286.9 tok/s` (`TTFT 49.5 ms`) | **`353.0 / 374.1 tok/s`** (`TTFT 12.4 ms`) | **+36.1% / +30.4%** (`3.99×` TTFT) |
| **`ATXQ_T2`** (`2.43 bpw`) | `~5K` Prefill TTFT | `785.1 ms` | **`209.1 ms`** (`~23.9K tok/s`) | **`3.75×`** |
| **`ATXQ_T2`** (`2.43 bpw`) | `C=64` Decode (agg / pure) | `1,445.3 / 1,636.0 tok/s` | **`3,416.5 / 6,137.5 tok/s`** | **`3.75×` pure_dec** |
| **`TXQ_T2`** (`2.32 bpw`) | `M=1` Decode (agg / pure) | `241.8 / 267.2 tok/s` (`TTFT 49.5 ms`) | **`297.4 / 312.8 tok/s`** (`TTFT 13.3 ms`) | **+23.0% / +17.1%** (`3.72×` TTFT) |
| **`TXQ_T2`** (`2.32 bpw`) | `~5K` Prefill TTFT | `791.8 ms` | **`216.1 ms`** (`~23.1K tok/s`) | **`3.66×`** |
| **`TXQ_T2`** (`2.32 bpw`) | `C=64` Decode (agg / pure) | `977.6 / 1,054.3 tok/s` | **`3,262.3 / 5,893.3 tok/s`** | **`5.59×` pure_dec** |

### 1.2 `XQ-KV v2` Batched Tensor-Core Prefill & Deterministic Multi-CTA Means (`gpu_xq_kv_v2.cuh`, `hybrid_engine.cu`, `tp2_engine.cu`)

- Added 8-CTA/head × 16-M-stripe deterministic FP32 `k_xq_kv2_compute_head_means_fast` / `_batch_fast` (wired in both `hybrid_engine.cu` and `tp2_engine.cu`), Stage-0 multi-sequence causal Tensor-Core batched prefill, CUDA Graph `xq_kv` length-bucket hashing, Short-KV under-occupancy guard, and a fused 1-launch batched decompress + `k_flash_batch_prefill_m16n8k16_d128_sm86` path (`n_seqs >= 4`, `max_seq_toks < 512`, `D=128`, non-sliding on `sm_80+`), cutting `C=64` launch storms from `7,056` launches (`31.3 ms`) to `72` launches (`1.34 ms`, **`23.3×`**).
- **Verified `XQ-KV v2` (`Qwen3-8B VXQ_T2 + --kv-xq3`, `T=0.0`, `lossless=yes`)**:
  - **H100 (`sm_90a`)**: `C=64` Decode `1,116.3 / 1,223.5 →` **`2,945.9 / 4,955.0 tok/s` (`4.05×` pure_dec)**; `C=16 ~2.5K` Batched PF `wall 6,436.5 / TTFT 362.7 ms →` **`1,579.9 / 79.2 ms` (`4.07× / 4.58×`)**; `C=4 ~5K` Batched PF `wall 3,465.2 / TTFT 751.3 ms →` **`919.1 / 172.1 ms` (`3.77× / 4.37×`)**.
  - **V100 (`sm_70`, 160W cap)**: `C=16 ctx=4096` KO `635.27 →` **`774.36 tok/s` (+21.9%, `pure_dec 957.84`)**, EN `746.41 →` **`831.48 tok/s` (+11.4%, `pure_dec 975.19`)**; `C=16 ~2.5K` Batched PF `agg 13.96 / TTFT 4,335 ms →` **`63.24 tok/s` (+353%) / `828.3 ms` (`5.23×`)**; `C=4 ~5.1K` Batched PF `agg 5.87 / TTFT 10,131 ms →` **`28.56 tok/s` (+386%) / `1,821.2 ms` (`5.56×`)**.
  - **RTX 3060 (`sm_86`)**: `C=16 ctx=4096` EN `458.17 →` **`628.83 / 750.48 tok/s` (+37.2%)**.

### 1.3 `FITQ 2.0 MoE & Dense` Multi-Arch Roofline (`gpu_fitq2_moe.cu`, `gpu_fitq2.cu`, `ds41`/`qwen4`)

- Added `M=1` 2-stage register-prefetched double buffering + Gate↔Up ping-pong + Split-K occupancy, `sm_75`/`sm_80+` 2-stage `cp.async` XOR-swizzled IMMA, Volta `sm_70` `HMMA.884` Grouped MoE (`G_MAX=16`), `32 MiB` L2-Strip 2-pass prefill (`M >= 128`), Hopper `sm_90a` 3-WG `128×256` TMA+WGMMA (`M >= 128`), `M=4..32` 4-warp Split-K (`k_fitq2_packed_a8_imma_splitk16`), sparse `M=16` MoE grouped gating (`VX_FITQ2_MOE_GRP_MIN_AVG=2`), tight `gu_grid_y`/`dn_grid_y` CTA caps (eliminating 88–97% empty CTAs at `M=256`), shared Block-128 A8 quantization across paired/tripled projections in `ds41` and `qwen4`, Turing `sm_75` IMMA & Ada `sm_89` Block-128 FP8 prefill in `gpu_fitq2.cu`.
- **Verified `VX_FITQ2_MOE_BENCH=1` (`0 failure(s)` across all 3 GPUs)**:
  - **H100 (`sm_90a`, `132 SMs`)**: `MoE Qwen4-35B-A3B` `M=16` `0.274 →` **`0.216 ms` (`667.4 GB/s`, +26.9%)**, `M=256` `0.390 →` **`0.325 ms` (`546.5 GB/s`, `39.6 TOPS`, +20.0%)**; `Dense 4096×4096 fq3` `M=1 / 16 / 256` **`0.018 / 0.021 (3.19×) / 0.055 ms (156.2 TOPS, 1.78×)`**; `fq4` **`0.018 / 0.019 (3.05×) / 0.056 ms (153.0 TOPS, 1.77×)`**.
  - **V100 (`sm_70`, 160W cap)**: `MoE` `M=1` `0.120 →` **`0.090 ms` (+33.8%)**, `M=16` `1.066 →` **`0.849 ms` (+25.5%)**, `M=256` `2.275 →` **`1.239 ms` (`10.40 TOPS`, +83.7%)**; `Dense fq3` `M=256` `15.5 →` **`20.28 TOPS` (+30.8%)**.
  - **RTX 3060 (`sm_86`)**: `MoE` `M=1` `0.293 →` **`0.173–0.198 ms` (+48–69%)**, `M=16` `1.661 →` **`0.932 ms` (+78.4%)**, `M=256` `2.250 →` **`1.432 ms` (+57.1%)**; `Dense fq3` `M=1` `0.142 →` **`0.050 ms` (`2.83×`)**, `M=256` `8.55 →` **`19.93 TOPS` (`2.33×`)**; `fq4` `M=256` `7.89 →` **`19.71 TOPS` (`2.50×`)**.

### 1.4 `XQ v4.0` (`VXQ` / `ATXQ` / `TXQ`) Volta & Ampere Upgrades (`gpu_xq_v22.cuh`, `ada_*.cuh`, `turingq_imma4_sm75.cuh`)

- Added 2-stage `cp.async` (`sm_80+`) for `VXQ` (eliminating `sm_75` 4 B spill), Volta `sm_70` `ATXQ` `M=2..47` `HMMA.884` wiring, Ada FP8 `sm_90a` dead-spill removal (`56 B / 8 B`) with host fail-closed guards, and multi-GPU capture-safe `turingq_device_sm_count()`.
- **Verified `Qwen3-8B` (INT8 KV, `T=0.0`, `lossless=yes`)**:
  - **RTX 3060 (`sm_86`)**: `VXQ_T2` `C=16` `501.78 →` **`721.00 / 869.86 tok/s` (+43.7%)**, `~5K` PF `1,718.7 →` **`2,126.5 tok/s` (+23.7%)**; `ATXQ_T2` `C=16` `689.89 →` **`776.05 / 950.42 tok/s` (+12.5%)**; `TXQ_T2` `M=1` `78.99 →` **`84.57 tok/s` (+7.1%)**.
  - **V100 (`sm_70`, 160W cap)**: `ATXQ_T2` `C=16` `579.91 / 660.85 →` **`796.20 / 967.60 tok/s` (+37.3% / +46.4%)**; `VXQ_T2` `C=16` **`843.86 / 1,035.65 tok/s`**.

---

## 2. Verified Build, Spill, Self-Audit & Cross-Platform Gate Matrix

| Verification Target | Hardware / Toolchain | Verified Result |
| :--- | :--- | :--- |
| **4-Domain Line-by-Line Self-Audit** | All 17 modified code files (`+9,287 / -865` lines) | Fixed 1 P0 (`k_hxq_wgmma_fp8_sm90` undeclared stride), 3 P1 (`axd_kcheck` Test 7e Path 0a coverage, `Fitq2ActScratch::ensure_mid_a8` device tracking, Hopper WGMMA pre-alloc & fallback error propagation), and 10 P2/P3 hardening items |
| **Codex PR Review Gate (`gpt-6.3-astra`)** | Read-only R1 (`max`) → R2 (`high`) on `origin/main..d1ae21b` | R1 caught 1 P1 (`k_hxq_wgmma_s8_sm90` non-TMA fallback padded scale stride); fixed in `d1ae21b` (`5/5` HXQ `sm_90a` kernels `0 B` spill) → R2 **`# READY TO MERGE` (`P0=0 / P1=0`)** |
| **Linux CUDA 12.9 (`70;90a`, `-DVX_WERROR=ON`)** | `epyc-server` GCC 13 + CUDA 12.9 | 0 warnings / 0 errors; **`39/39` CTest 100% PASS** (`vx-audit-ptxas-spills`, `vx-kernel-stack-ratchet`, `vx-export-fork-selftest` incl.) |
| **6-Arch `ptxas -v` & `cuobjdump` Spill Audit** | `sm_70 / 75 / 80 / 86 / 89 / 90a` | `gpu_fitq2_moe.cu` 6/6 archs **`0 bytes spill`**; all Phase 2 kernels **`LOCAL:0`** |
| **Live GPU Kernel Parity (`kcheck`)** | `H100 80GB` (`sm_90a`), `V100` (`sm_70`), `RTX 3060` (`sm_86`) | `vx gpu-kcheck --synthetic` + `vx dense kcheck` **`0 failure(s)`** on all 3 architectures |
| **Windows MSVC (`/W4 /WX`, `sm_86`)** | VS 2022 BuildTools + CUDA 12.9 | `vx.exe`, `axd-host-tests.exe` **ALL HOST TESTS PASS (`0 failures`)** |
