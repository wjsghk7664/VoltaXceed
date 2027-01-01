# CUDAXceed v1.1.2 Release Notes — Hopper `sm_90a` `Qwen3-8B-Q8_0` Physical-Roofline Saturation (PR `#34`), FITQ 2.0 `plain8` Tensor Core Prefill (`#28`), Paged KV Admission Control & 6-Shard CI Hardening

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.1.2.ko.md">한국어</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.1.2.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.1.2.ja.md">日本語</a>
</p>

**CUDAXceed v1.1.2** consolidates the **Hopper `sm_90a` `Qwen3-8B-Q8_0` physical-roofline saturation** work (PR `#34`), resolves the **FITQ 2.0 `plain8` prefill ALU `dp4a` bottleneck** reported in `#28` by routing `R >= 65` onto strip-unpack FP16 cuBLAS Tensor Core GEMM with zero extra VRAM, hardens **Dense continuous batching and `OpenAIServer`** under high-concurrency long-context bursts, and prevents 16 GB GitHub runner OOM (`exit 137`) across 7-architecture CUDA 12.9 release/container builds.

---

## 1. Release Highlights

### 1.1 Hopper `sm_90a` `Qwen3-8B-Q8_0` Physical-Roofline Saturation (`1× H100 80GB SXM5`, PR `#34`)

- **Native Hopper `sm_90a` Kernels (`0 B` Spills, `kcheck 0 failure(s)`)**:
  - Integrated Q8S packed Hopper WGMMA (`hopper_q8s_sm90.cuh`), warp-specialized FA3 `D=128` (`WS3`, `583.9 TFLOPS = 91.7%` overlap ceiling), and `gemv_v2` (`2,683 GB/s = 87.5%` Atlas HBM3 Read bandwidth; `lm_head` `96.1%` saturation).
- **Verified `1× H100 80GB SXM5` `sparkdash` Benchmarks (`Qwen3-8B-Q8_0`, `FP16-KV`, `T=0.0`, Best-of-3)**:
  - **Single-Stream Decode (`C=1`)**: Pure-AR **`252.83–255.48 tok/s`**; lossless Suffix-Spec up to **`396.50 tok/s`** (`E[τ]=1.70`).
  - **Pure Prefill (`vx-prefill`)**: `4K` **`45,308.8 tok/s`** / `16K` **`34,941.7 tok/s`** / `32K` **`26,573.3 tok/s`**.
  - **Batched Serving (`structured_c16`, `C=128`)**: **`13,065.27 tok/s`** (`pure_dec 14,451.03 tok/s`).

### 1.2 FITQ 2.0 `plain8` Strip-Unpack FP16 cuBLAS Tensor Core Prefill (`#28`)

- **Root Cause & Fix (`src/dense/kern/gpu_fitq2.cu`)**:
  - Following `@freshminty00`'s CMP 170HX (`sm_80`) profiling report on `Muse-Glimmer-1.5-30B-FITQ2` (where `layers.39..51.self_attn.o_proj` uses `plain8` weights and previously stayed on the ALU `dp4a` GEMM during prefill), `launch_fitq2_plain8_linear` now routes `R >= 65` (`b_a8 == 128`, `sm_70..sm_120a`, `!exact_mode && !det_mode`, `fitq2_strip_prefill_enabled()`) onto `fitq2_unpack_plain8_strip_f16_kernel` + `dynamic_cublas().gemm_f16_tn_f32` (`launch_fitq2_plain8_strip_cublas_prefill`) with fused `inv_rot128` + `add_to_y` epilogue.
  - Reuses the existing shared `Fitq2StripSlab` (`0` extra VRAM), preserves exact `int8_t(u8 ^ 0x80)` conversion to FP16 (`0 ULP` weight unpack), and preserves deterministic `det_mode=true` fallback onto exact `dp4a`.
  - Added `M=16` (`dp4a`), `M=96/141` (`rot_out=128` with `add_to_y=false/true` and `rot_out=1`), and `M=141` (`det_mode=true`) regression coverage in `vx dense kcheck --fitq2`.

### 1.3 Dense Continuous-Batching & `OpenAIServer` High-Concurrency Hardening

- **Paged KV-Aware Admission Control (`src/dense/spec/batch_scheduler.{h,cpp}`, `tests/test_axd_host.cpp`)**:
  - Added `paged_kv_decode_reserve_blocks()` and `paged_kv_admission_allows()` inside `ContinuousBatchScheduler::admit_pending_jobs()` so incoming long-context bursts wait cleanly in `pending_jobs_` when active slots' remaining prompt + decode reserve would exceed available `(blocks_free + blocks_cached)` Paged KV blocks, avoiding mid-flight HTTP 503 KV preemptions while always admitting the head request when idle (`active_slots == 0`).
  - Added host unit test `test_paged_kv_admission_control()` in `tests/test_axd_host.cpp`.
- **High-Concurrency Burst Headroom (`src/dense/server/openai_server.cpp`)**:
  - Raised `kMaxConcurrentClients` from `128` to `512` and socket `::listen` backlog from `32` to `256` so 200+ concurrent streaming client bursts queue cleanly into `ContinuousBatchScheduler` instead of dropping connections at accept time.

### 1.4 6-Shard CUDA 12.9 CI & Container Build Reliability

- Expanded 7-architecture CUDA 12.9 CI compilation in `.github/workflows/docker-ghcr.yml` and `.github/workflows/release.yml` from 4 shards (`ninja -j 2`) to **6 shards (`ninja -j 1`, `-DVX_NVCC_THREADS=2`)** and updated `hopper_kernels.cu.o` LPT weight to `950` in `scripts/ci_cuda_shard.py` to prevent `exit 137` OOM kills on 16 GB GitHub runners.

---

## 2. Verified Build, Spill & Test Matrix

| Verification Target | Hardware / Toolchain | Verified Result |
| :--- | :--- | :--- |
| **Linux CUDA 12.9 (`70-real;90a-real`, `-DVX_WERROR=ON`)** | `epyc-server` GCC 13 + CUDA 12.9 | 0 warnings / 0 errors; **`39/39` CTest 100% PASS** (incl. new `test_paged_kv_admission_control` & `vx-export-fork-selftest`) |
| **`ptxas -v` Spill Audit (`gpu_fitq2.cu`)** | `sm_70` + `sm_90a` | `fitq2_unpack_plain8_strip_f16_kernel`: **`sm_70` `13 regs` / `0 B` spill**, **`sm_90a` `15 regs` / `0 B` spill**; `vx-audit-ptxas-spills` & `vx-kernel-stack-ratchet` PASS |
| **Live Volta `sm_70` FITQ 2.0 Verification** | Tesla V100-SXM2 16GB (`vx dense kcheck --fitq2`) | **`0 failure(s)`** — `plain8`: `M=1` `1.42e-04`, `M=16` `2.27e-04`, `M=141 det` `2.64e-04`, **`M=96/141 TC` `rel_l2` `1.79e-04`** (`rot`/`add`/`nr`), `argmax=95/95` |
| **PR `#34` Hopper `sm_90a` Roofline Gate** | `1× H100 80GB SXM5` + Codex `gpt-6.3-astra` (`-s read-only`) | Merged (`4f68fd6`) after Round 1→Round 2 **`# READY TO MERGE` (`P0=0 / P1=0`)** |
