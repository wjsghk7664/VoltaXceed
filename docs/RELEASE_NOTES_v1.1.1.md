# CUDAXceed v1.1.1 Release Notes — Hopper `sm_90a` Cycle 11b & `2× H200` Full-VRAM Cycle 2, `DeepSeek-V4.1` True Multi-Slot Continuous Batching, `XQ v4.0` / `XQ-KV v2` & Community PRs (`#21`, `#24`)

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.1.1.ko.md">한국어</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.1.1.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.1.1.ja.md">日本語</a>
</p>

**CUDAXceed v1.1.1** advances the Hopper `sm_90a` architecture pack through **1× H100 80GB SXM5 Cycle 11b** and **2× H200 141GB HBM3e NV18 100% Full-VRAM Cycle 2** roofline convergence, introduces **True Multi-Slot Continuous Batching (`M = B` Resident KV up to `16` Slots)** for `DeepSeek-V4.1-Flash` (`ds41`), integrates **`XQ v4.0`** and **`XQ-KV v2`** (`#25`, `#26`), merges **2 community pull requests** from `@USSUERNAME` (`#21`, `#24`) with multi-arch guards, and adds automatic `nvcc --list-gpu-code` probing for CUDA 12.8/12.9 and CUDA 13.x.

---

## 1. Release Highlights

### 1.1 Hopper `sm_90a` Cycle 11b (`1× H100 80GB SXM5`) & `2× H200 141GB HBM3e` Full-VRAM Cycle 2

- **Native `MXFP8` WGMMA (`VX_HOPPER_MXFP8_WGMMA=1`, `0 B` Spills)**:
  - Executes `GgmlType::MXFP8` (`33 B / 32 elems`) through exact exponent-shift Block-128 E4M3 stripping into `128×128` / `128×256` FP8 WGMMA (`TMA 2D + PDL`), delivering **`667.0 TFLOPS`** (`0.32 ms`) on `1× H100 80GB SXM5` and **`695.9 / 700.8 TFLOPS`** (`0.31 ms`) across GPU 0 / GPU 1 on `2× H200 141GB SXM5` (`4096×5120×5120`, `vx gpu-kcheck --synthetic` Test 17 & `vx dense kcheck` `0 failures`).
- **1× H100 80GB HBM3 SXM5 Cycle 11b Roofline (`CUPTI dropped=0`, `STL=0`)**:
  - **`Muse-Glimmer-1.5-30B-FITQ2-16G-32k`** *(W1, 100% HBM3, INT8 KV)*: 4K/16K/32K prefill **`11,951.1 / 10,899.1 / 9,839.0 tok/s`** (`7.01× / 6.51× / 6.00×` vs C0), `M=1` RAW **`133.58 tok/s`**, `C=16` RAW **`908.65`** agg / **`1,036.84`** pure (`6.59×` vs C0).
  - **`AX-Muse-Glimmer-1.5-30B-NVFP4`** *(W2, `W4A8-FP8` WGMMA, 100% HBM3, INT8 KV)*: 4K/16K/32K prefill **`12,235.0 / 10,956.6 / 9,896.4 tok/s`** (`6.58× / 6.01× / 5.57×`), `M=1` RAW **`127.74 tok/s`** (`5.81×`), `C=16` RAW **`1,106.24`** agg / **`1,248.65`** pure (`+40.2% / +43.4%` vs C5).
  - **`VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw`** *(W3, QSA `br4/br8` ITS deadlock fix + V2 Q8 GEMV/Q8S HC, `VX_HOPPER_W3_Q8_V2=1`)*: 4K/16K/32K prefill **`23,262.9 / 20,747.8 / 19,212.5 tok/s`**, lossless `DFlash2-B16` `T=0.0` EN Struct **`826.59 tok/s`** (`E[τ]=9.07`), EN Code **`690.58`** (`8.94`), KO Struct **`742.73`** (`8.47`), `T=0.7` EN Code **`667.92`** (`9.81`), `C=16` RAW **`1,260.41`** steady / **`1,328.43`** overlap-dec.
  - **`BX-NemoChonk-Nano-95B-Uncensored-MXFP4`** *(W4, 100% HBM3)*: 4K/16K/32K prefill **`13,189.2 / 13,254.0 / 12,175.6 tok/s`** (`6.68× / 6.75× / 6.31×`), `M=1` RAW **`209.61`** (`M=1` opt-in `VX_HOPPER_M5_MOE_R1=1`: `213.30`), lossless `MTP` `T=0.0` EN Struct **`373.41`** (`E[τ]=2.90`), `C=16` RAW **`1,252.93`** steady / **`1,316.92`** overlap-dec.
  - **Single-H100 Large MoE Offload (`W5` / `W6`)**: `NemoChonk-422B-MXFP4` 32K prefill **`2,816.2 tok/s`**, `MTP` Struct **`62.71`**, `C=16` RAW **`152.04`**; `DeepSeek-V4.1-Flash-1214-VTQ-T3` (auto cold steal) lossless `DSpark` KO Struct **`49.08 tok/s`** (`E[τ]=6.35`), EN Struct **`44.46`** (`+18.8%` vs C0).
- **`2× NVIDIA H200 141GB HBM3e SXM5 NV18` 100% Full-VRAM Cycle 2 (`CUPTI dropped=0`)**:
  - **`NemoChonk-Flash-422B-Pruned-MXFP4`** *(W5, `TP+EP-2` NV18, 100% HBM3e `179.95 GB`, pre-dequantized FP16 dense shadow pool `VX_M5_HOPPER_DENSE_F16=1`, flag-free `mistral5` Auto-DP bypass)*: 4K/16K/32K prefill **`6,023.7 / 6,235.8 / 6,103.9 tok/s`** (exact `next=1095/1009/27602`), `M=1` RAW **`115.33`** (`45 ms` TTFT), lossless `MTP` EN Struct **`166.72`** (C1 7-suite KO Code **`229.33`**), flag-free `C=16` RAW Struct **`578.54`** steady / **`642.69`** overlap-dec (`3.81×` vs C1 accidental auto-DP `168.75`, `+34.0% / +32.0%` vs C1 TP+EP).
  - **`VX-DeepSeek-V4.1-Flash-1214-Uncensored-VTQ-T3`** *(W6, `TP+EP-2` NV18, 100% HBM3e `15,360/15,360` experts, `lamport2=0ULP`, `P4B coop4`, auto `pf_super=16384`, `PINNED_RAM` Engram-FP8 + `VRAM` DSpark)*: 4K/16K/32K prefill **`6,241.0 / 7,920.9 / 8,227.0 tok/s`** (`+55.5% / +56.3% / +52.3%` vs C1, default `VX_HOPPER_DS41_MHC_TF32=0`, exact `next=223/685/4693`), `M=1` RAW **`130.00`** (`38 ms` TTFT), lossless `DSpark` `T=0.0` EN Struct **`320.41`** (`E[τ]=6.35`), KO Struct **`322.38`** (`6.35`), KO Code **`305.03`** (`6.51`), `T=0.7` EN Struct **`295.26`** (`6.35`).

### 1.2 `DeepSeek-V4.1-Flash` (`ds41`) True Multi-Slot Continuous Batching (`M = B` Resident KV up to `16` Slots)

- **Architecture & Kernels (`src/ds41/`, `src/arch/hopper/hopper_ds41_sm90.cu`, `src/serve/ds41_backend.cpp`)**:
  - Replaced serial 1-slot KV-swap decode with strided `[S, ...]` GPU-resident per-slot CSA2 KV (`win_kv_cache`, `compress_kv`, `index_k`, `r=2` carryover on L2/L8/L14), automatically sized by `ds41_select_resident_kv_slots()` (overridable via `VXDS_RESIDENT_KV_SLOTS`, up to `kDs41MaxSlots = 16`) so full-VRAM rigs keep all `16` slots resident without starving `GpuExpertPool` on offload rigs.
  - Implemented single-pass `forward_decode_batch(M = B)` across 1-GPU / PP / `TP+EP-2` (`lamport2=0ULP`) / `TP+EP-4` (`lamport4`) with batched per-slot RoPE, window-KV, compressor, scatter, indexer, and CSA2 sparse attention kernels (including Hopper `sm_90a` `k_hop_ds41_csa2_sparse_attn_d512_sm90`: `108–110 regs`, `0 B` spill).
  - Updated `Ds41Backend` to default to `8` serving slots (honoring `--slots` / `--max-active` up to `16`, while `vx chat` explicitly pins `slots=1`), with O(1) zero-copy `ensure_slot_resident_locked`, pinned LRU eviction fallback, `dspark_kv_stale` guard, and Codex-verified slot-0 prefill recovery isolation + `kv_global_reset_epoch_` synchronization.
- **Controlled Real-Silicon A/B Verification (`VX-DeepSeek-V4.1-Flash-1214-VTQ-T2`, `ctx=4096`, `T=0.0`, `PINNED_RAM` Engram-FP8)**:
  - **`4× Tesla V100-SXM2 16GB` (`sm_70`, PP-4, `37.4%` VRAM + CPU AVX2 offload)**: `C=1` **`30.14 tok/s`**, legacy serial `C=8` (`VXDS_RESIDENT_KV_SLOTS=1`) **`29.09 tok/s`** (`0.97×`), true `M = B` batched `C=4` **`61.60 tok/s`** (`2.04×`), `C=8` **`78.45 tok/s`** (**`2.60×` vs `C=1` / `2.70×` vs serial `C=8`**), `C=16` (`kv_slots=16`) **`80.40 tok/s`** (`2.30×` vs `34.94` `C=1`), pinned LRU eviction (`8` slots on `4` resident) **`52.80 tok/s`** (`1.44×` vs `36.60`), and `DSpark` `C=1` (`63.66`) → `C=4` batched (`61.38`) → `C=1` (`63.54`, exact match).
  - **`2× Tesla V100-SXM2 16GB` `TP+EP-2` (`lamport2=0ULP`, `13.9%` VRAM)**: `C=1` `32.27` → `C=8` batched **`51.01 tok/s`** (`1.58×`, `8/8` coherent).
  - *Note*: The `2× H200` Cycle 2 `C=8` figure (`80.14 tok/s`) in `docs/BENCHMARKS.md` was measured on the prior serial 1-slot swap path; `2× H200` re-measurement with true `M = B` batching is not yet measured.

### 1.3 `XQ v4.0`, `XQ-KV v2` & CUDA 13 Compatibility

- **Native `XQ v4.0` & `XQ-KV v2` (`#25`, `#26`)**: Zero-barrier 4-warp `dp4a`, 1-launch FA+Rot128, 144-group mixed-VXQ (`VXQ v2.1` / `ATXQ v2` / `TXQ v1`), native `XQ-KV v2`, `sm_75+` VXQ IMMA prefill, and MoE AVX2 INT8 offload.
- **CUDA 12.8/12.9 & CUDA 13.x Auto-Probing (`CMakeLists.txt`)**: Probes `nvcc --list-gpu-code` prior to `enable_language(CUDA)` so CUDA 13.x cleanly targets `sm_75..sm_121a` without removed `sm_61`/`sm_70` flags while CUDA 12.8/12.9 compiles all architectures including Volta `sm_70`.

---

## 2. Integrated Community Pull Requests

Thank you to **`@USSUERNAME`** for two additional Volta `sm_70` pull requests integrated into `CUDAXceed v1.1.1` (with commit authorship preserved and multi-arch `cc==70` guards verified across all 7 architectures):

- **`@USSUERNAME`** (**`CUDAXceed#21`**): Volta `sm_70` FP16 decode (`dp4a` / `HMMA.884`) and batched serving improvements.
- **`@USSUERNAME`** (**`CUDAXceed#24`**): Volta `sm_70` `Q4_K` / `Q6_K` / `Q8_0` Tensor Core prefill and decode optimizations.

---

## 3. Verified Build, Test & Review Matrix

| Verification Target | Hardware / Toolchain | Verified Result |
| :--- | :--- | :--- |
| **Linux CUDA 12.9 (`70-real;90a-real`, `-DVX_WERROR=ON`)** | `epyc-server` GCC 13 + CUDA 12.9 | **`257/257` targets**, 0 warnings/errors, **`39/39` CTest 100% PASS**, `vx-export-fork-selftest` **`12/12` PASS** |
| **Windows MSVC 19.44 (`/W4 /WX`) + CUDA 12.9** | Windows x64 (`86-real`, `-DVX_WERROR=ON`) | 0 warnings/errors, `vx-ds41-rdma-fixture` PASS (default & `VXDS_RESIDENT_KV_SLOTS=1`), RTX 3060 `ds41_multislot_kcheck` **0 failures** |
| **Spill Audit (`cuobjdump -res-usage`)** | `sm_70` + `sm_90a` objects | `hopper_ds41_sm90`: **0 / 143** non-zero stack/local (`108–110 regs`); all new/touched `ds41_kernels`: **0 B** spill/stack |
| **Live Volta `sm_70` Kernel Check** | Tesla V100-SXM2 16GB (`vx gpu-kcheck --synthetic`) | **0 failure(s)** (`ds41_multislot_kcheck` `S=8 B=8 pos=0..16385`, `worst_max_abs=6.104e-05`, `worst_relL2=9.121e-05`) |
| **Pre-Release PR Review Gate** | Codex PR Review Gate v2.1 (`gpt-6.3-astra`, `-s read-only`) | Round 1 (`max`) 2 P1s closed (`7d1b788`) → Round 2 (`high`, scope-locked) **`# READY TO MERGE` (`P0=0 / P1=0`)** |
