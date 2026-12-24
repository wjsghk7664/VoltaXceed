# AdaXceed (`sm_89` Ada Lovelace · `Ada-Dual-8`) Hardware Profiles

> **English** | **[한국어](README.ko.md)**

**AdaXceed** & **AdaXceed-Dense** (`adx`, `v0.1.0`) target **NVIDIA Ada Lovelace (`sm_89`)** — prioritizing **Consumer GeForce RTX 40-Series (RTX 4060–4090, Windows WDDM & Linux)** alongside **Workstation / Datacenter Ada (RTX 6000 Ada, L40S)** with **zero GPU-model-name hardcoding**.

Every hardware decision is derived dynamically from live per-device CUDA telemetry (`sm_count`, `l2_bytes`, `max_persisting_l2_bytes`, `optin_smem_bytes`, WDDM/TCC driver mode, and a 30 us 4-warp live `FP8 f32/f16` MMA cycle-ratio probe):

- **`AdaPair-S8` Direct-IMMA (`src/arch/ada/adapair_s8_imma_sm89.cuh`)**: Zero-SMEM, zero-shuffle, zero-`xsum` symmetric `s8` (`m ^ 0x80`) `mma.m16n8k32` INT8 Tensor Core across all 6 `VTQ 1.0` tiers (`64..69`), with `M=1` 2-super-tile/warp (`64 rows/CTA`), adaptive Split-K, and bank-conflict-free coalesced SMEM-staged `VTQ -> E4M3/128` prefill.
- **Zero-Scratch Fused & L2-Resident `NVFP4 -> FP8 E4M3/128` QMMA (`src/arch/ada/ada_nvfp4_e4m3_sm89.cuh`, `ada_fp8_gemm_sm89.cuh`)**:
  - **Batched Decode (`M = 32..511`, `C=2..16`)**: `k_ada_nvfp4_fused_fp8_gemm_sm89` fuses coalesced `[8×64]` `NVFP4-SP` loads + 1-cycle `PRMT` + `cvt.rn.f16x2.e4m3x2` + `__hmul2` + native `sm_89` `cvt.rn.satfinite.e4m3x2.f16x2` directly inside the FP8 GEMM mainloop (**`0 B` weight scratch**, **zero strip fragmentation**, **zero register spills** — `94` / `128` regs at `64×64` / `128×64`).
  - **Long Prefill (`M >= 512`, `4K..32K`)**: Automatically switches to L2-resident 2-pass `64×128` (`305 TFLOPS`, zero spills) when `>= 32 MiB` scratch is available, amortizing weight unpack across `8..16` M-tiles (and falling back seamlessly to Fused Zero-Scratch if VRAM is tight).
  - **Adaptive Accumulation**: Automatically selects `F16Block128` (`2×` GeForce full rate: `660.6 TFLOPS` on RTX 4090 when probed `f32/f16 >= 1.35`, `1.71×` measured) vs `F32Direct` (full-rate on L40S / RTX 6000 Ada).
- **Batched Prefill, Full-VRAM CUDA Graphs & Adaptive L2 (`src/dense/engine/hybrid_engine.cu`, `src/arch/ada/ada_l2_policy.cuh`, `ada_policy.h`)**: Single-pass `prefill_batch()` across all concurrent slots, batched Full-VRAM CUDA Graph capture with graceful eager OOM fallback, 3-in-1 vectorized `k_postnorm_res_rmsnorm_f16`, and adaptive L2 strip/persistence sizing (`<= 62.5%` L2, `50%` WDDM / `70%` Linux-TCC) across `24 MB..96 MB` Ada L2 caches.
- **`head_dim=512` Tensor Core FlashPrefill & Zero-D2H GPU SpecInfer (`src/dense/kern/gpu_dense_ops.cuh`)**: `80.5 KiB` `mma.m16n8k16` FlashAttention-2 prefill for Gemma 4 Global layers (`9.74×` faster `FlashAttn_Glob`), GPU dense residual SpecInfer (`T=0.7`), and GPU masked greedy argmax (`T=0.0` Grammar-Guided).

> **Verification Status (`AdaXceed-Dense v0.1.0` / `CUDAXceed`)**: Physical `sm_89` sweeps on **1× RTX 4060 Ti 16GB** (budget lower-tier consumer Ada) and **1× RTX 4090 24GB** (flagship consumer Ada) are complete on standardized [`sparkDash (EN)` + `sparkDash-KO`](../../benchmarks/prompts/README.md) (`Best-of-3 excl. warmup`, `lossless=yes`, `adx dense kcheck 0 failure(s)`, `CTest PASS`, zero env overrides).

---

## Pre-Quantized Ada-Compatible HuggingFace Repositories

AdaXceed natively executes existing **`BX-*` (`NVFP4` / `NVFP4+VTQ`)** and **`VX-*` (`VTQ`)** checkpoints at full `Ada-Dual-8` speed with zero duplication, plus dedicated **Ada `Pure QAT NVFP4`** GGUF builds where none existed on HuggingFace:

| Model | Recipe | HuggingFace Repository | Size / VRAM | Target Ada Tier |
| :--- | :--- | :--- | ---: | :--- |
| **Muse-Glimmer-1.5-30B** *(New)* | **Pure QAT `NVFP4`** (`4.50 bpw`) | [`karwin7664/AX-Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/karwin7664/AX-Muse-Glimmer-1.5-30B-NVFP4) | `14.61 GiB` (`13.89 GiB` VRAM) | RTX 4090 24GB / RTX 6000 Ada / L40S |
| **Muse-Glimmer-1.5-30B Uncensored** *(New)* | **Pure QAT `NVFP4`** (`4.50 bpw`) | [`karwin7664/AX-Muse-Glimmer-1.5-30B-Uncensored-NVFP4`](https://huggingface.co/karwin7664/AX-Muse-Glimmer-1.5-30B-Uncensored-NVFP4) | `14.61 GiB` (`13.89 GiB` VRAM) | RTX 4090 24GB / RTX 6000 Ada / L40S |
| **Muse-Glimmer-1.5-30B Win16G** | `NVFP4` Attn + `VTQ_T3P5` FFN (`3.85 bpw`) | [`karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ) | `12.48 GiB` | RTX 4060 Ti / 4070 Ti Super / 4080 Super 16GB & 4090 |
| **Gemma-4-12B-it** | Pure `NVFP4` (`4.50 bpw`) | [`karwin7664/BX-Gemma-4-12B-it-NVFP4`](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-NVFP4) | `6.25 GiB` | RTX 4060 8GB / 4070 12GB / 4060 Ti 16GB / 4090 |
| **Gemma-4-31B-it** | Pure `NVFP4` (`4.50 bpw`) & `Win16G` | [`karwin7664/BX-Gemma-4-31B-it-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-it-NVFP4-VTQ) | `16.10` / `13.98 GiB` | RTX 4090 24GB (`NVFP4`) & 16GB (`Win16G`) |

---

## Target Ada Hardware Baseline Matrix (Telemetry-Driven)

| SKU / Tier | Arch | SMs | VRAM | L2 Cache | Peak BW | FP8 (`f16`-acc) / INT8 | Recommended Recipe |
| :--- | :---: | ---: | :---: | ---: | ---: | ---: | :--- |
| **RTX 4060 8GB** | `sm_89` | 24 | `8 GB` GDDR6 | `24 MB` | `272 GB/s` | `121.0 TFLOPS` | `Gemma-4-12B` (`NVFP4`/`VTQ`) + 3-Way Hybrid Offload |
| **RTX 4060 Ti 16GB** *(Verified)* | `sm_89` | 34 | `16 GB` GDDR6 | `32 MB` | `288 GB/s` | `176.5 TFLOPS` | `Muse-30B-Win16G` (`12.48 GiB`) & `Gemma-4-12B NVFP4` Full-VRAM |
| **RTX 4070 / 4070 Super 12GB** | `sm_89` | 46 / 56 | `12 GB` GDDR6X | `36 / 48 MB` | `504 GB/s` | `233 / 284 TFLOPS` | `Gemma-4-12B NVFP4` Full-VRAM · `Win12G` 30B/31B |
| **RTX 4070 Ti Super 16GB** | `sm_89` | 66 | `16 GB` GDDR6X | `48 MB` | `672 GB/s` | `352.8 TFLOPS` | `Muse-30B-Win16G` (`100%` VRAM + `DFlash-2`) |
| **RTX 4080 Super 16GB** | `sm_89` | 80 | `16 GB` GDDR6X | `64 MB` | `736 GB/s` | `417.8 TFLOPS` | `Muse-30B-Win16G` / `Gemma-4-31B-Win16G` Full-VRAM |
| **RTX 4090 24GB** *(Verified)* | `sm_89` | 128 | `24 GB` GDDR6X | `72 MB` | `1,008 GB/s` | `660.6 TFLOPS` | Full-VRAM `AX-Muse-30B-NVFP4` / `Muse-30B-Win16G` / `Gemma-4-12B & 31B` + `C=16` |
| **L40S / RTX 6000 Ada 48GB** | `sm_89` | 142 | `48 GB` GDDR6 | `96 MB` | `864 / 960 GB/s` | `733 / 729 TFLOPS` *(full-rate `f32`-acc)* | `Llama-3.3-70B` / `Gemma-4-31B` Full-VRAM (auto `F32Direct`) |

---

## Verified Physical Measurements (`sparkDash EN + KO`, Pure Decode & Pure Prefill, Best-of-3, `lossless=yes`)

### 1. Pure AR Decode (`M=1`, `T=0.0`, `E[τ]=1.00`) & Pure Prefill (`vx-prefill`, `INT8 KV`, Best-of-3)

| GPU | Model & Codec | Pure AR (`code` / `structured`) | `4K` Prefill | `16K` Prefill | `32K` Prefill |
| :--- | :--- | :---: | ---: | ---: | ---: |
| **1× RTX 4060 Ti 16GB** | `Gemma-4-12B` (`NVFP4`) | **`33.77 tok/s`** | **`1,512.0`** | **`799.6`** | **`478.5`** |
| **1× RTX 4060 Ti 16GB** | `Muse-30B-Win16G` (`NVFP4+VTQ`) | **`19.74 tok/s`** | **`962.9`** | **`941.2`** | **`905.9`** |
| **1× RTX 4090 24GB** | **`Gemma-4-12B` (`NVFP4`, `6.24 GiB`)** | **`106.06` / `108.40 tok/s`** *(99.5% roofline)* | **`6,670.9`** | **`6,435.4`** | **`5,607.4`** |
| **1× RTX 4090 24GB** | **`Muse-30B-Win16G` (`NVFP4+VTQ`, `12.48 GiB`)** | **`62.71` / `62.70 tok/s`** | **`3,896.6`** | **`4,108.5`** | **`3,984.5`** |
| **1× RTX 4090 24GB** | **`AX-Muse-30B-NVFP4` (`Pure QAT NVFP4`, `13.89 GiB`)** | **`55.32` / `55.37 tok/s`** | **`3,755.2`** | **`3,961.4`** | **`3,847.5`** |
| **1× RTX 4090 24GB** | **`Gemma-4-31B` (`Pure NVFP4`, `16.10 GiB`)** | **`44.16` / `44.82 tok/s`** | **`2,841.0`** | **`2,609.7`** | **`2,254.4`** |

### 2. Multi-Request Pure Decode (`C=1..16`, `DFlash`/`DFlash-2` Lossless, `T=0.0`, Best-of-3, Default Auto)

| Model & Codec | Workload | GPU | `C=1` Pure Dec | `C=4` Pure Dec | `C=8` Pure Dec | `C=16` Pure Dec (`E2E agg`) | `E[τ]` / `parity` |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| **`AX-Muse-30B-NVFP4`** | **`structured_c16`** | **1× RTX 4090** | `665.46` | **`1,516.04`** | **`2,282.17`** | **`2,664.43 tok/s`** *(`1,798.7`)* | `15.94` / **`16/16`** |
| **`AX-Muse-30B-NVFP4`** | **`code_c16`** | **1× RTX 4090** | `535.47` | **`828.40`** | **`1,221.76`** | **`1,519.90 tok/s`** *(`1,093.4`)* | `10.92` / `10/16` |
| **`Muse-30B-Win16G`** | **`structured_c16`** | **1× RTX 4090** | `734.86` | **`1,801.86`** | **`2,185.89`** | **`2,483.10 tok/s`** *(`1,741.6`)* | `15.94` / **`16/16`** |
| **`Muse-30B-Win16G`** | **`code_c16`** | **1× RTX 4090** | `636.73` | **`751.58`** | **`1,036.54`** | **`1,289.26 tok/s`** *(`985.2`)* | `9.71` / `9/16` |
| **`Muse-30B-Win16G`** | **`structured_c16`** | 1× RTX 4060 Ti 16G | `224.56` | `349.26` | `408.57` | **`521.86 tok/s`** | `15.94` / **`16/16`** |
| **`Gemma-4-12B NVFP4`** | **`structured_c16`** | **1× RTX 4090** | `641.27` | **`1,226.73`** | **`1,801.08`** | **`2,081.28 tok/s`** *(`1,978.0`)* | `9.29` / **`16/16`** |
| **`Gemma-4-12B NVFP4`** | **`code_c16`** | **1× RTX 4090** | `587.20` | **`753.79`** | **`1,052.24`** | **`1,050.09 tok/s`** *(`1,006.2`)* | `5.82` / `6/16` |
| **`Gemma-4-31B NVFP4`** | **`structured_c16`** | **1× RTX 4090** | `432.14` | **`837.71`** | **`1,107.84`** | **`1,224.97 tok/s`** *(`1,131.4`)* | `13.25` / **`16/16`** |
| **`Gemma-4-31B NVFP4`** | **`code_c16`** | **1× RTX 4090** | `306.17` | **`455.38`** | **`576.80`** | **`481.92 tok/s`** *(`456.3`)* | `6.34` / `5/16` |

### 3. Single-Request Pure Speculative Decode (`C=1`, `sparkDash EN + KO`, Best-of-3, `lossless=yes`)

#### A. 1× RTX 4090 24GB — `Gemma-4-12B` (`NVFP4`) & `Gemma-4-31B` (`NVFP4`) (`DFlash B=16`, `tok/s (E[τ])`)

| Suite / Prompt (`json` vs `json_guided` separated) | `Gemma-4-12B` `T=0.0` | `Gemma-4-12B` `T=0.7` | `Gemma-4-31B` `T=0.0` | `Gemma-4-31B` `T=0.7` |
| :--- | :---: | :---: | :---: | :---: |
| **EN** `structured_c1` (`1→200`) | **`688.96 (8.50)`** | **`714.52 (9.11)`** | **`448.78 (12.75)`** | **`422.35 (12.14)`** |
| **EN** `code_c1` (`binary_search`) | **`701.34 (8.79)`** | **`679.19 (8.79)`** | **`342.85 (9.81)`** | **`364.24 (10.62)`** |
| **EN** `prose_c1` (hash-map) | `255.75 (3.19)` | `230.17 (2.93)` | `109.00 (3.11)` | `111.00 (3.23)` |
| **EN** `json_c1` (**Free JSON**) | `400.86 (5.00)` | `415.09 (5.31)` | `241.20 (6.89)` | `237.08 (6.89)` |
| **EN** `json_guided_c1` (**Grammar-Guided**) | **`599.05 (8.23)`** | **`561.04 (7.97)`** | `225.07 (6.71)` | `238.92 (7.29)` |
| **KO** `structured_c1` (`1→200`) | **`759.25 (9.44)`** | **`796.94 (10.20)`** | **`500.54 (14.17)`** | **`466.59 (13.42)`** |
| **KO** `code_c1` (`binary_search`) | **`644.67 (8.23)`** | **`664.16 (8.79)`** | **`399.01 (11.59)`** | **`360.91 (10.62)`** |
| **KO** `prose_c1` (hash-map) | `152.38 (1.89)` | `143.67 (1.85)` | `74.55 (2.12)` | `72.00 (2.09)` |
| **KO** `json_c1` (**Free JSON**) | `479.30 (6.07)` | `511.58 (6.71)` | `231.39 (6.71)` | `263.04 (7.73)` |
| **KO** `json_guided_c1` (**Grammar-Guided**) | **`572.63 (7.97)`** | **`634.07 (9.11)`** | `247.92 (7.50)` | `264.58 (8.23)` |

#### B. 1× RTX 4090 24GB & 1× RTX 4060 Ti 16GB — `Muse-30B-Win16G` & `AX-Muse-30B-NVFP4` (`DFlash-2 B=16`, `tok/s (E[τ])`)

| Suite / Prompt | 4060 Ti `Win16G` `T=0.0` | 4090 `Win16G` `T=0.0` | 4090 `Win16G` `T=0.7` | 4090 `AX-NVFP4` `T=0.0` | 4090 `AX-NVFP4` `T=0.7` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **EN** `structured_c1` | `226.74 (15.94)` | **`746.99 (15.94)`** | **`739.59 (15.94)`** | **`672.66 (15.94)`** | **`666.81 (15.94)`** |
| **EN** `code_c1` | `205.73 (14.50)` | **`664.50 (14.50)`** | **`658.28 (14.50)`** | `504.70 (11.59)` | `528.43 (12.71)` |
| **EN** `prose_c1` | `57.20 (3.98)` | `187.90 (3.98)` | `194.94 (4.18)` | `192.53 (4.55)` | `222.22 (5.31)` |
| **EN** `json_c1` (**Free JSON**) | `108.68 (7.50)` | `357.88 (7.50)` | `436.00 (9.11)` | `313.81 (7.29)` | `389.08 (9.11)` |
| **EN** `json_guided_c1` (**Grammar**) | `113.20 (7.97)` | `382.46 (8.23)` | `405.81 (8.79)` | `355.51 (8.50)` | `365.76 (8.79)` |
| **KO** `structured_c1` | `227.29 (15.94)` | **`744.36 (15.94)`** | **`738.44 (15.94)`** | **`669.97 (15.94)`** | **`666.75 (15.94)`** |
| **KO** `code_c1` | `176.87 (12.43)` | `570.95 (12.43)` | **`656.65 (14.50)`** | **`607.44 (14.50)`** | **`602.77 (14.50)`** |
| **KO** `prose_c1` | `44.16 (3.07)` | `145.89 (3.11)` | `131.85 (2.77)` | `129.82 (3.07)` | `127.02 (2.97)` |
| **KO** `json_c1` (**Free JSON**) | `123.32 (8.50)` | `405.27 (8.50)` | **`462.04 (9.81)`** | `332.34 (7.73)` | **`493.22 (11.59)`** |
| **KO** `json_guided_c1` (**Grammar**) | `112.79 (7.97)` | `357.46 (7.73)` | `418.36 (9.11)` | `321.81 (7.73)` | **`480.40 (11.59)`** |

---

## Build & Verification Commands

```bash
# Full AdaXceed profile (MoE + Universal Dense, sm_89 native SASS)
cmake -S . -B build-adaxceed -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCX_FORK_PROFILE=adaxceed -DVX_WERROR=ON
cmake --build build-adaxceed -j

# Lightweight AdaXceed-Dense profile (Universal Dense/VLM only, emits vx + adx alias v0.1.0)
cmake -S . -B build-adx -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCX_FORK_PROFILE=adaxceed-dense -DVX_WERROR=ON
cmake --build build-adx -j

# Verify version, Ada runtime policy, Fused Zero-Scratch NVFP4->FP8 QMMA, and all 6 VTQ AdaPair-S8 tiers
./build-adx/adx --version
./build-adx/adx arch-matrix
./build-adx/adx dense kcheck
```
