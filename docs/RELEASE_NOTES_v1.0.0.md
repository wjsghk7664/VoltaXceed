# CUDAXceed v1.0.0 Release Notes — Full-Ecosystem Convergence & Physical-Roofline GA

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.0.0.ko.md">한국어</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.0.0.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.0.0.ja.md">日本語</a>
</p>

**CUDAXceed v1.0.0** is the General Availability (GA) convergence release unifying all **5 native NVIDIA GPU architectures** (**Volta `sm_70`**, **Turing `sm_75`**, **Ampere `sm_80/86`**, **Ada Lovelace `sm_89`**, **Blackwell `sm_100a/120a/121a`**) plus **Pascal `sm_61`** portable compatibility, all **Frontier MoE/Hybrid & Universal Dense/VLM** model families, and all **10 specialized hub-and-spoke derivative repositories** into a single MIT-licensed C++20/CUDA Single Source of Truth (SSOT).

---

## 1. Release Highlights

- **All 5 Native Architectures + Pascal Portable Compatibility**:
  - **Volta (`sm_70`)**: Native `HMMA.884` (`m8n8k4`) + `VTQ 1.0`, TP=2/TP=4 Extreme Collectives, `Hy4.1-flash` (`6× V100`), `DeepSeek-V4.1`, `NemoChonk-Flash-422B`, and zero-spill `sm_70` Tensor-Core prefill.
  - **Turing (`sm_75` — NEW Dedicated Pack & Forks)**: Native **TuringQ (`TQ4`)** bit-sliced `W4A8`/`W4A4` via `IMMA.8832` (`cos >= 0.999978`, `0 B` spills, `190.3 T` GEMM / `156.5 T` E2E on Quadro RTX 6000), `IMMA.8816`, `HMMA.1688`, strict `<= 64 KiB` SMEM compliance, plus new **`TuringXceed`** (`vx`) and lean **`TuringXceed-Dense`** (`txd`) forks.
  - **Ampere (`sm_80` / `sm_86`)**: Native `FITQ 1.0` & `FITQ-128` `IMMA` + INT4 TC prefill (`m16n8k64`), `82-SM` Split-K, `Lamport` NVLink AR+RMSNorm, `100%` CUDA Graph decode, Windows 11 WDDM commit guard & dual-NUMA CPU AVX2 hybrid offload.
  - **Ada Lovelace (`sm_89`)**: Telemetry-driven **`Ada-Dual-8`** (`AdaPair-S8` Direct-IMMA + zero-scratch fused & L2-resident `FP8 E4M3/128` QMMA + Adaptive L2 persistence, zero GPU-name hardcoding).
  - **Blackwell (`sm_100a` / `sm_120a` / `sm_121a`)**: 5th-generation block-scaled `NVFP4`/`MXFP4` (`m16n8k64.kind::mxf4nvf4`) and `MXFP8` (`mxf8f6f4`), ARM64 DGX Spark (`sm_121a`) UMA support, and PCIe 5.0 pinned-RAM+VRAM zero-swap multi-GPU offload.
- **Newly Converged & Roofline-Hardened Model Families**:
  - **`Hy4.1-flash` (`220B` Hybrid Gated-MLA DSA+SWA + LatentMoE + 0-VRAM Engram RAM + `DFly2.1`)**: Native specialized across all 5 architectures (`Volta`, `Turing`, `Ampere`, `Ada`, `Blackwell`).
  - **`NemoChonk-Nano-95B` & `NemoChonk-Flash-422B-Pruned` (`mistral5`)**: Dual-engine `FITQ 1.0` + `VTQ-mixed` + Blackwell `MXFP4` + Native `MTP`, ragged `ffn_exp_ff`, zero-swap multi-GPU offload.
  - **`DeepSeek-V4.1-Flash-1214` (`ds41`)**: CED MoE + `Engram-FP8` + lossless `DSpark` speculative decoding, `<｜DSML｜calls>` tool parser, zero-conversion raw SafeTensors / VTQ GGUF / `.vxds`.
  - **`Qwen4-35B-A3B` & `Qwen3.8-Flash-Next 125.7B` (`qwen4exp`)**, **`Gemma 4 26B-A4B` MoE (`gemma4`)**, and **Universal Dense/VLM** (`Muse-Glimmer-1.5-30B`, `Gemma 4 12B/31B`, `Llama-3.3-70B`, `Qwen3-32B`, `Phi-3/4`, `EXAONE`, `Mistral`, `Command-R`).
- **Dedicated Quantization Codecs & `FITQ 2.0` Roadmap**:
  - `v1.0.0` ships with verified native codecs for **`VTQ 1.0`**, **`TuringQ TQ4`**, **`FITQ 1.0`**, **`FITQ-128`**, **`NVFP4`**, **`MXFP4`**, **`MXFP8`**, **`NL3`/`NL4`**, and 30+ standard GGUF formats.
  - > [!NOTE]
    > **Upcoming `v1.1` Roadmap**: Dedicated **`FITQ 2.0`** quantization format support is scheduled for the upcoming **`v1.1`** patch/minor release across `CUDAXceed` and all 10 architecture forks.

---

## 2. Verified Physical-Roofline Benchmark Highlights

Full 12-rig (13 master summary profiles) tables with exact conditions and `E[τ]`: **[docs/BENCHMARKS.md](BENCHMARKS.md)**.

All measurements use standardized TensorFold `sparkDash` (EN) + `sparkDash-KO` (KO), TTFT-separated `vx-prefill`, Best-of-3 excluding warmup (`--reps 4`), and strict lossless verification (`--no-relax`).

| Hardware Rig (`SM`) | Model & Quantization | Pure Prefill (`4K / 16K / 32K`, `tok/s`) | Lossless RAW `T=0.0` (`mean / max tok/s`) | Lossless Spec `T=0.0` (`mean / max tok/s`, `E[τ]`) | Multi-User Serve / Convergence |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **6× Tesla V100-SXM2-16GB** (`sm_70`) | **`Hy4.1-flash` (`220B`)** `VTQ 3.1 bpw` (100% HBM2 + RAM Engram) | **`1,741.8 / 1,585.3 / 1,488.6`** *(8K: `1,656.2`)* | **`85.47 / 87.55`** *(C1: `14.88`)* | `DFly2.1`: **`130.46 / 180.91`** (`E[τ]` `3.51 / 5.77`) | 6 cycles, `CUPTI dropped=0` |
| **1× Tesla V100-SXM2-16GB / PCIe-32GB** (`sm_70`) | **`Muse-Glimmer-1.5-30B`** `VTQ T3.5` (16G) / `VTQ T4` (32G) | 32G: **`1,351.4 / 1,265.4 / 1,100.1`** | 16G: **`41.89 / 42.50`** *(+65.4% vs C1)* | `DFlash2`: 16G **`192.72 / 322.72`** · 32G **`180.38 / 339.94`** (`E[τ]` max `15.94`) | 32G `C=16` agg **`420.29`** / pure **`544.76`** |
| **1× / 2× Quadro RTX 6000 24GB** (`sm_75`) | **`Gemma-4-12B`** `VTQ` (1×) · **`NemoChonk-Nano-95B`** `VTQ 3.4 bpw` (2×) | 12B: **`1,623.4 / 1,250.7 / 940.6`** · 95B: **`2,032.8 / 2,007.7 / 1,970.7`** | 12B: **`56.64 / 57.77`** · 95B: **`127.39 / 137.63`** | 12B `DFlash2`: **`218.13 / 358.35`** (`E[τ]` max `11.55`) · 95B `MTP`: **`138.12 / 161.68`** (`E[τ]` max `3.18`) | `TuringQ TQ4` `W4A4` GEMM **`190.3 T`** / E2E **`156.5 T`** (`cos >= 0.999978`, `0 B` spill) |
| **2× A100-SXM4-80GB NV12** (`sm_80`) | **`NemoChonk-Flash-422B`** `FITQ 1.0 + MTP-MXFP4` (100% HBM2e) | **`4,124.2 / 3,856.9 / 3,845.5`** *(C1: `1,266.1`)* | **`81.27 / 82.98`** *(C1: `42.19`)* | `MTP`: **`176.18 / 254.28`** (`E[τ]` `4.45 / 7.29`) | `C=16` steady **`1,194.81`** / overlap **`1,282.02`**, `CUPTI dropped=0`, `0 B` spill |
| **2× A100-SXM4-80GB NV12** (`sm_80`) | **`Hy4.1-flash` (`220B`)** `VTQ 3.1 bpw` (`1×` / `2×`) | 1×: **`2,444.0 / 2,358.4 / 2,298.0`** · 2×: **`3,980.1 / 3,791.1 / 3,636.6`** | 1×: **`75.80 / 76.44`** · 2×: **`94.59 / 95.97`** | `DFly2.1 v2`: 1× **`101.05 / 157.11`** · 2× **`137.55 / 217.53`** (`E[τ]` max `6.27`) | 10 cycles, 100% CUDA Graph, `CUPTI dropped=0` |
| **2× A100-SXM4-80GB NV12** (`sm_80`) | **`DeepSeek-V4.1-Flash`** `VTQ-T3 + Engram-FP8 + DSpark` | **`2,075.6 / 2,582.8 / 2,662.8`** | **`70.75 / 106.22`** *(C1: `35.62`)* | `DSpark`: **`128.02 / 160.84`** (`E[τ]` `5.58 / 6.54`) | Converged C5 (`<0.5%` C4→C5), `CUPTI dropped=0` |
| **1× RTX 3090 24GB** (`sm_86`) | **`Qwen4-35B-A3B-KO`** `FITQ 4.2 bpw` · **`Gemma-4-26B-A4B`** `UD-Q4_K_M` | G4-26B: **`2,555.9 / 2,026.8 / 1,556.7`** *(8.72×/11.74× vs C1)* | Q4-35B: **`174.69 / 228.75`** · G4-26B: **`89.83 / 104.36`** | Q4 `DFlash2/DMTP`: **`331.72/508.00`** & **`356.09/482.89`** · G4: **`118.97 / 221.54`** | Q4 `C=16` steady **`1,803.87`** / overlap **`1,999.37`** |
| **1× RTX 3060 12GB Win11 WDDM** (`sm_86`) | **`Qwen4-35B`** `FITQ 2.2 bpw` · **`Muse-30B`** `FITQ 1.0` Hybrid | Q4: **`3,120.3 / 3,415.5 / 3,410.7`** · Muse: **`1,043.1 / 936.4 / 847.0`** | Q4: **`68.66 / 69.86`** · Muse: **`16.31 / 16.48`** *(+55.8%)* | Q4 `DFlash2`: **`140.35 / 203.38`** · Muse `DFlash2`: **`75.69 / 125.91`** (`E[τ]` max `15.94`) | Dual-NUMA CPU AVX2 hybrid offload + WDDM safe |
| **1× RTX 4090 24GB** (`sm_89`) | **`Qwen4-35B`** `FITQ 4.2 bpw` · **`Gemma-4-12B`** `NVFP4` · **`Muse-30B`** `Ada-NVFP4` | Q4: **`14,407.3 / 16,522.1 / 17,272.2`** · G12B: **`9,258.1 / 7,825.8 / 6,544.4`** | Q4: **`222.97 / 296.30`** · G12B: **`111.58 / 112.39`** · Muse: **`55.67 / 55.76`** | Q4 `DFlash2`: **`490.15 / 772.35`** · G12B: **`603.87 / 916.40`** · Muse: **`404.29 / 687.88`** | `C=16` Q4 **`2,894.87/3,178.73`** · G12B **`2,916.33/3,087.22`** · Muse **`1,888.63/2,591.13`** |
| **1× RTX 4060 Ti 16GB** (`sm_89`) | **`Qwen4-35B`** `FITQ 2.2 bpw` · **`Gemma-4-12B`** `NVFP4` · **`Muse-30B`** `Win16G` | Q4: **`4,786.2 / 5,263.2 / 5,294.9`** · G12B: **`2,615.7 / 2,192.8 / 1,802.8`** | Q4: **`96.92 / 134.98`** · G12B: **`37.26 / 37.43`** · Muse: **`19.53 / 19.54`** | Q4: **`221.31 / 322.25`** · G12B: **`218.97 / 312.34`** · Muse: **`150.38 / 238.36`** | G12B `C=16` agg **`987.41`** / pure **`1,054.13`** |
| **1× RTX 5090 32GB** (`sm_120a`) | **`Qwen4-35B`** `FITQ 4.5 bpw` · **`Gemma-4-31B`** `NVFP4` · **`Llama-3.3-70B`** `Win32G` | Q4: **`20,603.3 / 23,962.8 / 25,670.0`** · G31B: **`8,084.9 / 5,920.4 / 4,248.4`** | Q4: **`282.96 / 369.35`** · G31B: **`76.23 / 76.79`** · 70B: **`47.01`** *(+52.5%)* | Q4 `DFlash2/DMTP`: **`552.28/866.72`** & **`590.16/818.73`** · G31B: **`496.00 / 870.27`** | `C=16` Q4 **`3,449.58/3,984.34`** · G31B **`3,849.86/4,133.64`** |
| **1× RTX 5060 Ti 16GB** (`sm_120a`) | **`Qwen4-35B`** `FITQ 2.2 bpw` · **`Gemma-4-12B`** `NVFP4` · **`Muse-30B`** `Win16G` | Q4: **`5,890.7 / 6,542.6 / 6,606.4`** · G12B: **`4,967.3 / 3,746.6 / 2,527.3`** | Q4: **`128.58 / 175.95`** · G12B: **`56.18 / 56.56`** · Muse: **`30.62 / 30.65`** | Q4: **`253.45 / 372.90`** · G12B: **`302.08 / 441.16`** · Muse: **`204.66 / 320.96`** | G12B `C=16` **`2,217.32 / 2,347.56`** · Q4 `C=16` **`1,482.06 / 1,649.53`** |
| **2× RTX 5090 64GB** (`sm_120a`, PCIe 5.0 x8) | **`NemoChonk-Flash-422B`** `MXFP4` (`184.2 GiB` + `MTP-MXFP4`, swap=0) | **`1,427.9 / 2,626.1 / 3,010.0`** *(4K ctx4k: `1,487.8`, 2.50× vs C1)* | C4B-LRU: **`30.52`** Struct / **`29.25`** Code *(6.02× vs C1)* | `MTP`: **`36.46`** Struct (`8.10×`) / **`34.24`** Code (`7.54×`) / **`30.87`** JSON-Guided | `C=16` RAW steady **`76.11`** / overlap **`96.39`**, `CUPTI dropped=0` |

---

## 3. Real-World Usability & Major/Breaking Convergence Changes

- **Unified `vx` Entrypoint & Transparent Dense Auto-Delegation**: `vx serve` and `vx chat` transparently route Dense models to the full DFlash-2 + prefix-cache Dense path when flags match the Dense allowlist, while standalone `*-Dense` repos emit both `<alias>` (`vxd`/`txd`/`axd`/`adx`/`bxd`) and `vx`.
- **Atomic Router Mode Auto-Swap Across All 11 Routes**: Unified `vx serve --models-dir` uses atomic `acquire_api_for_request()` across `/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/responses`, `/api/chat`, `/api/generate`, and `/v1/embeddings` with zero lock-inversion or stale-lease races.
- **Strict Lossless Default (`--mode default`) & Context-Overflow HTTP 400**: Streaming over-context now returns HTTP `400 invalid_request_error` prior to SSE header commit (fixing Claude Code / Cline / Roo Code / Open WebUI auto-compact).
- **Anthropic `/v1/messages` & Agentic Coding Parity**: Accurate non-overlapping `input_tokens` vs `cache_read_input_tokens` across both non-streaming and SSE `message_start`/`message_delta`; DeepSeek-V4.1 `<｜DSML｜calls>` parser requiring closed tags; `"role": "developer"` normalization; decoupled DFlash-2 SWA rollback + `--reasoning-replay` (`VoltaXceed-Dense#10` & `#9`); `presence_penalty`/`frequency_penalty` propagation; Windows UTF-8 console (`ReadConsoleW`) + `SetConsoleCtrlHandler`.
- **Fail-Closed Safety**: `scripts/fitq_strip_vision.py` only unlinks stale shards owned by the prior manifest after full verification; `Hy4` / `DS4.1` converters reject mismatched expert types; `Hy4Engine::load` checks all 60+ per-rank scratch allocations; canonical multi-GPU Lamport FP16 reduction guarantees bit-exact parity across 6 GPUs.

---

## 4. Verification & Release Gate Summary

| Verification Gate | Result |
| :--- | :--- |
| **Linux 6-Arch CUDA 12.9 Build (`70;75;80;86;89;120a`, GCC 13.3, `-DVX_WERROR=ON`)** | **247/247 targets**, 0 errors, 0 warnings, **30/30 CTest**, `119,938` kernels, `0` kernels >64 KiB static SMEM |
| **Windows MSVC 19.44 `/W4 /WX` + CUDA 12.9 (`sm_86`)** | **236/236 targets**, 0 errors, 0 warnings, **30/30 CTest** |
| **Synthetic GPU Kernel Checks (`vx gpu-kcheck --synthetic` & `vx dense kcheck`)** | **0 failures** on live Tesla V100 (`sm_70`) & RTX 3060 (`sm_86` WDDM) |
| **3-Lane Real-World E2E QA (`0 failed`)** | **178/178 passed**: Lane A Mock Linux+Win (`39/39`), Lane B Live V100 (`48/48` Gemma 4 31B+Vision+DFlash2 & `44/44` Qwen4-35B+DFlash2), Lane C Live Win11 RTX 3060 WDDM (`47/47` Muse 30B+DFlash2) |
| **Codex PR Review Gate v2.1 (`gpt-6.3-astra`)** | 3 bounded rounds (`max`/`high`, `-s read-only`) + final 5 P1 closures (`85c201a`) & line-by-line Self-Audit → **`P0=0 / P1=0`** |
| **License & Attribution Hygiene** | MIT `LICENSE` + updated `THIRD_PARTY_NOTICES.md` + `SPDX-License-Identifier: MIT` + banned-license scan **0 hits** |

---

## 5. 10-Fork Ecosystem Major Version Bump Map

All 10 derivative repositories are synced deterministically from `CUDAXceed v1.0.0` SSOT via `scripts/export_fork.py --target all` and receive a unified major version bump to **`v1.0.0`**:

| Repository | Scope | Target SM (`CX_ARCH_PACKS`) | Binary / Alias | Previous Version → New Version |
| :--- | :--- | :--- | :--- | :--- |
| **`VoltaXceed`** | MoE + Dense | `sm_70` (`volta;portable`) | `vx` (+ suite) | `v0.4.x` → **`v1.0.0`** |
| **`VoltaXceed-Dense`** | Lean Dense/VLM | `sm_70` (`volta;portable`) | `vxd` + `vx` | `v0.1.6` → **`v1.0.0`** |
| **`TuringXceed`** *(New)* | MoE + Dense | `sm_75` (`turing;portable`) | `vx` (+ suite) | *(Initial)* → **`v1.0.0`** |
| **`TuringXceed-Dense`** *(New)* | Lean Dense/VLM | `sm_75` (`turing;portable`) | `txd` + `vx` | *(Initial)* → **`v1.0.0`** |
| **`AmpereXceed`** | MoE + Dense | `sm_80;sm_86` (`ampere;portable`) | `vx` (+ suite) | `v0.7.3` → **`v1.0.0`** |
| **`AmpereXceed-Dense`** | Lean Dense/VLM | `sm_86;sm_80` (`ampere;portable`) | `axd` + `vx` | `v0.8.2` → **`v1.0.0`** |
| **`AdaXceed`** | MoE + Dense | `sm_89` (`ada;ampere;portable`) | `vx` (+ suite) | *(Initial)* → **`v1.0.0`** |
| **`AdaXceed-Dense`** | Lean Dense/VLM | `sm_89` (`ada;ampere;portable`) | `adx` + `vx` | `v0.1.0` → **`v1.0.0`** |
| **`BlackwellXceed`** | MoE + Dense | `sm_100a/120a/121a` (`blackwell;ampere;portable`) | `vx` (+ suite) | *(Initial)* → **`v1.0.0`** |
| **`BlackwellXceed-Dense`** | Lean Dense/VLM | `sm_120a/121a` (`blackwell;ampere;portable`) | `bxd` + `vx` | `v0.4.0` → **`v1.0.0`** |

---

## 6. Community Contributors

Thank you to the external contributors whose pull requests and hardware measurements helped strengthen the `v1.0.0` ecosystem:

- **`@moamoa-code`**: `AmpereXceed-Dense#3` (`kWTiles=4` + `carveout=100` for `kCodeT6` & high-SM Split-K) and `AmpereXceed-Dense#4` (opt-in bit-exact GPU packed→scaled-plain8 unpack).
- **`@roger-`**: `VoltaXceed-Dense#8` (Split-K Flash-Decoding gated by `VXD_DECODE_SPLIT`).
- **`@canyn-8`**: `BlackwellXceed-Dense#4` (RTX 5070 Ti 16 GB Win16G benchmarks and reproduction guide in `docs/rtx5070ti-win16g.md`).
- **`@USSUERNAME`**: `VoltaXceed#63` (sparse VTQ MoE prefill skip-cuBLAS optimization) and `VoltaXceed#58` (token logprobs).
