# CUDAXceed — 사전 양자화 Hugging Face 모델 카탈로그 (`karwin7664`)

<p align="center">
  <a href="MODELS.md">English</a> &nbsp;|&nbsp; <strong>한국어</strong> &nbsp;|&nbsp; <a href="MODELS.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="MODELS.ja.md">日本語</a>
</p>

Hugging Face [**`karwin7664`**](https://huggingface.co/karwin7664)에 호스팅된 전체 **147**종 사전 양자화 체크포인트(**142**종 라이브 + **5**종 업로드 중) 통합 카탈로그입니다. 모든 엔진 호환성은 [`src/arch/execution_tier.h`](../src/arch/execution_tier.h)를 기준으로 [**CUDAXceed**](https://github.com/wjsghk7664/CUDAXceed) 및 **10개** 아키텍처 특화 포크에 직접 매핑됩니다.

> [!NOTE]
> **업로드 진행 중 (`5`종)**: `⏳ 업로드 중`으로 표시된 체크포인트는 현재 양자화·업로드 진행 중이며 404 링크를 방지하기 위해 백틱(비클릭)으로 표기합니다. 게시 완료 후 `python scripts/sync_hf_catalog.py --fetch-live --sync-github`를 재실행하면 자동으로 라이브 링크로 전환됩니다.

> [!NOTE]
> **양자화 포맷 범위 (`v1.0.0` → `v1.1`)**: 아래 모든 라이브 체크포인트는 검증된 `v1.0.0` 포맷(`VTQ 1.0`, `FITQ 1.0`, `FITQ-128`, `NVFP4`, `MXFP4`, `NL3`/`NL4`, `Q8_0`, 표준 GGUF)으로 제공됩니다. 전용 **`FITQ 2.0`** 지원은 차기 **`v1.1`** 릴리즈에 예정되어 있습니다.

---

## 모델 패밀리별 카탈로그 요약

| # | 모델 패밀리 | 범위 | 체크포인트 | 포맷 |
| ---: | :--- | :--- | :--- | :--- |
| 1 | [**NemoChonk-Flash-422B**](#1-nemochonk-flash-422b) | `MoE` | **6** (`5` 라이브 · `1` 업로드 중) | `VTQ 1.0`, `FITQ 1.0`, `MXFP4` |
| 2 | [**Hy4.1-flash (220B)**](#2-hy41-flash-220b) | `MoE` | **8** (`4` 라이브 · `4` 업로드 중) | `Shared`, `VTQ 1.0` |
| 3 | [**DeepSeek-V4.1-Flash-1214**](#3-deepseek-v41-flash-1214) | `MoE` | **8** (`8` 라이브) | `Shared`, `VTQ 1.0`, `FITQ 1.0`, `Engram` |
| 4 | [**NemoChonk-Nano-95B**](#4-nemochonk-nano-95b) | `MoE` | **18** (`18` 라이브) | `VTQ 1.0`, `FITQ 1.0`, `MXFP4` |
| 5 | [**Qwen3.8-Flash-Next (125.7B / VX-P6)**](#5-qwen38-flash-next-1257b--vx-p6) | `MoE` | **29** (`29` 라이브) | `VTQ`, `FITQ`, `NL3/NL4`, `Q8_0`, `GGML`, `Drafters` |
| 6 | [**Qwen4-35B-A3B**](#6-qwen4-35b-a3b) | `MoE` | **25** (`25` 라이브) | `VTQ`, `FITQ`, `Q8_0`, `DFlash2/DMTP` |
| 7 | [**Gemma-4-26B-A4B (MoE)**](#7-gemma-4-26b-a4b-moe) | `MoE` | **5** (`5` 라이브) | `FITQ 1.0` |
| 8 | [**범용 Dense & VLM**](#8-universal-dense--vlm) | `Dense/VLM` | **48** (`48` 라이브) | `VTQ 1.0`, `FITQ 1.0`, `NVFP4`, `NVFP4+VTQ` |
| — | **합계** | `MoE + Dense` | **147** (`142` 라이브 · `5` 업로드 중) | `VTQ 1.0`, `FITQ 1.0`, `FITQ-128`, `NVFP4`, `MXFP4`, `GGUF` |

---

## 엔진 호환성 매트릭스 (`src/arch/execution_tier.h`)

| 저장소 | 대상 GPU 아키텍처 | 범위 | 호환 체크포인트 | 주력 체크포인트 |
| :--- | :--- | :--- | :--- | ---: |
| [**CUDAXceed**](https://github.com/wjsghk7664/CUDAXceed) | All NVIDIA GPUs (Volta..Blackwell + Pascal) (`sm_61..sm_121a`) | `MoE + Dense` | **147** (`142` 라이브 · `5` 업로드 중) | `147` |
| [**VoltaXceed**](https://github.com/wjsghk7664/VoltaXceed) | Volta (V100 / Titan V) (`sm_70`) | `MoE + Dense` | **131** (`126` 라이브 · `5` 업로드 중) | `91` |
| [**TuringXceed**](https://github.com/wjsghk7664/TuringXceed) | Turing (Quadro RTX 6000/8000 / 2080 Ti / T4) (`sm_75`) | `MoE + Dense` | **131** (`126` 라이브 · `5` 업로드 중) | `52` |
| [**AmpereXceed**](https://github.com/wjsghk7664/AmpereXceed) | Ampere (A100 / CMP 170HX / RTX 30) (`sm_80/86`) | `MoE + Dense` | **131** (`126` 라이브 · `5` 업로드 중) | `58` |
| [**AdaXceed**](https://github.com/wjsghk7664/AdaXceed) | Ada Lovelace (RTX 40 / L40S / RTX 6000 Ada) (`sm_89`) | `MoE + Dense` | **147** (`142` 라이브 · `5` 업로드 중) | `22` |
| [**BlackwellXceed**](https://github.com/wjsghk7664/BlackwellXceed) | Blackwell (B200 / RTX PRO 6000 / RTX 50 / DGX Spark) (`sm_100a/120a/121a`) | `MoE + Dense` | **147** (`142` 라이브 · `5` 업로드 중) | `20` |
| [**VoltaXceed-Dense**](https://github.com/wjsghk7664/VoltaXceed-Dense) | Volta (V100 / Titan V) (`sm_70`) | `Dense/VLM` | **32** (`32` 라이브) | `32` |
| [**TuringXceed-Dense**](https://github.com/wjsghk7664/TuringXceed-Dense) | Turing (Quadro RTX 6000/8000 / 2080 Ti / T4) (`sm_75`) | `Dense/VLM` | **32** (`32` 라이브) | `0` |
| [**AmpereXceed-Dense**](https://github.com/wjsghk7664/AmpereXceed-Dense) | Ampere (A100 / CMP 170HX / RTX 30) (`sm_80/86`) | `Dense/VLM` | **32** (`32` 라이브) | `20` |
| [**AdaXceed-Dense**](https://github.com/wjsghk7664/AdaXceed-Dense) | Ada Lovelace (RTX 40 / L40S / RTX 6000 Ada) (`sm_89`) | `Dense/VLM` | **48** (`48` 라이브) | `2` |
| [**BlackwellXceed-Dense**](https://github.com/wjsghk7664/BlackwellXceed-Dense) | Blackwell (RTX PRO 6000 / RTX 50 / DGX Spark) (`sm_120a/121a`) | `Dense/VLM` | **48** (`48` 라이브) | `14` |

- **동반 양자화 툴체인**: [**VTQ**](https://github.com/wjsghk7664/VTQ) (Calibration-free VTQ 1.0 GGUF v3 vector/lattice quantizer) · [**fitq-Volta**](https://github.com/wjsghk7664/fitq-Volta) (FITQ 1.0 / FITQ-128 trellis quantizer & verifier) · [**fitq-engram-assembler**](https://github.com/wjsghk7664/fitq-engram-assembler) (Zero-dependency DeepSeek-V4.1 FITQ Engram table assembler)

---

<a id="1-nemochonk-flash-422b"></a>
## 1. NemoChonk-Flash-422B

Mistral 5 Latent MoE (`mistral5`, 422B 프루닝 / 가변 `ffn_exp_ff` — Standard 및 Uncensored, `VTQ`·`FITQ`·`MXFP4`) — **6** (`5` 라이브 · `1` 업로드 중).

| Hugging Face 저장소 (`karwin7664`) | 유형 | 포맷 | 크기 (GiB) | 주력 및 호환 Xceed 엔진 |
| :--- | :--- | :--- | ---: | :--- |
| [AX-NemoChonk-Flash-422B-Pruned-FITQ](https://huggingface.co/karwin7664/AX-NemoChonk-Flash-422B-Pruned-FITQ) | 표준 (Standard) | `FITQ 1.0 (.fitq)` | `139.95 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [BX-NemoChonk-Flash-422B-Pruned-MXFP4](https://huggingface.co/karwin7664/BX-NemoChonk-Flash-422B-Pruned-MXFP4) | 표준 (Standard) | `MXFP4 MoE + Q8_0 Dense (GGUF)` | `193.24 GiB` | ⭐ `CUDAXceed`, `BlackwellXceed` · ✅ `AdaXceed`, `AmpereXceed`, `TuringXceed`, `VoltaXceed` |
| [VX-NemoChonk-Flash-422B-VTQ-mixed-160g](https://huggingface.co/karwin7664/VX-NemoChonk-Flash-422B-VTQ-mixed-160g) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | `140.69 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [AX-NemoChonk-Flash-422B-Uncensored-Pruned-FITQ](https://huggingface.co/karwin7664/AX-NemoChonk-Flash-422B-Uncensored-Pruned-FITQ) | Uncensored | `FITQ 1.0 (.fitq)` | `160.36 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-NemoChonk-Flash-422B-Uncensored-VTQ-mixed-160g](https://huggingface.co/karwin7664/VX-NemoChonk-Flash-422B-Uncensored-VTQ-mixed-160g) | Uncensored | `VTQ 1.0 (GGUF)` | `154.26 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| `karwin7664/BX-NemoChonk-Flash-422B-Uncensored-Pruned-MXFP4` (⏳ 업로드 중) | Uncensored | `MXFP4 MoE + Q8_0 Dense (GGUF)` | ⏳ 업로드 중 | ⭐ `CUDAXceed`, `BlackwellXceed` · ✅ `AdaXceed`, `AmpereXceed`, `TuringXceed`, `VoltaXceed` |

---

<a id="2-hy41-flash-220b"></a>
## 2. Hy4.1-flash (220B)

하이브리드 Gated-MLA + LatentMoE + 0-VRAM RAM Engram (`hy4`, 220B — Standard 및 Abliterated `Shared` + `VTQ`) — **8** (`4` 라이브 · `4` 업로드 중).

| Hugging Face 저장소 (`karwin7664`) | 유형 | 포맷 | 크기 (GiB) | 주력 및 호환 Xceed 엔진 |
| :--- | :--- | :--- | ---: | :--- |
| [VX-Hy4.1-flash-Shared](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Shared) | 공유 사이드카 | `Shared Sidecars (GGUF)` | `64.52 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| `karwin7664/VX-Hy4.1-flash-Abliterated-Shared` (⏳ 업로드 중) | 공유 사이드카 | `Shared Sidecars (GGUF)` | ⏳ 업로드 중 | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-Hy4.1-flash-VTQ-3.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-VTQ-3.1bpw) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | `61.84 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-Hy4.1-flash-VTQ-4.2bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-VTQ-4.2bpw) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | `79.14 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-Hy4.1-flash-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-VTQ-5.1bpw) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | `96.44 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| `karwin7664/VX-Hy4.1-flash-Abliterated-VTQ-3.1bpw` (⏳ 업로드 중) | Uncensored | `VTQ 1.0 (GGUF)` | ⏳ 업로드 중 | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| `karwin7664/VX-Hy4.1-flash-Abliterated-VTQ-4.2bpw` (⏳ 업로드 중) | Uncensored | `VTQ 1.0 (GGUF)` | ⏳ 업로드 중 | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| `karwin7664/VX-Hy4.1-flash-Abliterated-VTQ-5.1bpw` (⏳ 업로드 중) | Uncensored | `VTQ 1.0 (GGUF)` | ⏳ 업로드 중 | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |

---

<a id="3-deepseek-v41-flash-1214"></a>
## 3. DeepSeek-V4.1-Flash-1214

CED MoE + Engram + DSpark (`ds41` — `Shared`, `VTQ`, `FITQ 1.0`, `Engram-FITQ` 사이드카) — **8** (`8` 라이브).

| Hugging Face 저장소 (`karwin7664`) | 유형 | 포맷 | 크기 (GiB) | 주력 및 호환 Xceed 엔진 |
| :--- | :--- | :--- | ---: | :--- |
| [DeepSeek-V4.1-Flash-1214-Engram-FITQ-4.0bpw](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-Engram-FITQ-4.0bpw) | 공유 사이드카 | `FITQ 1.0 Engram Sidecar (.fitq)` | `92.99 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed` · ✅ `AdaXceed`, `BlackwellXceed`, `TuringXceed` |
| [VX-DeepSeek-V4.1-Flash-1214-Shared](https://huggingface.co/karwin7664/VX-DeepSeek-V4.1-Flash-1214-Shared) | 공유 사이드카 | `Shared Sidecars (GGUF)` | `189.74 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `AmpereXceed`, `AdaXceed`, `BlackwellXceed`, `TuringXceed` |
| [DeepSeek-V4.1-Flash-1214-FITQ-2.0bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-2.0bpw-tp4) | 표준 (Standard) | `FITQ 1.0 (.fitq)` | `185.02 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed` · ✅ `AdaXceed`, `BlackwellXceed`, `TuringXceed` |
| [DeepSeek-V4.1-Flash-1214-FITQ-2.5bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-2.5bpw-tp4) | 표준 (Standard) | `FITQ 1.0 (.fitq)` | `216.45 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed` · ✅ `AdaXceed`, `BlackwellXceed`, `TuringXceed` |
| [DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw-tp4) | 표준 (Standard) | `FITQ 1.0 (.fitq)` | `248.62 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed` · ✅ `AdaXceed`, `BlackwellXceed`, `TuringXceed` |
| [DeepSeek-V4.1-Flash-1214-FITQ-3.25bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.25bpw-tp4) | 표준 (Standard) | `FITQ 1.0 (.fitq)` | `264.70 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed` · ✅ `AdaXceed`, `BlackwellXceed`, `TuringXceed` |
| [DeepSeek-V4.1-Flash-1214-FITQ-3.5bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.5bpw-tp4) | 표준 (Standard) | `FITQ 1.0 (.fitq)` | `284.48 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed` · ✅ `AdaXceed`, `BlackwellXceed`, `TuringXceed` |
| [VX-DeepSeek-V4.1-Flash-1214-Uncensored-VTQ-T3](https://huggingface.co/karwin7664/VX-DeepSeek-V4.1-Flash-1214-Uncensored-VTQ-T3) | Uncensored | `VTQ 1.0 (GGUF)` | `212.97 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `AmpereXceed`, `AdaXceed`, `BlackwellXceed`, `TuringXceed` |

---

<a id="4-nemochonk-nano-95b"></a>
## 4. NemoChonk-Nano-95B

Mistral 5 Latent MoE (`mistral5`, 95B / 활성 7B — Preview 및 Uncensored, `VTQ`·`FITQ`·`MXFP4`) — **18** (`18` 라이브).

| Hugging Face 저장소 (`karwin7664`) | 유형 | 포맷 | 크기 (GiB) | 주력 및 호환 Xceed 엔진 |
| :--- | :--- | :--- | ---: | :--- |
| [NemoChonk-Nano-95B-A7B-Preview-FITQ-2.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-2.0bpw) | 표준 (Standard) | `FITQ 1.0 (.fitq)` | `25.27 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [NemoChonk-Nano-95B-A7B-Preview-FITQ-2.25bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-2.25bpw) | 표준 (Standard) | `FITQ 1.0 (.fitq)` | `27.87 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [NemoChonk-Nano-95B-A7B-Preview-FITQ-3.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-3.0bpw) | 표준 (Standard) | `FITQ 1.0 (.fitq)` | `36.02 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [NemoChonk-Nano-95B-A7B-Preview-FITQ-3.25bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-3.25bpw) | 표준 (Standard) | `FITQ 1.0 (.fitq)` | `38.74 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [NemoChonk-Nano-95B-A7B-Preview-FITQ-3.5bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-3.5bpw) | 표준 (Standard) | `FITQ 1.0 (.fitq)` | `41.46 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [NemoChonk-Nano-95B-A7B-Preview-FITQ-4.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-4.0bpw) | 표준 (Standard) | `FITQ 1.0 (.fitq)` | `47.02 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-NemoChonk-Nano-95B-VTQ-2.2bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-VTQ-2.2bpw) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | `31.45 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-NemoChonk-Nano-95B-VTQ-3.4bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-VTQ-3.4bpw) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | `45.04 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-NemoChonk-Nano-95B-VTQ-4.2bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-VTQ-4.2bpw) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | `53.20 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-NemoChonk-Nano-95B-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-VTQ-5.1bpw) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | `64.07 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [NemoChonk-Nano-95B-A7B-Uncensored-FITQ-2.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Uncensored-FITQ-2.0bpw) | Uncensored | `FITQ 1.0 (.fitq)` | `25.27 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [NemoChonk-Nano-95B-A7B-Uncensored-FITQ-3.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Uncensored-FITQ-3.0bpw) | Uncensored | `FITQ 1.0 (.fitq)` | `36.02 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [NemoChonk-Nano-95B-A7B-Uncensored-FITQ-4.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Uncensored-FITQ-4.0bpw) | Uncensored | `FITQ 1.0 (.fitq)` | `47.02 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [BX-NemoChonk-Nano-95B-Uncensored-MXFP4](https://huggingface.co/karwin7664/BX-NemoChonk-Nano-95B-Uncensored-MXFP4) | Uncensored | `MXFP4 MoE + Q8_0 Dense (GGUF)` | `54.56 GiB` | ⭐ `CUDAXceed`, `BlackwellXceed` · ✅ `AdaXceed`, `AmpereXceed`, `TuringXceed`, `VoltaXceed` |
| [VX-NemoChonk-Nano-95B-Uncensored-VTQ-2.2bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-Uncensored-VTQ-2.2bpw) | Uncensored | `VTQ 1.0 (GGUF)` | `31.45 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-NemoChonk-Nano-95B-Uncensored-VTQ-3.4bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-Uncensored-VTQ-3.4bpw) | Uncensored | `VTQ 1.0 (GGUF)` | `45.04 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-NemoChonk-Nano-95B-Uncensored-VTQ-4.2bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-Uncensored-VTQ-4.2bpw) | Uncensored | `VTQ 1.0 (GGUF)` | `53.20 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-NemoChonk-Nano-95B-Uncensored-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-Uncensored-VTQ-5.1bpw) | Uncensored | `VTQ 1.0 (GGUF)` | `64.07 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |

---

<a id="5-qwen38-flash-next-1257b--vx-p6"></a>
## 5. Qwen3.8-Flash-Next (125.7B / VX-P6)

하이브리드 GDN+QSA MoE (`qwen4exp`, 125.7B — `VTQ`, `FITQ-128`, `FITQ 1.0`, `NL3/NL4`, `Q8_0`, 표준 GGML 및 `DFlash2`/`DMTP` 드래프터) — **29** (`29` 라이브).

| Hugging Face 저장소 (`karwin7664`) | 유형 | 포맷 | 크기 (GiB) | 주력 및 호환 Xceed 엔진 |
| :--- | :--- | :--- | ---: | :--- |
| [Qwen3.8-Flash-Next-FITQ-3.25bpw-tp2](https://huggingface.co/karwin7664/Qwen3.8-Flash-Next-FITQ-3.25bpw-tp2) | 표준 (Standard) | `FITQ 1.0 (.fitq)` | `99.45 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-P6-NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-NL3-CNY256) | 표준 (Standard) | `NL3 Custom (GGUF)` | `80.29 GiB` | ⭐ `CUDAXceed` + 전체 5 MoE 포크 |
| [VX-P6-NL3-XXS](https://huggingface.co/karwin7664/VX-P6-NL3-XXS) | 표준 (Standard) | `NL3 Custom (GGUF)` | `71.90 GiB` | ⭐ `CUDAXceed` + 전체 5 MoE 포크 |
| [Qwen3.8-Flash-Next-Abliterated-BF16-FITQ-3.25bpw](https://huggingface.co/karwin7664/Qwen3.8-Flash-Next-Abliterated-BF16-FITQ-3.25bpw) | Uncensored | `FITQ 1.0 (.fitq)` | `99.45 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [Qwen3.8-Flash-Next-Abliterated-BF16-FITQ-80G-256k-bf16kv](https://huggingface.co/karwin7664/Qwen3.8-Flash-Next-Abliterated-BF16-FITQ-80G-256k-bf16kv) | Uncensored | `FITQ 1.0 (.fitq)` | `116.98 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-FITQ-2.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-2.2bpw) | Uncensored | `FITQ-128 (GGUF)` | `63.45 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-FITQ-2.8bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-2.8bpw) | Uncensored | `FITQ-128 (GGUF)` | `72.83 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-FITQ-3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.4bpw) | Uncensored | `FITQ-128 (GGUF)` | `79.86 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-FITQ-3.7bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.7bpw) | Uncensored | `FITQ-128 (GGUF)` | `84.54 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-FITQ-4.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-4.2bpw) | Uncensored | `FITQ-128 (GGUF)` | `91.58 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-FITQ-4.5bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-4.5bpw) | Uncensored | `FITQ-128 (GGUF)` | `96.26 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-FITQ-5.1bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-5.1bpw) | Uncensored | `FITQ-128 (GGUF)` | `105.64 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-T4-IQ4XS-IQ4NL](https://huggingface.co/karwin7664/VX-P6-Uncensored-T4-IQ4XS-IQ4NL) | Uncensored | `Mixed K/IQ Tier (GGUF)` | `94.37 GiB` | ⭐ `CUDAXceed` + 전체 5 MoE 포크 |
| [VX-P6-Uncensored-T5-Q5K-Q51](https://huggingface.co/karwin7664/VX-P6-Uncensored-T5-Q5K-Q51) | Uncensored | `Mixed K/IQ Tier (GGUF)` | `113.12 GiB` | ⭐ `CUDAXceed` + 전체 5 MoE 포크 |
| [VX-P6-Uncensored-T6-Q6K-Q80](https://huggingface.co/karwin7664/VX-P6-Uncensored-T6-Q6K-Q80) | Uncensored | `Mixed K/IQ Tier (GGUF)` | `134.94 GiB` | ⭐ `CUDAXceed` + 전체 5 MoE 포크 |
| [VX-P6-Uncensored-NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-CNY256) | Uncensored | `NL3 Custom (GGUF)` | `80.29 GiB` | ⭐ `CUDAXceed` + 전체 5 MoE 포크 |
| [VX-P6-Uncensored-NL3-XXS](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-XXS) | Uncensored | `NL3 Custom (GGUF)` | `71.90 GiB` | ⭐ `CUDAXceed` + 전체 5 MoE 포크 |
| [VX-P6-Uncensored-NL4](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL4) | Uncensored | `NL4 Custom (GGUF)` | `94.96 GiB` | ⭐ `CUDAXceed` + 전체 5 MoE 포크 |
| [VX-P6-Uncensored-Q8_0](https://huggingface.co/karwin7664/VX-P6-Uncensored-Q8_0) | Uncensored | `Q8_0 (GGUF)` | `153.10 GiB` | ⭐ `CUDAXceed` + 전체 5 MoE 포크 |
| [VX-P6-Uncensored-VTQ-2.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-2.2bpw) | Uncensored | `VTQ 1.0 (GGUF)` | `63.45 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-VTQ-2.8bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-2.8bpw) | Uncensored | `VTQ 1.0 (GGUF)` | `72.83 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-VTQ-3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-3.4bpw) | Uncensored | `VTQ 1.0 (GGUF)` | `79.86 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-VTQ-3.7bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-3.7bpw) | Uncensored | `VTQ 1.0 (GGUF)` | `84.54 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-VTQ-4.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-4.2bpw) | Uncensored | `VTQ 1.0 (GGUF)` | `91.58 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-VTQ-4.5bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-4.5bpw) | Uncensored | `VTQ 1.0 (GGUF)` | `96.26 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-5.1bpw) | Uncensored | `VTQ 1.0 (GGUF)` | `105.64 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [vx-p6-ko-dflash2-gen3](https://huggingface.co/karwin7664/vx-p6-ko-dflash2-gen3) | 드래프터 | `Speculative Drafter (DFlash2)` | `1.12 GiB` | ⭐ `CUDAXceed` + 전체 5 MoE 포크 |
| [vx-p6-ko-dmtp](https://huggingface.co/karwin7664/vx-p6-ko-dmtp) | 드래프터 | `Speculative Drafter (DMTP)` | `1.15 GiB` | ⭐ `CUDAXceed` + 전체 5 MoE 포크 |
| [vx-p6-ko-dmtp-b16](https://huggingface.co/karwin7664/vx-p6-ko-dmtp-b16) | 드래프터 | `Speculative Drafter (DMTP)` | `1.15 GiB` | ⭐ `CUDAXceed` + 전체 5 MoE 포크 |

---

<a id="6-qwen4-35b-a3b"></a>
## 6. Qwen4-35B-A3B

MoE (`qwen4exp`, 35B / 활성 3B — KO 및 Uncensored, `VTQ`·`FITQ-128`·`FITQ 1.0`·`Q8_0` 및 `DFlash2`/`DMTP` 드래프터) — **25** (`25` 라이브).

| Hugging Face 저장소 (`karwin7664`) | 유형 | 포맷 | 크기 (GiB) | 주력 및 호환 Xceed 엔진 |
| :--- | :--- | :--- | ---: | :--- |
| [VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw) | 표준 (Standard) | `FITQ-128 (GGUF)` | `22.34 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-FITQ-2.8bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-2.8bpw) | 표준 (Standard) | `FITQ-128 (GGUF)` | `24.84 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw) | 표준 (Standard) | `FITQ-128 (GGUF)` | `26.71 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-FITQ-3.7bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-3.7bpw) | 표준 (Standard) | `FITQ-128 (GGUF)` | `27.96 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw) | 표준 (Standard) | `FITQ-128 (GGUF)` | `29.84 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-FITQ-4.5bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-4.5bpw) | 표준 (Standard) | `FITQ-128 (GGUF)` | `31.09 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-FITQ-5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-5.1bpw) | 표준 (Standard) | `FITQ-128 (GGUF)` | `33.59 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-Q8_0](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-Q8_0) | 표준 (Standard) | `Q8_0 (GGUF)` | `46.24 GiB` | ⭐ `CUDAXceed` + 전체 5 MoE 포크 |
| [VX-Qwen4-35B-A3B-KO-VTQ-2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-2.2bpw) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | `22.34 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-VTQ-2.8bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-2.8bpw) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | `24.84 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-VTQ-3.4bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-3.4bpw) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | `26.71 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-VTQ-3.7bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-3.7bpw) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | `27.96 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-VTQ-4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-4.2bpw) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | `29.85 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-VTQ-4.5bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-4.5bpw) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | `31.10 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | `33.60 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [Qwen4-35B-A3B-Uncensored-FITQ-3.0bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ-3.0bpw) | Uncensored | `FITQ 1.0 (.fitq)` | `33.31 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [Qwen4-35B-A3B-Uncensored-FITQ-4.5bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ-4.5bpw) | Uncensored | `FITQ 1.0 (.fitq)` | `39.25 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-Uncensored-VTQ-2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-Uncensored-VTQ-2.2bpw) | Uncensored | `VTQ 1.0 (GGUF)` | `22.79 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-Uncensored-VTQ-3.4bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-Uncensored-VTQ-3.4bpw) | Uncensored | `VTQ 1.0 (GGUF)` | `27.16 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-Uncensored-VTQ-4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-Uncensored-VTQ-4.2bpw) | Uncensored | `VTQ 1.0 (GGUF)` | `30.30 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-Uncensored-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-Uncensored-VTQ-5.1bpw) | Uncensored | `VTQ 1.0 (GGUF)` | `34.05 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [Qwen4-35B-A3B-KO-DFlash2-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16) | 드래프터 | `Speculative Drafter (DFlash2)` | `0.74 GiB` | ⭐ `CUDAXceed` + 전체 5 MoE 포크 |
| [Qwen4-35B-A3B-KO-DMTP-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-B16) | 드래프터 | `Speculative Drafter (DMTP)` | `0.75 GiB` | ⭐ `CUDAXceed` + 전체 5 MoE 포크 |
| [Qwen4-35B-A3B-KO-DMTP-v3](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-v3) | 드래프터 | `Speculative Drafter (DMTP)` | `0.75 GiB` | ⭐ `CUDAXceed` + 전체 5 MoE 포크 |
| [Qwen4-35B-A3B-KO-DMTP-v4](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-v4) | 드래프터 | `Speculative Drafter (DMTP)` | `0.75 GiB` | ⭐ `CUDAXceed` + 전체 5 MoE 포크 |

---

<a id="7-gemma-4-26b-a4b-moe"></a>
## 7. Gemma-4-26B-A4B (MoE)

SWA+Global MoE (`gemma4`, 26B / 활성 4B — Standard, Uncensored 및 Heretic `FITQ 1.0`) — **5** (`5` 라이브).

| Hugging Face 저장소 (`karwin7664`) | 유형 | 포맷 | 크기 (GiB) | 주력 및 호환 Xceed 엔진 |
| :--- | :--- | :--- | ---: | :--- |
| [gemma-4-26B-A4B-FITQ-3.25bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-FITQ-3.25bpw) | 표준 (Standard) | `FITQ 1.0 (.fitq)` | `11.29 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `TuringXceed`, `AdaXceed` · ✅ `VoltaXceed`, `BlackwellXceed` |
| [gemma-4-26B-A4B-it-FITQ-4.5bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-it-FITQ-4.5bpw) | 표준 (Standard) | `FITQ 1.0 (.fitq)` | `14.85 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `TuringXceed`, `AdaXceed` · ✅ `VoltaXceed`, `BlackwellXceed` |
| [gemma-4-26B-A4B-it-uncensored-FITQ-3.25bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-it-uncensored-FITQ-3.25bpw) | Uncensored | `FITQ 1.0 (.fitq)` | `11.29 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `TuringXceed`, `AdaXceed` · ✅ `VoltaXceed`, `BlackwellXceed` |
| [gemma-4-26b-a4b-it-heretic-FITQ-4.5bpw](https://huggingface.co/karwin7664/gemma-4-26b-a4b-it-heretic-FITQ-4.5bpw) | Uncensored | `FITQ 1.0 (.fitq)` | `14.84 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `TuringXceed`, `AdaXceed` · ✅ `VoltaXceed`, `BlackwellXceed` |
| [gemma-4-26B-A4B-it-uncensored-FITQ-4.5bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-it-uncensored-FITQ-4.5bpw) | Uncensored | `FITQ 1.0 (.fitq)` | `14.85 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `TuringXceed`, `AdaXceed` · ✅ `VoltaXceed`, `BlackwellXceed` |

---

<a id="8-universal-dense--vlm"></a>
## 8. 범용 Dense & VLM

`Muse-Glimmer-1.5-30B`, `Gemma-4-31B-it` / `G4-MeroMero-31B`, `Gemma-4-12B-it`, `Llama-3.3-70B-Instruct`, `Qwen3-32B` — `VX-* VTQ`, `AX-* FITQ`, `AX-* NVFP4`, `BX-* NVFP4/Win12G/Win16G` (Standard 및 Uncensored) — **48** (`48` 라이브).

### 8.1 Muse-Glimmer-1.5-30B (18)

| Hugging Face 저장소 (`karwin7664`) | 유형 | 포맷 | 크기 (GiB) | 주력 및 호환 Xceed 엔진 |
| :--- | :--- | :--- | ---: | :--- |
| [Muse-Glimmer-1.5-30B-FITQ-3.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-3.5bpw) | 표준 (Standard) | `FITQ 1.0 (.fitq)` | `15.97 GiB` | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 전체 5 Dense + 5 MoE 포크 |
| [Muse-Glimmer-1.5-30B-FITQ-4.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw) | 표준 (Standard) | `FITQ 1.0 (.fitq)` | `18.90 GiB` | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 전체 5 Dense + 5 MoE 포크 |
| [Muse-Glimmer-1.5-30B-FITQ-5.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-5.5bpw) | 표준 (Standard) | `FITQ 1.0 (.fitq)` | `21.83 GiB` | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 전체 5 Dense + 5 MoE 포크 |
| [Muse-Glimmer-1.5-30B-FITQ-16G-32k](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-16G-32k) | 표준 (Standard) | `FITQ 1.0 (.fitq)` | `14.29 GiB` | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 전체 5 Dense + 5 MoE 포크 |
| [AX-Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/karwin7664/AX-Muse-Glimmer-1.5-30B-NVFP4) | 표준 (Standard) | `NVFP4 (Pure QAT GGUF)` | `14.61 GiB` | ⭐ `CUDAXceed`, `AdaXceed-Dense` · ✅ `BlackwellXceed-Dense`, `AdaXceed`, `BlackwellXceed` |
| [BX-Muse-Glimmer-1.5-30B-Win12G-NVFP4-VTQ](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win12G-NVFP4-VTQ) | 표준 (Standard) | `NVFP4 + VTQ 1.0 Hybrid (GGUF)` | `21.23 GiB` | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `BlackwellXceed`, `AdaXceed` |
| [BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ) | 표준 (Standard) | `NVFP4 + VTQ 1.0 Hybrid (GGUF)` | `17.01 GiB` | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `BlackwellXceed`, `AdaXceed` |
| [VX-Muse-Glimmer-1.5-30B-VTQ-3.6bpw](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-3.6bpw) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | `15.24 GiB` | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ 전체 5 Dense + 5 MoE 포크 |
| [VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | `16.86 GiB` | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ 전체 5 Dense + 5 MoE 포크 |
| [VX-Muse-Glimmer-1.5-30B-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-5.1bpw) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | `20.11 GiB` | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ 전체 5 Dense + 5 MoE 포크 |
| [Muse-Glimmer-1.5-30B-Uncensored-FITQ-3.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-3.5bpw) | Uncensored | `FITQ 1.0 (.fitq)` | `15.97 GiB` | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 전체 5 Dense + 5 MoE 포크 |
| [Muse-Glimmer-1.5-30B-Uncensored-FITQ-4.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-4.5bpw) | Uncensored | `FITQ 1.0 (.fitq)` | `18.90 GiB` | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 전체 5 Dense + 5 MoE 포크 |
| [Muse-Glimmer-1.5-30B-Uncensored-FITQ-5.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-5.5bpw) | Uncensored | `FITQ 1.0 (.fitq)` | `21.83 GiB` | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 전체 5 Dense + 5 MoE 포크 |
| [Muse-Glimmer-1.5-30B-Uncensored-FITQ-16G-32k](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-16G-32k) | Uncensored | `FITQ 1.0 (.fitq)` | `14.29 GiB` | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 전체 5 Dense + 5 MoE 포크 |
| [AX-Muse-Glimmer-1.5-30B-Uncensored-NVFP4](https://huggingface.co/karwin7664/AX-Muse-Glimmer-1.5-30B-Uncensored-NVFP4) | Uncensored | `NVFP4 (Pure QAT GGUF)` | `14.61 GiB` | ⭐ `CUDAXceed`, `AdaXceed-Dense` · ✅ `BlackwellXceed-Dense`, `AdaXceed`, `BlackwellXceed` |
| [BX-Muse-Glimmer-1.5-30B-Uncensored-Win12G-NVFP4-VTQ](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win12G-NVFP4-VTQ) | Uncensored | `NVFP4 + VTQ 1.0 Hybrid (GGUF)` | `21.23 GiB` | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `BlackwellXceed`, `AdaXceed` |
| [BX-Muse-Glimmer-1.5-30B-Uncensored-Win16G-NVFP4-VTQ](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win16G-NVFP4-VTQ) | Uncensored | `NVFP4 + VTQ 1.0 Hybrid (GGUF)` | `17.01 GiB` | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `BlackwellXceed`, `AdaXceed` |
| [VX-Muse-Glimmer-1.5-30B-Uncensored-VTQ](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-Uncensored-VTQ) | Uncensored | `VTQ 1.0 (GGUF)` | `45.27 GiB` | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ 전체 5 Dense + 5 MoE 포크 |

### 8.2 Gemma-4-31B-it & G4-MeroMero-31B (11)

| Hugging Face 저장소 (`karwin7664`) | 유형 | 포맷 | 크기 (GiB) | 주력 및 호환 Xceed 엔진 |
| :--- | :--- | :--- | ---: | :--- |
| [AX-Gemma-4-31B-it-FITQ](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-FITQ) | 표준 (Standard) | `FITQ (GGUF)` | `26.53 GiB` | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 전체 5 Dense + 5 MoE 포크 |
| [BX-Gemma-4-31B-it-NVFP4-VTQ](https://huggingface.co/karwin7664/BX-Gemma-4-31B-it-NVFP4-VTQ) | 표준 (Standard) | `NVFP4 + VTQ 1.0 Hybrid (GGUF)` | `31.62 GiB` | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `BlackwellXceed`, `AdaXceed` |
| [VX-Gemma-4-31B-it-VTQ](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-VTQ) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | `27.54 GiB` | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ 전체 5 Dense + 5 MoE 포크 |
| [BX-Gemma-4-31B-Win12G-DFlash-VTQ](https://huggingface.co/karwin7664/BX-Gemma-4-31B-Win12G-DFlash-VTQ) | 표준 (Standard) | `VTQ 1.0 + DFlash (GGUF)` | `12.70 GiB` | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `BlackwellXceed`, `AdaXceed` |
| [BX-Gemma-4-31B-Win16G-DFlash-VTQ](https://huggingface.co/karwin7664/BX-Gemma-4-31B-Win16G-DFlash-VTQ) | 표준 (Standard) | `VTQ 1.0 + DFlash (GGUF)` | `14.40 GiB` | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `BlackwellXceed`, `AdaXceed` |
| [G4-MeroMero-31B-FITQ-3.25bpw](https://huggingface.co/karwin7664/G4-MeroMero-31B-FITQ-3.25bpw) | 파인튜닝 | `FITQ 1.0 (.fitq)` | `14.31 GiB` | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 전체 5 Dense + 5 MoE 포크 |
| [G4-MeroMero-v2-31B-FITQ-3.25bpw](https://huggingface.co/karwin7664/G4-MeroMero-v2-31B-FITQ-3.25bpw) | 파인튜닝 | `FITQ 1.0 (.fitq)` | `14.31 GiB` | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 전체 5 Dense + 5 MoE 포크 |
| [G4-MeroMero-v2-31B-FITQ-4.5bpw-tp2](https://huggingface.co/karwin7664/G4-MeroMero-v2-31B-FITQ-4.5bpw-tp2) | 파인튜닝 | `FITQ 1.0 (.fitq)` | `18.57 GiB` | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 전체 5 Dense + 5 MoE 포크 |
| [AX-Gemma-4-31B-it-Uncensored-FITQ](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-Uncensored-FITQ) | Uncensored | `FITQ (GGUF)` | `26.53 GiB` | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 전체 5 Dense + 5 MoE 포크 |
| [BX-Gemma-4-31B-it-Uncensored-NVFP4-VTQ](https://huggingface.co/karwin7664/BX-Gemma-4-31B-it-Uncensored-NVFP4-VTQ) | Uncensored | `NVFP4 + VTQ 1.0 Hybrid (GGUF)` | `31.62 GiB` | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `BlackwellXceed`, `AdaXceed` |
| [VX-Gemma-4-31B-it-Uncensored-VTQ](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-Uncensored-VTQ) | Uncensored | `VTQ 1.0 (GGUF)` | `27.54 GiB` | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ 전체 5 Dense + 5 MoE 포크 |

### 8.3 Gemma-4-12B-it (7)

| Hugging Face 저장소 (`karwin7664`) | 유형 | 포맷 | 크기 (GiB) | 주력 및 호환 Xceed 엔진 |
| :--- | :--- | :--- | ---: | :--- |
| [AX-Gemma-4-12B-it-FITQ](https://huggingface.co/karwin7664/AX-Gemma-4-12B-it-FITQ) | 표준 (Standard) | `FITQ (GGUF)` | `13.20 GiB` | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 전체 5 Dense + 5 MoE 포크 |
| [gemma-4-12B-it-FITQ-sm70-16G-32k](https://huggingface.co/karwin7664/gemma-4-12B-it-FITQ-sm70-16G-32k) | 표준 (Standard) | `FITQ 1.0 (.fitq)` | `10.13 GiB` | ⭐ `CUDAXceed`, `VoltaXceed-Dense`, `AmpereXceed-Dense` · ✅ 전체 5 Dense + 5 MoE 포크 |
| [BX-Gemma-4-12B-it-NVFP4](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-NVFP4) | 표준 (Standard) | `NVFP4 (GGUF)` | `6.64 GiB` | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `BlackwellXceed`, `AdaXceed` |
| [VX-Gemma-4-12B-it-VTQ](https://huggingface.co/karwin7664/VX-Gemma-4-12B-it-VTQ) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | `13.20 GiB` | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ 전체 5 Dense + 5 MoE 포크 |
| [AX-Gemma-4-12B-it-Uncensored-FITQ](https://huggingface.co/karwin7664/AX-Gemma-4-12B-it-Uncensored-FITQ) | Uncensored | `FITQ (GGUF)` | `13.20 GiB` | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 전체 5 Dense + 5 MoE 포크 |
| [BX-Gemma-4-12B-it-Uncensored-NVFP4](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-Uncensored-NVFP4) | Uncensored | `NVFP4 (GGUF)` | `6.64 GiB` | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `BlackwellXceed`, `AdaXceed` |
| [VX-Gemma-4-12B-it-Uncensored-VTQ](https://huggingface.co/karwin7664/VX-Gemma-4-12B-it-Uncensored-VTQ) | Uncensored | `VTQ 1.0 (GGUF)` | `13.20 GiB` | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ 전체 5 Dense + 5 MoE 포크 |

### 8.4 Llama-3.3-70B-Instruct (6)

| Hugging Face 저장소 (`karwin7664`) | 유형 | 포맷 | 크기 (GiB) | 주력 및 호환 Xceed 엔진 |
| :--- | :--- | :--- | ---: | :--- |
| [AX-Llama-3.3-70B-Instruct-FITQ](https://huggingface.co/karwin7664/AX-Llama-3.3-70B-Instruct-FITQ) | 표준 (Standard) | `FITQ (GGUF)` | `57.84 GiB` | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 전체 5 Dense + 5 MoE 포크 |
| [BX-Llama-3.3-70B-Instruct-NVFP4-VTQ](https://huggingface.co/karwin7664/BX-Llama-3.3-70B-Instruct-NVFP4-VTQ) | 표준 (Standard) | `NVFP4 + VTQ 1.0 Hybrid (GGUF)` | `65.58 GiB` | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `BlackwellXceed`, `AdaXceed` |
| [VX-Llama-3.3-70B-Instruct-VTQ](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-VTQ) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | `61.12 GiB` | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ 전체 5 Dense + 5 MoE 포크 |
| [AX-Llama-3.3-70B-Instruct-Uncensored-FITQ](https://huggingface.co/karwin7664/AX-Llama-3.3-70B-Instruct-Uncensored-FITQ) | Uncensored | `FITQ (GGUF)` | `57.84 GiB` | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 전체 5 Dense + 5 MoE 포크 |
| [BX-Llama-3.3-70B-Instruct-Uncensored-NVFP4-VTQ](https://huggingface.co/karwin7664/BX-Llama-3.3-70B-Instruct-Uncensored-NVFP4-VTQ) | Uncensored | `NVFP4 + VTQ 1.0 Hybrid (GGUF)` | `65.58 GiB` | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `BlackwellXceed`, `AdaXceed` |
| [VX-Llama-3.3-70B-Instruct-Uncensored-VTQ](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-Uncensored-VTQ) | Uncensored | `VTQ 1.0 (GGUF)` | `61.12 GiB` | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ 전체 5 Dense + 5 MoE 포크 |

### 8.5 Qwen3-32B (6)

| Hugging Face 저장소 (`karwin7664`) | 유형 | 포맷 | 크기 (GiB) | 주력 및 호환 Xceed 엔진 |
| :--- | :--- | :--- | ---: | :--- |
| [AX-Qwen3-32B-FITQ](https://huggingface.co/karwin7664/AX-Qwen3-32B-FITQ) | 표준 (Standard) | `FITQ (GGUF)` | `28.26 GiB` | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 전체 5 Dense + 5 MoE 포크 |
| [BX-Qwen3-32B-NVFP4-VTQ](https://huggingface.co/karwin7664/BX-Qwen3-32B-NVFP4-VTQ) | 표준 (Standard) | `NVFP4 + VTQ 1.0 Hybrid (GGUF)` | `31.98 GiB` | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `BlackwellXceed`, `AdaXceed` |
| [VX-Qwen3-32B-VTQ](https://huggingface.co/karwin7664/VX-Qwen3-32B-VTQ) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | `29.73 GiB` | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ 전체 5 Dense + 5 MoE 포크 |
| [AX-Qwen3-32B-Uncensored-FITQ](https://huggingface.co/karwin7664/AX-Qwen3-32B-Uncensored-FITQ) | Uncensored | `FITQ (GGUF)` | `28.26 GiB` | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 전체 5 Dense + 5 MoE 포크 |
| [BX-Qwen3-32B-Uncensored-NVFP4-VTQ](https://huggingface.co/karwin7664/BX-Qwen3-32B-Uncensored-NVFP4-VTQ) | Uncensored | `NVFP4 + VTQ 1.0 Hybrid (GGUF)` | `31.98 GiB` | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `BlackwellXceed`, `AdaXceed` |
| [VX-Qwen3-32B-Uncensored-VTQ](https://huggingface.co/karwin7664/VX-Qwen3-32B-Uncensored-VTQ) | Uncensored | `VTQ 1.0 (GGUF)` | `29.73 GiB` | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ 전체 5 Dense + 5 MoE 포크 |

---

## 카탈로그 갱신 및 검증

이 4개국어 카탈로그와 44개 GitHub README(`CUDAXceed` + 10개 포크)는 `scripts/sync_hf_catalog.py`로 결정론적 생성되며 Hugging Face 모델 카드와 양방향 동기화됩니다:

```bash
# Refresh directly from Hugging Face API and update CUDAXceed + 10 forks
python scripts/sync_hf_catalog.py --fetch-live --sync-github --cudaxceed-root . --fanout-root ../fanout

# Verify all 44 GitHub READMEs + 4-language docs/MODELS*.md + live Hugging Face model cards
python scripts/sync_hf_catalog.py --fetch-live --verify-github --cudaxceed-root . --fanout-root ../fanout
python scripts/sync_hf_catalog.py --verify-hf
```
