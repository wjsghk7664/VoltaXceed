# VoltaXceed

<!-- XCEED-HUB-BANNER-V1 -->
> 🚀 **통합 본진 `CUDAXceed v1.2.1` 출시:** 이 세대 특화 포크는 6개 네이티브 아키텍처(`sm_70..sm_121a` + `sm_61`) 통합 엔진 **[CUDAXceed](https://github.com/wjsghk7664/CUDAXceed)**에서 빌드됩니다. **[본진 Star & Watch](https://github.com/wjsghk7664/CUDAXceed)** · [인터랙티브 셋업 허브](https://wjsghk7664.github.io/CUDAXceed/) · [XceedSimulator](https://karwin7664-xceed-simulator.static.hf.space) · [Discussions](https://github.com/wjsghk7664/CUDAXceed/discussions) · [후원하기](https://github.com/sponsors/wjsghk7664)


<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>한국어</strong> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Version-v1.1.0-10B981.svg" alt="Version: v1.1.0" />
  <img src="https://img.shields.io/badge/Arch-Volta%20(sm_70)-76B900.svg" alt="Volta sm_70" />
  <img src="https://img.shields.io/badge/Scope-MoE%20%2B%20Dense-0D9488.svg" alt="Scope" />
  <img src="https://img.shields.io/badge/Upstream-CUDAXceed%20v1.1.0-2563EB.svg" alt="Upstream CUDAXceed v1.1.0" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-F59E0B.svg" alt="License: MIT" /></a>
</p>

업스트림 **[CUDAXceed v1.1.0](https://github.com/wjsghk7664/CUDAXceed)**에서 결정론적으로 추출된 아키텍처 특화 파생 저장소입니다(`CX_ARCH_PACKS=volta;portable`, `CX_MODEL_SCOPE=all`).

> [!NOTE]
> **`v1.1.0` + `XQ v2.2` 정식 반영**: 네이티브 **`FITQ 2.0`**(`Container v2`, 15-code trellis, Plain8, Block-128 A8, 8-way AVX2 CPU 오프로드) 및 **`XQ v2.2`**(`VXQ v2.1`/`ATXQ v2`/`TXQ v1`), **40-GPU Silicon Atlas Wave 1–4**, **Hopper `sm_90a`** 12-포크 생태계, 커뮤니티 PR(`#16`, `#17`, `#18`, `#19`, `VoltaXceed#76`)이 `CUDAXceed` 및 12개 아키텍처 포크 전체에 반영되었습니다.

---

## 아키텍처 핵심 특징

- **Volta `sm_70` 네이티브 PTX/SASS 특화**: `HMMA.884` 텐서 코어 프리필/디코드, DirectRegBook `VTQ 1.0`, 제로-스필 `ptxas` 감사, 6× V100 NV2/PCIe `Lamport Hier-6` 콜렉티브.
- **프론티어 MoE/하이브리드 + 범용 Dense/VLM 통합 스위트**: `Hy4.1-flash`(`220B`), `DeepSeek-V4.1-Flash`, `NemoChonk-Flash-422B`, `Qwen4-35B-A3B`, `VX-P6-120B` 및 Dense/VLM(`Muse-Glimmer-1.5-30B`, `Gemma 4 12B/31B`)을 단일 `vx` CLI로 실행.
- **3-Tier `VRAM ↔ RAM ↔ NVMe` & 무손실 추측 디코딩**: Zero-swap 멀티-GPU 오프로드, `DFly2.1` / `DSpark` / `DFlash-2` / `Native MTP`, OpenAI / Anthropic / Responses / Ollama HTTP 서빙.

---

## 저장소 프로필

| 항목 | 사양 |
| :--- | :--- |
| **릴리즈 버전** | **`v1.1.0`** (`CUDAXceed` main `FITQ 2.0` · `XQ v2.2` · PR #18/#19 동기화) |
| **타깃 아키텍처** | **Volta (`sm_70`)** — Tesla V100 SXM2/PCIe (16GB / 32GB), Titan V |
| **모델 범위** | **풀 MoE/하이브리드 + 범용 Dense/VLM** (`Hy4.1-flash`, `Qwen4`, `Mistral 5`, `Gemma 4`, `DeepSeek-V4.1`, `Muse-Glimmer`, `Llama 3.3`, `Qwen 3`) |
| **CMake 축** | `CX_ARCH_PACKS=volta;portable` · `CX_MODEL_SCOPE=all` |
| **출력 바이너리** | `vx`, `vx-serve`, `vx-prefill`, `vx-spec`, `vx-tier` |
| **CUDA 툴킷** | CUDA 12.8 / 12.9 |
| **자매 포크 저장소** | **VoltaXceed-Dense** |
| **양자화 코덱 (`v1.1.0`)** | VTQ 1.0 (`HMMA.884` DirectRegBook), FITQ 1.0 / FITQ-128, 30+ GGUF + **`FITQ 2.0`**, **`XQ v2.2`** |

---

## 빠른 시작

### 1. 빌드 및 테스트

```bash
# CUDA build (sm_70 profile pre-activated via fork/profile.cmake, -Werror)
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_WERROR=ON
cmake --build build-cuda -j

# Host-only unit tests (30/30 CTests, no GPU required)
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF -DVX_WERROR=ON
cmake --build build-host -j && ctest --test-dir build-host --output-on-failure
```

### 2. 실행 및 서빙

```bash
# Verify compiled Architecture x Model matrix & GPU kernel self-checks (0 failures expected)
./build-cuda/vx arch-matrix --live
./build-cuda/vx gpu-kcheck --synthetic
./build-cuda/vx dense kcheck

# Probe GPUs & inspect VRAM/offload plan
./build-cuda/vx probe
./build-cuda/vx plan /path/to/model-00001.gguf --notice

# OpenAI / Anthropic / Responses / Ollama HTTP server (lossless default + DFlash2)
VX_DFLASH2_MODEL=./models/drafter_dflash2 \
  ./build-cuda/vx serve /path/to/model-00001.gguf --stages auto --lang-guard auto --host 127.0.0.1 --port 8080

# TTFT-separated pure prefill benchmark (opt-in hi-throughput prefill kernels)
./build-cuda/vx-prefill prefill /path/to/model-00001.gguf \
  --prompts benchmarks/prompts/qwen38_flash_next/en_16k.tok \
  --kv f16 --context 16384 --opt-in pf_hi,pf_far --bench 4

# Optional: explicit kernel opt-in/disable examples
./build-cuda/vx serve /path/to/model-00001.gguf --opt-in hobbit --disable */dense2 --port 8080
```

---

## 실측 물리 벤치마크 (`v1.0.0`)

아래 모든 수치는 동결된 `CUDAXceed v1.0.0` 캠페인에서 정격 TDP 물리 **Volta (`sm_70`)** 하드웨어로 직접 실측한 원문 그대로이며, TensorFold `sparkDash`(EN) + `sparkDash-KO`(KO), TTFT 분리 `vx-prefill`, 워밍업 제외 Best-of-3(`--reps 4`), 엄격 무손실 검증(`--no-relax`)을 준수합니다.

### Volta (`sm_70`) — 1x Tesla V100 (SXM2 16GB 300W / PCIe 32GB 250W)

| 모델 | 양자화 및 배치 | 순수 프리필 (`tok/s`) | 무손실 RAW 디코드 (`T=0.0`, `tok/s`) | 무손실 추측 디코드 (`T=0.0`, `tok/s` & `E[τ]`) | 멀티유저 서빙 (`tok/s`) | C1 → 최종 / 수렴 실증 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Muse-Glimmer-1.5-30B`** | VTQ T3.5 (~3.5 bpw, V100-SXM2-16GB 300W) | — | mean `41.89` / max `42.50` (10p) | DFlash2 (Lossless): mean `192.72` / max `322.72`, E[τ] mean 9.69 / max 15.94 | — | RAW `25.33→41.89` (1.65×); Spec `146.80→192.72` (1.31×) |
| **`Muse-Glimmer-1.5-30B`** | VTQ T4 (4.0 bpw, V100-PCIE-32GB 250W, int8 KV) | 4K: `1,351.4` / 16K: `1,265.4` / 32K: `1,100.1` | EN Struct `36.26` | DFlash2 (Lossless): mean `180.38` / max `339.94`, E[τ] mean 9.25 / max 15.94 | C=4 `186.32 → 330.51`; C=16 agg `420.29` / pure `544.76` | — |
| **`VX-P6-120B (MoE)`** | VTQ 3.4 bpw (V100-PCIE-32GB 250W, f16 KV) | 4K: `898.8` / 16K: `857.5` / 32K: `840.0` | EN Struct `35.70` / EN Code `40.52` | DFlash2 (Lossless): mean `56.84` / max `77.02`, E[τ] mean 6.32 / max 11.09 | — | C1 P0 hang fixed |
| **`Qwen4-35B-A3B`** | FITQ 4.2 bpw (V100-PCIE-32GB 250W) | 4K: `3,937.8` | — | — | C=1 `328.80` · C=16 steady `809.59` / overlap `891.61` | — |

### Volta (`sm_70`) — 6x Tesla V100 SXM2 16GB (96 GiB HBM2, NV2 4-GPU + 2 PCIe, Dual EPYC 7452 1 TiB RAM)

| 모델 | 양자화 및 배치 | 순수 프리필 (`tok/s`) | 무손실 RAW 디코드 (`T=0.0`, `tok/s`) | 무손실 추측 디코드 (`T=0.0`, `tok/s` & `E[τ]`) | 멀티유저 서빙 (`tok/s`) | C1 → 최종 / 수렴 실증 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`DeepSeek-V4.1-Flash-1214`** | VTQ-T3 + Engram-FP8 + DSpark (Zero-Swap Offload) | 4K: `855.2` / 16K: `1,100.3` / 32K: `1,141.1` | mean `47.65` / max `73.21` (10p) | DSpark (Lossless): mean `109.66` / max `148.10`, E[τ] mean 5.70 / max 6.83 | — | 4K PF `749.5→855.2` (1.14×); Spec `97.66→109.66` (1.12×) |
| **`NemoChonk-Flash-422B-Pruned`** | VTQ-mixed + Native MTP (Zero-Swap Offload) | 4K: `1,393.9` / 16K: `1,391.9` / 32K: `1,396.4` | mean `53.25` / max `66.74` (10p) | Native MTP (Lossless): mean `64.89` / max `121.85`, E[τ] mean 2.95 / max 3.96 | — | 4K PF `390.1→1,393.9` (3.57×); RAW `29.85→53.25` (1.78×); Spec `45.04→64.89` (1.44×) |
| **`Hy4.1-flash (220B MoE)`** | VTQ 3.1 bpw (100% HBM2 Experts + 0-VRAM Engram RAM) | 4K: `1,741.8` / 8K: `1,656.2` / 16K: `1,585.3` / 32K: `1,488.6` | mean `85.47` / max `87.55` (10p) | DFly2.1 (Lossless): mean `130.46` / max `180.91`, E[τ] mean 3.51 / max 5.77 | — | 4K PF `111.1→1,741.8` (15.68×); RAW `14.88→85.47` (5.74×); Spec `19.66→130.46` (6.64×); `CUPTI dropped=0` |

### `Hy4.1-flash` (`220B MoE`): 멀티-리그 스케일링 (Volta & Ampere)

| 구성 및 하드웨어 | 8K 순수 프리필 (`tok/s`) | 무손실 RAW 디코드 (`T=0.0`, `tok/s`) | 무손실 DFly2.1 투기 디코드 (`평균 / 최고 tok/s`) |
| :--- | ---: | ---: | ---: |
| CUDAXceed v1.0.0 (6x V100 SXM2 16GB sm_70, 2017 Volta) | **`1,656.2`** | **`85.47`** | `130.46` / **`180.91`** (E[τ]=3.51) |
| CUDAXceed v1.0.0 (1x A100 SXM4 80GB sm_80) | **`2,400.7`** | **`75.80`** | `101.05` / **`157.11`** |
| CUDAXceed v1.0.0 (2x A100 SXM4 80GB NV12 sm_80) | **`3,889.5`** | **`94.59`** | `137.55` / **`217.53`** |

---

## 검증 및 릴리즈 게이트 요약

| 검증 게이트 | 검증 결과 |
| :--- | :--- |
| **업스트림 Linux 6-아키텍처 CUDA 12.9 (`-DVX_WERROR=ON`)** | **247/247 타깃**, 0 오류, 0 경고, **30/30 CTest**, `119,938` 커널 (`>64 KiB` 정적 SMEM `0`건) |
| **Windows MSVC 19.44 `/W4 /WX` + CUDA 12.9** | **236/236 타깃**, 0 오류, 0 경고, **30/30 CTest** |
| **3-Lane 실사용 E2E QA (`0 failed`)** | **178/178 통과**: Lane A Mock (`39/39`), Lane B 실장비 V100 (`48/48` + `44/44`), Lane C 실장비 Win11 RTX 3060 WDDM (`47/47`) |
| **Codex PR 리뷰 게이트 v2.1 (`gpt-6.3-astra`)** | 3라운드 상한 리뷰 + 최종 P1 5건 종결 및 자가감사 → **`P0=0 / P1=0`** |
| **라이선스 및 저작권 표기** | **MIT 라이선스** ([LICENSE](LICENSE)) + [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) + 금지 라이선스 스캔 **0건** |

---

<!-- XCEED_HF_MODELS_START -->
## 사전 양자화 Hugging Face 모델 (`karwin7664`)

**VoltaXceed**는 Hugging Face [**`karwin7664`**](https://huggingface.co/karwin7664)의 호환 체크포인트 **144**종(**144**종 라이브 + **0**종 업로드 중, 이 아키텍처 주력 타깃 **96**종, `src/arch/execution_tier.h` 기준)을 지원합니다. 업로드 중인 저장소는 게시 완료 전까지 404 방지를 위해 백틱으로 표기합니다.

| 모델 패밀리 | 체크포인트 | 실행 계층 | 주력 / 권장 및 호환 체크포인트 (`karwin7664`) |
| :--- | :--- | :--- | :--- |
| [**NemoChonk-Flash-422B**](docs/MODELS.ko.md#1-nemochonk-flash-422b) | **6** (`6` 라이브) | ⭐ 네이티브 특화 | **표준**: ⭐ **[AX-FITQ](https://huggingface.co/karwin7664/AX-NemoChonk-Flash-422B-Pruned-FITQ)** · ⭐ **[VX-VTQ mixed-160g](https://huggingface.co/karwin7664/VX-NemoChonk-Flash-422B-VTQ-mixed-160g)** · [BX-MXFP4](https://huggingface.co/karwin7664/BX-NemoChonk-Flash-422B-Pruned-MXFP4)<br>**Uncensored**: ⭐ **[AX-FITQ](https://huggingface.co/karwin7664/AX-NemoChonk-Flash-422B-Uncensored-Pruned-FITQ)** · ⭐ **[VX-VTQ mixed-160g](https://huggingface.co/karwin7664/VX-NemoChonk-Flash-422B-Uncensored-VTQ-mixed-160g)** · [BX-MXFP4](https://huggingface.co/karwin7664/BX-NemoChonk-Flash-422B-Uncensored-Pruned-MXFP4) |
| [**Hy4.1-flash (220B)**](docs/MODELS.ko.md#2-hy41-flash-220b) | **8** (`8` 라이브) | ⭐ 네이티브 특화 | **공유 / Engram**: ⭐ **[Shared](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-Shared)** · ⭐ **[Shared](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Shared)**<br>**표준**: ⭐ **[VTQ 3.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-VTQ-3.1bpw)** · ⭐ **[VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-VTQ-4.2bpw)** · ⭐ **[VTQ 5.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-VTQ-5.1bpw)**<br>**Uncensored**: ⭐ **[VTQ 3.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-VTQ-3.1bpw)** · ⭐ **[VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-VTQ-4.2bpw)** · ⭐ **[VTQ 5.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-VTQ-5.1bpw)** |
| [**DeepSeek-V4.1-Flash-1214**](docs/MODELS.ko.md#3-deepseek-v41-flash-1214) | **8** (`8` 라이브) | ⭐ 네이티브 특화 | **공유 / Engram**: ⭐ **[Engram-FITQ 4.0bpw](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-Engram-FITQ-4.0bpw)** · ⭐ **[VX-Shared](https://huggingface.co/karwin7664/VX-DeepSeek-V4.1-Flash-1214-Shared)**<br>**표준**: ⭐ **[FITQ 2.0bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-2.0bpw-tp4)** · ⭐ **[FITQ 2.5bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-2.5bpw-tp4)** · ⭐ **[FITQ 3.0bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw-tp4)** · ⭐ **[FITQ 3.25bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.25bpw-tp4)** · ⭐ **[FITQ 3.5bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.5bpw-tp4)**<br>**Uncensored**: ⭐ **[VX-VTQ-T3](https://huggingface.co/karwin7664/VX-DeepSeek-V4.1-Flash-1214-Uncensored-VTQ-T3)** |
| [**NemoChonk-Nano-95B**](docs/MODELS.ko.md#4-nemochonk-nano-95b) | **18** (`18` 라이브) | ⭐ 네이티브 특화 | **표준**: ⭐ **[FITQ 2.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-2.0bpw)** · ⭐ **[FITQ 3.25bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-3.25bpw)** · ⭐ **[FITQ 4.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-4.0bpw)** · ⭐ **[VTQ 2.2bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-VTQ-2.2bpw)** · ⭐ **[VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-VTQ-4.2bpw)** · *(외 5종 (전체 카탈로그))*<br>**Uncensored**: ⭐ **[FITQ 2.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Uncensored-FITQ-2.0bpw)** · ⭐ **[FITQ 3.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Uncensored-FITQ-3.0bpw)** · ⭐ **[FITQ 4.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Uncensored-FITQ-4.0bpw)** · ⭐ **[VTQ 2.2bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-Uncensored-VTQ-2.2bpw)** · ⭐ **[VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-Uncensored-VTQ-4.2bpw)** · *(외 3종 (전체 카탈로그))* |
| [**Qwen3.8-Flash-Next (125.7B / VX-P6)**](docs/MODELS.ko.md#5-qwen38-flash-next-1257b--vx-p6) | **29** (`29` 라이브) | ⭐ 네이티브 특화 | **표준**: ⭐ **[FITQ 3.25bpw-tp2](https://huggingface.co/karwin7664/Qwen3.8-Flash-Next-FITQ-3.25bpw-tp2)** · ⭐ **[NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-NL3-CNY256)** · ⭐ **[NL3-XXS](https://huggingface.co/karwin7664/VX-P6-NL3-XXS)**<br>**Uncensored**: ⭐ **[FITQ 3.25bpw](https://huggingface.co/karwin7664/Qwen3.8-Flash-Next-Abliterated-BF16-FITQ-3.25bpw)** · ⭐ **[FITQ 80G-256k](https://huggingface.co/karwin7664/Qwen3.8-Flash-Next-Abliterated-BF16-FITQ-80G-256k-bf16kv)** · ⭐ **[FITQ 2.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-2.2bpw)** · ⭐ **[FITQ 3.7bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.7bpw)** · ⭐ **[FITQ 5.1bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-5.1bpw)** · *(외 18종 (전체 카탈로그))*<br>**드래프터**: ⭐ **[DFlash2-gen3](https://huggingface.co/karwin7664/vx-p6-ko-dflash2-gen3)** · ⭐ **[DMTP-B8](https://huggingface.co/karwin7664/vx-p6-ko-dmtp)** · ⭐ **[DMTP-B16](https://huggingface.co/karwin7664/vx-p6-ko-dmtp-b16)** |
| [**Qwen4-35B-A3B**](docs/MODELS.ko.md#6-qwen4-35b-a3b) | **30** (`30` 라이브) | ⭐ 네이티브 특화 | **표준**: ⭐ **[FITQ2 4.5bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-FITQ2-4.5bpw)** · ⭐ **[FITQ2 5.0bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-FITQ2-5.0bpw)** · ⭐ **[FITQ-128 2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw)** · ⭐ **[FITQ-128 3.7bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-3.7bpw)** · ⭐ **[FITQ-128 5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-5.1bpw)** · *(외 12종 (전체 카탈로그))*<br>**Uncensored**: ⭐ **[FITQ 3.0bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ-3.0bpw)** · ⭐ **[FITQ 4.5bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ-4.5bpw)** · ⭐ **[FITQ2 2.75bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ2-2.75bpw)** · ⭐ **[FITQ2 3.75bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ2-3.75bpw)** · ⭐ **[FITQ2 4.5bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ2-4.5bpw)** · *(외 4종 (전체 카탈로그))*<br>**드래프터**: ⭐ **[DFlash2-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16)** · ⭐ **[DMTP-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-B16)** · ⭐ **[DMTP-v3](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-v3)** · ⭐ **[DMTP-v4](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-v4)** |
| [**Gemma-4-26B-A4B (MoE)**](docs/MODELS.ko.md#7-gemma-4-26b-a4b-moe) | **5** (`5` 라이브) | ⭐ 네이티브 특화 | **표준**: [FITQ 3.25bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-FITQ-3.25bpw) · [FITQ 4.5bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-it-FITQ-4.5bpw)<br>**Uncensored**: [FITQ 3.25bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-it-uncensored-FITQ-3.25bpw) · [Heretic FITQ 4.5bpw](https://huggingface.co/karwin7664/gemma-4-26b-a4b-it-heretic-FITQ-4.5bpw) · [FITQ 4.5bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-it-uncensored-FITQ-4.5bpw) |
| [**범용 Dense & VLM**](docs/MODELS.ko.md#8-universal-dense--vlm) | **40** (`40` 라이브) | ⭐ 네이티브 특화 | **표준**: [Muse-30B (FITQ2 16G-32k)](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ2-16G-32k) · [Gemma-4-31B (VX-VTQ)](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-VTQ) · [MeroMero-31B (v2 FITQ 4.5bpw-tp2)](https://huggingface.co/karwin7664/G4-MeroMero-v2-31B-FITQ-4.5bpw-tp2) · [Gemma-4-12B (VX-VTQ)](https://huggingface.co/karwin7664/VX-Gemma-4-12B-it-VTQ) · [Llama-3.3-70B (VX-VTQ)](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-VTQ) · [Qwen3-32B (VX-VTQ)](https://huggingface.co/karwin7664/VX-Qwen3-32B-VTQ)<br>**Uncensored**: [Muse-30B (FITQ2 16G-32k)](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-16G-32k) · [Gemma-4-31B (VX-VTQ)](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-Uncensored-VTQ) · [Gemma-4-12B (VX-VTQ)](https://huggingface.co/karwin7664/VX-Gemma-4-12B-it-Uncensored-VTQ) · [Llama-3.3-70B (VX-VTQ)](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-Uncensored-VTQ) · [Qwen3-32B (VX-VTQ)](https://huggingface.co/karwin7664/VX-Qwen3-32B-Uncensored-VTQ) |

- **전체 160종 4개국어 카탈로그 (로컬)**: **[docs/MODELS.ko.md](docs/MODELS.ko.md)** · **[English](docs/MODELS.md)** · **[简体中文](docs/MODELS.zh-CN.md)** · **[日本語](docs/MODELS.ja.md)**
- **업스트림 카탈로그 및 양자화 도구**: [**CUDAXceed `docs/MODELS.ko.md`**](https://github.com/wjsghk7664/CUDAXceed/blob/main/docs/MODELS.ko.md) · [**fitq (FITQ 2.0)**](https://github.com/Morrowmake/fitq) · [**VTQ**](https://github.com/wjsghk7664/VTQ) · [**fitq-Volta**](https://github.com/wjsghk7664/fitq-Volta) · [**fitq-engram-assembler**](https://github.com/wjsghk7664/fitq-engram-assembler) · `vx pull --list`
<!-- XCEED_HF_MODELS_END -->

---

## 라이선스

**MIT License** — [LICENSE](LICENSE) 및 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)를 참고하세요.
