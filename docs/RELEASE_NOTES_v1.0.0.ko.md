# CUDAXceed v1.0.0 릴리즈 노트 — 전 생태계 통합 및 물리 루프라인 GA

<p align="center">
  <a href="RELEASE_NOTES_v1.0.0.md">English</a> &nbsp;|&nbsp; <strong>한국어</strong> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.0.0.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.0.0.ja.md">日本語</a>
</p>

**CUDAXceed v1.0.0**은 **5대 네이티브 NVIDIA GPU 아키텍처**(**Volta `sm_70`**, **Turing `sm_75`**, **Ampere `sm_80/86`**, **Ada Lovelace `sm_89`**, **Blackwell `sm_100a/120a/121a`**)와 **Pascal `sm_61`** 포터블 호환, 전 **프론티어 MoE/하이브리드 및 범용 Dense/VLM** 모델 패밀리, 그리고 **10개 아키텍처 특화 허브-앤-스포크 파생 저장소** 전체를 단일 MIT 라이선스 C++20/CUDA 단일 진실 공급원(SSOT)으로 통합한 정식(GA) 릴리즈입니다.

---

## 1. 주요 하이라이트

- **5대 네이티브 아키텍처 전 세대 통합 + Pascal 포터블 호환**:
  - **Volta (`sm_70`)**: 네이티브 `HMMA.884` (`m8n8k4`) + `VTQ 1.0`, TP=2/TP=4 Extreme Collectives, `Hy4.1-flash` (`6× V100`), `DeepSeek-V4.1`, `NemoChonk-Flash-422B`, 제로-스필 `sm_70` Tensor-Core 프리필.
  - **Turing (`sm_75` — 신규 전용 팩 및 포크)**: `IMMA.8832` 기반 네이티브 **TuringQ (`TQ4`)** 비트-슬라이스 `W4A8`/`W4A4` (`cos >= 0.999978`, 스필 `0 B`, Quadro RTX 6000에서 GEMM `190.3 T` / E2E `156.5 T`), `IMMA.8816`, `HMMA.1688`, `<= 64 KiB` 정적 SMEM 엄격 준수, 신규 **`TuringXceed`** (`vx`) 및 경량 **`TuringXceed-Dense`** (`txd`) 포크 신설.
  - **Ampere (`sm_80` / `sm_86`)**: 네이티브 `FITQ 1.0` & `FITQ-128` `IMMA` + INT4 TC 프리필(`m16n8k64`), `82-SM` Split-K, `Lamport` NVLink AR+RMSNorm, `100%` CUDA Graph 디코드, Windows 11 WDDM 커밋 가드 및 듀얼-NUMA CPU AVX2 하이브리드 오프로드.
  - **Ada Lovelace (`sm_89`)**: 텔레메트리 기반 **`Ada-Dual-8`** (`AdaPair-S8` Direct-IMMA + 제로-스크래치 융합 및 L2 상주 `FP8 E4M3/128` QMMA + 적응형 L2 영속성, GPU 모델명 하드코딩 0).
  - **Blackwell (`sm_100a` / `sm_120a` / `sm_121a`)**: 5세대 블록-스케일 `NVFP4`/`MXFP4` (`m16n8k64.kind::mxf4nvf4`) 및 `MXFP8` (`mxf8f6f4`), ARM64 DGX Spark (`sm_121a`) UMA 지원, PCIe 5.0 Pinned RAM+VRAM 제로-스왑 멀티-GPU 오프로드.
- **신규 통합 및 루프라인 수렴 완료 모델 패밀리**:
  - **`Hy4.1-flash` (`220B` 하이브리드 Gated-MLA DSA+SWA + LatentMoE + 0-VRAM Engram RAM + `DFly2.1`)**: 5대 아키텍처(`Volta`, `Turing`, `Ampere`, `Ada`, `Blackwell`) 전 세대 네이티브 특화.
  - **`NemoChonk-Nano-95B` 및 `NemoChonk-Flash-422B-Pruned` (`mistral5`)**: `FITQ 1.0` + `VTQ-mixed` + Blackwell `MXFP4` + 네이티브 `MTP`, 가변 `ffn_exp_ff`, 제로-스왑 멀티-GPU 오프로드.
  - **`DeepSeek-V4.1-Flash-1214` (`ds41`)**: CED MoE + `Engram-FP8` + 무손실 `DSpark` 투기 디코딩, `<｜DSML｜calls>` 툴 파서, 무변환 원본 SafeTensors / VTQ GGUF / `.vxds`.
  - **`Qwen4-35B-A3B` 및 `Qwen3.8-Flash-Next 125.7B` (`qwen4exp`)**, **`Gemma 4 26B-A4B` MoE (`gemma4`)**, **범용 Dense/VLM** (`Muse-Glimmer-1.5-30B`, `Gemma 4 12B/31B`, `Llama-3.3-70B`, `Qwen3-32B`, `Phi-3/4`, `EXAONE`, `Mistral`, `Command-R`).
- **아키텍처 전용 양자화 코덱 및 `FITQ 2.0` 로드맵**:
  - `v1.0.0`은 검증된 네이티브 코덱 **`VTQ 1.0`**, **`TuringQ TQ4`**, **`FITQ 1.0`**, **`FITQ-128`**, **`NVFP4`**, **`MXFP4`**, **`MXFP8`**, **`NL3`/`NL4`** 및 30종 이상 표준 GGUF 포맷을 제공합니다.
  - > [!NOTE]
    > **향후 `v1.1` 로드맵**: 전용 **`FITQ 2.0`** 양자화 포맷 지원은 차기 **`v1.1`** 패치/마이너 릴리즈에서 `CUDAXceed`와 10개 아키텍처 포크 전체에 도입될 예정입니다.

---

## 2. 실물 하드웨어 물리 루프라인 벤치마크 하이라이트

12개 실물 리그(13개 마스터 요약 프로필)의 전체 조건 및 `E[τ]` 실측표 전문: **[docs/BENCHMARKS.ko.md](BENCHMARKS.ko.md)**.

모든 측정은 표준 TensorFold `sparkDash` (EN) + `sparkDash-KO` (KO), TTFT 분리 `vx-prefill`, 워밍업 제외 Best-of-3(`--reps 4`), 엄격 무손실 검증(`--no-relax`) 기준입니다.

| 하드웨어 리그 (`SM`) | 모델 및 양자화 | 순수 프리필 (`4K / 16K / 32K`, `tok/s`) | 무손실 RAW `T=0.0` (`평균 / 최고 tok/s`) | 무손실 투기 `T=0.0` (`평균 / 최고 tok/s`, `E[τ]`) | 다중 사용자 서빙 / 수렴 실증 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **6× Tesla V100-SXM2-16GB** (`sm_70`) | **`Hy4.1-flash` (`220B`)** `VTQ 3.1 bpw` (100% HBM2 + RAM Engram) | **`1,741.8 / 1,585.3 / 1,488.6`** *(8K: `1,656.2`)* | **`85.47 / 87.55`** *(C1: `14.88`)* | `DFly2.1`: **`130.46 / 180.91`** (`E[τ]` `3.51 / 5.77`) | 6사이클 수렴, `CUPTI dropped=0` |
| **1× Tesla V100-SXM2-16GB / PCIe-32GB** (`sm_70`) | **`Muse-Glimmer-1.5-30B`** `VTQ T3.5` (16G) / `VTQ T4` (32G) | 32G: **`1,351.4 / 1,265.4 / 1,100.1`** | 16G: **`41.89 / 42.50`** *(C1 대비 +65.4%)* | `DFlash2`: 16G **`192.72 / 322.72`** · 32G **`180.38 / 339.94`** (`E[τ]` 최대 `15.94`) | 32G `C=16` 합산 **`420.29`** / 순수 **`544.76`** |
| **1× / 2× Quadro RTX 6000 24GB** (`sm_75`) | **`Gemma-4-12B`** `VTQ` (1×) · **`NemoChonk-Nano-95B`** `VTQ 3.4 bpw` (2×) | 12B: **`1,623.4 / 1,250.7 / 940.6`** · 95B: **`2,032.8 / 2,007.7 / 1,970.7`** | 12B: **`56.64 / 57.77`** · 95B: **`127.39 / 137.63`** | 12B `DFlash2`: **`218.13 / 358.35`** (`E[τ]` 최대 `11.55`) · 95B `MTP`: **`138.12 / 161.68`** (`E[τ]` 최대 `3.18`) | `TuringQ TQ4` `W4A4` GEMM **`190.3 T`** / E2E **`156.5 T`** (`cos >= 0.999978`, 스필 `0 B`) |
| **2× A100-SXM4-80GB NV12** (`sm_80`) | **`NemoChonk-Flash-422B`** `FITQ 1.0 + MTP-MXFP4` (100% HBM2e) | **`4,124.2 / 3,856.9 / 3,845.5`** *(C1: `1,266.1`)* | **`81.27 / 82.98`** *(C1: `42.19`)* | `MTP`: **`176.18 / 254.28`** (`E[τ]` `4.45 / 7.29`) | `C=16` steady **`1,194.81`** / overlap **`1,282.02`**, `CUPTI dropped=0`, 스필 `0 B` |
| **2× A100-SXM4-80GB NV12** (`sm_80`) | **`Hy4.1-flash` (`220B`)** `VTQ 3.1 bpw` (`1×` / `2×`) | 1×: **`2,444.0 / 2,358.4 / 2,298.0`** · 2×: **`3,980.1 / 3,791.1 / 3,636.6`** | 1×: **`75.80 / 76.44`** · 2×: **`94.59 / 95.97`** | `DFly2.1 v2`: 1× **`101.05 / 157.11`** · 2× **`137.55 / 217.53`** (`E[τ]` 최대 `6.27`) | 10사이클, 100% CUDA Graph, `CUPTI dropped=0` |
| **2× A100-SXM4-80GB NV12** (`sm_80`) | **`DeepSeek-V4.1-Flash`** `VTQ-T3 + Engram-FP8 + DSpark` | **`2,075.6 / 2,582.8 / 2,662.8`** | **`70.75 / 106.22`** *(C1: `35.62`)* | `DSpark`: **`128.02 / 160.84`** (`E[τ]` `5.58 / 6.54`) | C5 수렴 (C4→C5 `<0.5%`), `CUPTI dropped=0` |
| **1× RTX 3090 24GB** (`sm_86`) | **`Qwen4-35B-A3B-KO`** `FITQ 4.2 bpw` · **`Gemma-4-26B-A4B`** `UD-Q4_K_M` | G4-26B: **`2,555.9 / 2,026.8 / 1,556.7`** *(C1 대비 8.72×/11.74×)* | Q4-35B: **`174.69 / 228.75`** · G4-26B: **`89.83 / 104.36`** | Q4 `DFlash2/DMTP`: **`331.72/508.00`** & **`356.09/482.89`** · G4: **`118.97 / 221.54`** | Q4 `C=16` steady **`1,803.87`** / overlap **`1,999.37`** |
| **1× RTX 3060 12GB Win11 WDDM** (`sm_86`) | **`Qwen4-35B`** `FITQ 2.2 bpw` · **`Muse-30B`** `FITQ 1.0` 하이브리드 | Q4: **`3,120.3 / 3,415.5 / 3,410.7`** · Muse: **`1,043.1 / 936.4 / 847.0`** | Q4: **`68.66 / 69.86`** · Muse: **`16.31 / 16.48`** *(+55.8%)* | Q4 `DFlash2`: **`140.35 / 203.38`** · Muse `DFlash2`: **`75.69 / 125.91`** (`E[τ]` 최대 `15.94`) | 듀얼-NUMA CPU AVX2 하이브리드 오프로드 + WDDM 안전 |
| **1× RTX 4090 24GB** (`sm_89`) | **`Qwen4-35B`** `FITQ 4.2 bpw` · **`Gemma-4-12B`** `NVFP4` · **`Muse-30B`** `Ada-NVFP4` | Q4: **`14,407.3 / 16,522.1 / 17,272.2`** · G12B: **`9,258.1 / 7,825.8 / 6,544.4`** | Q4: **`222.97 / 296.30`** · G12B: **`111.58 / 112.39`** · Muse: **`55.67 / 55.76`** | Q4 `DFlash2`: **`490.15 / 772.35`** · G12B: **`603.87 / 916.40`** · Muse: **`404.29 / 687.88`** | `C=16` Q4 **`2,894.87/3,178.73`** · G12B **`2,916.33/3,087.22`** · Muse **`1,888.63/2,591.13`** |
| **1× RTX 4060 Ti 16GB** (`sm_89`) | **`Qwen4-35B`** `FITQ 2.2 bpw` · **`Gemma-4-12B`** `NVFP4` · **`Muse-30B`** `Win16G` | Q4: **`4,786.2 / 5,263.2 / 5,294.9`** · G12B: **`2,615.7 / 2,192.8 / 1,802.8`** | Q4: **`96.92 / 134.98`** · G12B: **`37.26 / 37.43`** · Muse: **`19.53 / 19.54`** | Q4: **`221.31 / 322.25`** · G12B: **`218.97 / 312.34`** · Muse: **`150.38 / 238.36`** | G12B `C=16` 합산 **`987.41`** / 순수 **`1,054.13`** |
| **1× RTX 5090 32GB** (`sm_120a`) | **`Qwen4-35B`** `FITQ 4.5 bpw` · **`Gemma-4-31B`** `NVFP4` · **`Llama-3.3-70B`** `Win32G` | Q4: **`20,603.3 / 23,962.8 / 25,670.0`** · G31B: **`8,084.9 / 5,920.4 / 4,248.4`** | Q4: **`282.96 / 369.35`** · G31B: **`76.23 / 76.79`** · 70B: **`47.01`** *(+52.5%)* | Q4 `DFlash2/DMTP`: **`552.28/866.72`** & **`590.16/818.73`** · G31B: **`496.00 / 870.27`** | `C=16` Q4 **`3,449.58/3,984.34`** · G31B **`3,849.86/4,133.64`** |
| **1× RTX 5060 Ti 16GB** (`sm_120a`) | **`Qwen4-35B`** `FITQ 2.2 bpw` · **`Gemma-4-12B`** `NVFP4` · **`Muse-30B`** `Win16G` | Q4: **`5,890.7 / 6,542.6 / 6,606.4`** · G12B: **`4,967.3 / 3,746.6 / 2,527.3`** | Q4: **`128.58 / 175.95`** · G12B: **`56.18 / 56.56`** · Muse: **`30.62 / 30.65`** | Q4: **`253.45 / 372.90`** · G12B: **`302.08 / 441.16`** · Muse: **`204.66 / 320.96`** | G12B `C=16` **`2,217.32 / 2,347.56`** · Q4 `C=16` **`1,482.06 / 1,649.53`** |
| **2× RTX 5090 64GB** (`sm_120a`, PCIe 5.0 x8) | **`NemoChonk-Flash-422B`** `MXFP4` (`184.2 GiB` + `MTP-MXFP4`, swap=0) | **`1,427.9 / 2,626.1 / 3,010.0`** *(4K ctx4k: `1,487.8`, C1 대비 2.50×)* | C4B-LRU: **`30.52`** Struct / **`29.25`** Code *(C1 대비 6.02×)* | `MTP`: **`36.46`** Struct (`8.10×`) / **`34.24`** Code (`7.54×`) / **`30.87`** JSON-Guided | `C=16` RAW steady **`76.11`** / overlap **`96.39`**, `CUPTI dropped=0` |

---

## 3. 실사용성 및 주요/메이저 통합 변경 사항

- **통합 `vx` 진입점 및 Dense 투명 자동 위임**: `vx serve` 및 `vx chat`이 Dense 허용 플래그 목록에 부합하는 Dense 모델을 DFlash-2 + 프리픽스 캐시가 활성화되는 Dense 경로로 자동 위임하며, 독립 `*-Dense` 저장소는 `<alias>`(`vxd`/`txd`/`axd`/`adx`/`bxd`)와 `vx`를 함께 제공합니다.
- **전 11개 라우트 원자적 Router 모드 자동 스왑**: 통합 `vx serve --models-dir`가 `/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/responses`, `/api/chat`, `/api/generate`, `/v1/embeddings` 전체에서 원자적 `acquire_api_for_request()`를 사용해 락 역전·리스 경합을 제거했습니다.
- **엄격 무손실 기본값 (`--mode default`) 및 컨텍스트 초과 HTTP 400**: 스트리밍 컨텍스트 초과 시 SSE 헤더 전송 전에 HTTP `400 invalid_request_error`를 반환해 Claude Code / Cline / Roo Code / Open WebUI의 자동 압축(auto-compact)이 정상 동작합니다.
- **Anthropic `/v1/messages` 및 에이전트 코딩 완벽 정합**: 비스트리밍 및 SSE `message_start`/`message_delta` 양쪽에서 비중복 `input_tokens` vs `cache_read_input_tokens` 정확 보고, 닫힘 태그 검증을 갖춘 DeepSeek-V4.1 `<｜DSML｜calls>` 파서, `"role": "developer"` 정규화, 타깃 KV와 분리된 DFlash-2 SWA 롤백 + `--reasoning-replay` (`VoltaXceed-Dense#10` 및 `#9`), `presence_penalty`/`frequency_penalty` 전달, Windows UTF-8 콘솔(`ReadConsoleW`) + `SetConsoleCtrlHandler`.
- **Fail-Closed 안전성 강화**: `scripts/fitq_strip_vision.py`는 전체 검증 후 이전 매니페스트 소속 스테일 샤드만 제거하며, `Hy4`/`DS4.1` 변환기는 불일치 전문가 타입을 거부하고, `Hy4Engine::load`는 60종 이상 랭크별 스크래치 할당을 전수 검사하며, 정규화된 멀티-GPU Lamport FP16 리덕션으로 6-GPU 간 비트 일치(bit-exact)를 보장합니다.

---

## 4. 검증 및 릴리즈 게이트 요약

| 검증 게이트 | 검증 결과 |
| :--- | :--- |
| **Linux 6-Arch CUDA 12.9 빌드 (`70;75;80;86;89;120a`, GCC 13.3, `-DVX_WERROR=ON`)** | **247/247 타깃**, 에러 0, 경고 0, **30/30 CTest**, `119,938` 커널, `>64 KiB` 정적 SMEM 커널 `0`개 |
| **Windows MSVC 19.44 `/W4 /WX` + CUDA 12.9 (`sm_86`)** | **236/236 타깃**, 에러 0, 경고 0, **30/30 CTest** |
| **합성 GPU 커널 자가 검증 (`vx gpu-kcheck --synthetic` & `vx dense kcheck`)** | 실물 Tesla V100 (`sm_70`) 및 RTX 3060 (`sm_86` WDDM) **0 failures** |
| **3-Lane 실사용 E2E QA (`0 failed`)** | **178/178 통과**: Lane A Mock Linux+Win (`39/39`), Lane B 실물 V100 (`48/48` Gemma 4 31B+비전+DFlash2 & `44/44` Qwen4-35B+DFlash2), Lane C 실물 Win11 RTX 3060 WDDM (`47/47` Muse 30B+DFlash2) |
| **Codex PR Review Gate v2.1 (`gpt-6.3-astra`)** | 3라운드 한도(`max`/`high`, `-s read-only`) + 최종 P1 5건 종결(`85c201a`) 및 라인별 자가검수 → **`P0=0 / P1=0`** |
| **라이선스 및 저작권 표기 위생** | MIT `LICENSE` + 최신 `THIRD_PARTY_NOTICES.md` + `SPDX-License-Identifier: MIT` + 금지 라이선스 스캔 **0 hits** |

---

## 5. 10개 포크 생태계 메이저 버전 업 매핑

10개 파생 저장소 모두 `scripts/export_fork.py --target all`을 통해 `CUDAXceed v1.0.0` SSOT에서 결정론적으로 동기화되며 통일된 메이저 버전 **`v1.0.0`**으로 승격됩니다:

| 저장소 | 범위 | 대상 SM (`CX_ARCH_PACKS`) | 바이너리 / 별칭 | 이전 버전 → 신규 버전 |
| :--- | :--- | :--- | :--- | :--- |
| **`VoltaXceed`** | MoE + Dense | `sm_70` (`volta;portable`) | `vx` (+ 스위트) | `v0.4.x` → **`v1.0.0`** |
| **`VoltaXceed-Dense`** | 경량 Dense/VLM | `sm_70` (`volta;portable`) | `vxd` + `vx` | `v0.1.6` → **`v1.0.0`** |
| **`TuringXceed`** *(신규)* | MoE + Dense | `sm_75` (`turing;portable`) | `vx` (+ 스위트) | *(최초)* → **`v1.0.0`** |
| **`TuringXceed-Dense`** *(신규)* | 경량 Dense/VLM | `sm_75` (`turing;portable`) | `txd` + `vx` | *(최초)* → **`v1.0.0`** |
| **`AmpereXceed`** | MoE + Dense | `sm_80;sm_86` (`ampere;portable`) | `vx` (+ 스위트) | `v0.7.3` → **`v1.0.0`** |
| **`AmpereXceed-Dense`** | 경량 Dense/VLM | `sm_86;sm_80` (`ampere;portable`) | `axd` + `vx` | `v0.8.2` → **`v1.0.0`** |
| **`AdaXceed`** | MoE + Dense | `sm_89` (`ada;ampere;portable`) | `vx` (+ 스위트) | *(최초)* → **`v1.0.0`** |
| **`AdaXceed-Dense`** | 경량 Dense/VLM | `sm_89` (`ada;ampere;portable`) | `adx` + `vx` | `v0.1.0` → **`v1.0.0`** |
| **`BlackwellXceed`** | MoE + Dense | `sm_100a/120a/121a` (`blackwell;ampere;portable`) | `vx` (+ 스위트) | *(최초)* → **`v1.0.0`** |
| **`BlackwellXceed-Dense`** | 경량 Dense/VLM | `sm_120a/121a` (`blackwell;ampere;portable`) | `bxd` + `vx` | `v0.4.0` → **`v1.0.0`** |

---

## 6. 커뮤니티 기여자 감사

`v1.0.0` 생태계 완성도를 높여주신 외부 기여자분들의 PR과 실기 측정 기여에 감사드립니다:

- **`@moamoa-code`**: `AmpereXceed-Dense#3`(`kCodeT6`용 `kWTiles=4` + `carveout=100` 및 고-SM Split-K) 및 `AmpereXceed-Dense#4`(옵트인 비트-일치 GPU packed→scaled-plain8 언팩).
- **`@roger-`**: `VoltaXceed-Dense#8`(`VXD_DECODE_SPLIT` 기반 Split-K Flash-Decoding).
- **`@canyn-8`**: `BlackwellXceed-Dense#4`(RTX 5070 Ti 16 GB Win16G 실측 벤치마크 및 `docs/rtx5070ti-win16g.md` 재현 가이드).
- **`@USSUERNAME`**: `VoltaXceed#63`(희소 VTQ MoE 프리필 skip-cuBLAS 최적화) 및 `VoltaXceed#58`(토큰 logprobs).
