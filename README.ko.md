# VoltaXceed

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>한국어</strong> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="#지원-범위-및-요구-사양"><img src="https://img.shields.io/badge/Target-NVIDIA%20Volta%20sm__70-76B900.svg" alt="Target: NVIDIA Volta sm_70" /></a>
  <a href="docs/CLI_AND_ENV.md#1-build-instructions-linux-x86_64--volta-sm_70--cuda-128--129"><img src="https://img.shields.io/badge/CUDA-12.8%20%7C%2012.9-blue.svg" alt="CUDA 12.8 | 12.9" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT" /></a>
</p>

**VoltaXceed**는 **NVIDIA Volta (`sm_70`: Tesla V100 16/32 GB, Titan V)** GPU 전용으로 설계된 독립형 C++20/CUDA 추론 엔진입니다.

- **지원 모델**: **Qwen4-35B-A3B**, **Qwen3.8-Flash-Next (120B)**, **Mistral 5 (`95B` 및 `Flash-422B`)**, **DeepSeek-V4.1-Flash**를 최고 속도로 구동합니다.
- **커널 · 오프로드**: 네이티브 **[VTQ 1.0](https://github.com/wjsghk7664/VTQ)** Direct-`HMMA.884` 텐서 코어 커널 및 자동 3계층(`VRAM ↔ 고정 RAM ↔ SSD`) 오프로딩.
- **투기 · 서빙**: 투기적 디코딩(`DFlash2-B16` / `DMTP` / 네이티브 `MTP`), 프롬프트 인지형 `--lang-guard`, OpenAI·Anthropic·Ollama 호환 HTTP 서버.

**빠른 이동:** [빠른 시작](#빠른-시작) · [1,000+ tok/s 쇼케이스](#volta-sm_70-쇼케이스-tesla-v100-100226-toks) · [순정 벤치마크](#표준-100-공장-순정-실측-벤치마크) · [최적 조합표](#실사용-최적-추론-조합-요약-sm_70-v100) · [v0.4.5 신기능](#v045-주요-변경-사항) · [상세 문서](#상세-문서-안내)

---

## Volta `sm_70` 쇼케이스: Tesla V100 `1,002.26 tok/s`

<p align="center">
  <img src="assets/voltaxceed_qwen4_1000tok_live.gif" alt="VoltaXceed Live 1,000+ tok/s Decode on NVIDIA Tesla V100" width="92%" />
</p>

**`6× Tesla V100-SXM2-16GB`**(`4× TP-EP-4` 타깃 + `2×` 듀얼 `DFlash2-B16` 룩어헤드, 전문가 `100% ALL-VRAM`, `ECC DBE = 0`)에서 **`Qwen4-35B-A3B-KO`**([VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw) · [VTQ 1.0](https://github.com/wjsghk7664/VTQ)) 구동 실측:

- **`volta-doctor` 무플래싱 클럭 튜닝 (공장 순정 `300 W` TDP 및 순정 VFE 전압 내)**:
  - 단일 스트림 완화 수락(`C=1`, `T=0.0`, `--relax 0.30 --relax-prose 0.10`, 구버전 완화 프로파일): **`1,002.26 tok/s`** (`E[τ]=11.59`, 3회 연속 `> 1,001 tok/s`, `TTFT = 62.0 ms`)
  - **100% 엄격 무손실(`v0.4.2` 기본값 / `--no-relax`)**: **`886.28 tok/s`** (영문 코드) / **`872.72 tok/s`** (한국어 구조화) — 타깃 대비 `256/256` 완전 일치
  - **`T=0.7` 무손실 샘플링**: **`804.50 tok/s`** (한국어 구조화)
  - **순수 프리필(`vx-prefill --opt-in pf_hi`)**: **`10,148.6 tok/s`** (`4K`, `0.404 s`) · **`8,699.7`** (`16K`) · **`8,537.0`** (`32K`)
- **동일 장비 100% 공장 순정 클럭 (`300 W` TDP, `877.5 MHz` HBM2, `<= 1,530 MHz` SM, 무오버클럭)**:
  - 완화 수락(`4+2`, `--relax 0.30 --relax-prose 0.10`): **`797.67 tok/s`** (`E[τ]=10.52`) · **엄격 무손실(`v0.4.2` 기본값 / `--no-relax`)**: **`748.34 tok/s`** (`4+1`) / **`745.71 tok/s`** (`4+2`)
  - **순수 프리필(`4K`)**: **`9,297.7 tok/s`** (`0.441 s`)
- 10개 도메인 표·하드웨어 공시·단계별 재현 레시피: **[docs/SHOWCASE_QWEN4_1000TOK_V100.ko.md](docs/SHOWCASE_QWEN4_1000TOK_V100.ko.md)** ([volta-doctor](https://github.com/wjsghk7664/volta-doctor))

---

## 빠른 시작

### 1. 빌드 (Linux `x86_64`, CUDA 12.8 / 12.9, GCC 13–14)

```bash
cmake -S . -B build-volta -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-volta -j
```

> [!NOTE]
> GPU가 없는 환경에서는 `-DVX_CUDA=OFF`로 빌드해 `ctest`, `vx sim`, `vx inspect`, `vx plan --cards ...`를 실행할 수 있습니다.

### 2. 권장 양자화 모델 및 드래프터 다운로드

```bash
# 큐레이션 모델 목록 확인 (이어받기 + SHA-256 검증 지원)
./build-volta/vx pull --list

# Qwen4-35B-A3B VTQ 5.1bpw + 권장 Block-16 DFlash2 드래프터 다운로드
./build-volta/vx pull qwen4-vtq-5.1bpw --dir ./models/qwen4-vtq51 --yes
./build-volta/vx pull qwen4-dflash2-b16 --dir ./models/qwen4-dflash2-b16 --yes
```

<details>
<summary><b>전체 동반 양자화 모델 및 드래프터 카탈로그 (Hugging Face: <code>karwin7664</code>)</b></summary>

- **Qwen4-35B-A3B** *(공식 12/7 MTP `e45bb95` 내장 + `DFlash2-B16` + 외부 표준 GGUF 호환)*:
  - **VTQ 1.0 (`2.2 → 5.1 bpw`, 인코더: [wjsghk7664/VTQ](https://github.com/wjsghk7664/VTQ))**: [5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw), [4.5bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-4.5bpw), [4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-4.2bpw), [3.7bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-3.7bpw), [3.4bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-3.4bpw), [2.8bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-2.8bpw), [2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-2.2bpw)
  - **Block-16 드래프터**: [DFlash2-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16) (`790 MB`, `vx pull qwen4-dflash2-b16`, 권장), [DMTP-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-B16) (`vx pull qwen4-dmtp-b16`), [DMTP-v4](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-v4) (`vx pull qwen4-dmtp-v4`)
  - **FITQ-128 및 `Q8_0`**: [FITQ-4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw) (`vx pull qwen4-4.2bpw`), [FITQ-4.5bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-4.5bpw), [FITQ-2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw), [Q8_0](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-Q8_0) (`38.13 GB` 코어)
- **Qwen3.8-Flash-Next (`120B MoE`, 공용 `mtp.vxd` 동봉)**:
  - **VTQ 1.0**: [3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-3.4bpw) (`55.05 GB`, `vx pull flash-vtq-3.4bpw`, `64 GB` / `1×` / `2×` 공식 기준), [5.1bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-5.1bpw) (`96 GB`), [4.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-4.2bpw) (`80 GB` `1+4` Hybrid), [2.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-2.2bpw) (`48 GB`)
  - **FITQ-128 및 `NL3`**: [FITQ-3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.4bpw) (`vx pull flash-3.4bpw`), [NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-CNY256) (`55.5 GB`), [NL3-XXS](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-XXS) (`46.5 GB`)
- **Mistral 5 (`NemoChonk-Nano-95B-A7B-Preview`, `mistral5` + `mistral5_mtp`)**:
  - 라우팅 MoE 전문가는 `VTQ 1.0` (`VTQ_T2..T5`), 밀집/어텐션/헤드는 `Q8_0`/`F16`/`BF16`/`F32` 지원; `mistral5_mtp` 사이드카는 `mistral5.mtp.file` 메타데이터로 자동 탐색
- 전체 카탈로그: **[docs/MODELS.md](docs/MODELS.md)**

</details>

### 3. 하드웨어 점검 · 대화 · HTTP 서빙 실행

```bash
# 1. V100 하드웨어 프로브, 공개 VX_* 환경변수 및 3계층 메모리 계획 확인
./build-volta/vx probe
./build-volta/vx env
./build-volta/vx plan ./models/qwen4-vtq51/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf --notice

# 2. 터미널 대화형 실행 (엄격 무손실 그리디)
./build-volta/vx chat /path/to/model-00001.gguf \
  --stages auto --lang-guard auto --temperature 0 --no-relax

# 3. OpenAI · Anthropic · Ollama 호환 HTTP 서버 (127.0.0.1:8080, /metrics 및 스트리밍 Tool Calls 지원)
./build-volta/vx serve /path/to/model-00001.gguf \
  --stages auto --lang-guard auto \
  --temperature 0.6 --top-p 0.90 --top-k 30 --min-p 0.05 \
  --host 127.0.0.1 --port 8080
```

> [!TIP]
> **한국어·영어 품질 세팅 안내:**
>
> - **순수 한국어 대화** *(영어·외국어 혼입 0% 차단, 코딩/영문 질문 시 자동 해제)*: `--lang-guard auto-ko-only`
>
> - **글로벌 영문 전용** *(한글·한자 차단 + 순수 영문 64K 어휘 자동 선택)*: `--lang-guard auto-en`
>
> - 권장 샘플러(`repetition_penalty=1.0`, 반복 시 `--dry-multiplier 0.6`) 및 클라이언트 설정: **[docs/QUALITY_GUIDE.ko.md](docs/QUALITY_GUIDE.ko.md)**

---

## 지원 범위 및 요구 사양

VoltaXceed는 범용 추론 프레임워크가 아니라 V100(`sm_70`)에 의도적으로 특화된 엔진입니다.

- **GPU**: NVIDIA Volta `sm_70` (`Tesla V100-SXM2 / PCIe 16/32 GB`, `Titan V 12 GB`).
- **플랫폼**: Linux `x86_64` (`AVX2`), **CUDA 12.8 / 12.9** *(CUDA 13.x에서 `sm_70` 제거)*, NVIDIA 독점 드라이버 **`< R590`** *(`nvidia-open`은 Volta 미지원)*.
- **지원 모델 아키텍처**:
  - **`qwen4exp`**: `Qwen4-35B-A3B` (`40L / 256E`), `Qwen3.8-Flash-Next` (`48L / 512E`) — 전 **44종** 가중치 형식(`1.5–16 bpw`: `VTQ_T2..T5`, `FITQ-128`, `NL3`/`NL4`, 표준 GGUF `IQ3_*..Q8_0/BF16`).
  - **`mistral5`**: `NemoChonk-Nano-95B-A7B-Preview` (`40L`) 및 `NemoChonk-Flash-422B-A24B-Preview` (`52L`: `40× GDP + 12× Sparse MQA/DSA`, `512E` 가변 `pad128` `VTQ` / Neuron-Major `VTQ_NM`, Tekken v15, `mistral5_mtp`, 2-서버 RoCEv2 RDMA `vx m5-aux-worker` 및 `vx m5-pp-worker`).
  - **`deepseek_v41`**: `DeepSeek-V4.1-Flash` (`40L / 384E`, CSA2, `Engram` RAM 사이드카, 멀티-티어 `VTQ` `Opt265`, `DSpark-3L` + `TreeSpark`, 2-서버 RoCEv2 RDMA `vx ds41-aux-worker` 및 `vx ds41-pp-worker`).
- **CI 및 재현성**:
  - GitHub Actions에서 호스트 빌드(`-DVX_CUDA=OFF`, `CTest 12/12`), ASan+UBSan, `sm_70` CUDA 12.9 컴파일(`-DVX_WERROR=ON`)을 자동 검증합니다.
  - 실기 벤치마크는 [`benchmarks/prompts/`](benchmarks/prompts/README.md)(`SHA256SUMS.txt`)로 직접 측정했습니다([재현 가이드](docs/BENCHMARKS.md#6-reproducing-benchmarks--verification-gates)).

---

## `v0.4.5` 주요 변경 사항

- **Mistral 5 범용 토폴로지 적응형 멀티-스테이지 하이브리드 `TP × PP` & 2-노드 `40GbE RoCEv2 PP` + 네이티브 `mistral5_mtp` (`--pp-peer`, `vx m5-pp-worker`)**:
  - 단일 노드 순수 `PP-N`, 단일 노드 하이브리드 `TP × PP`, 2-노드 `40GbE/RoCEv2` 이기종 클러스터 전반에서 NVLink 클리크·PCIe P2P/엄격-IOMMU 경계·혼합 VRAM 티어를 자동 인식하며, 정밀 DP 레이어 분할, 스테이지별 CUDA Graph(`graph=pp-stage+mtp`), 전용 Q4S 드래프터 `lm_head`(`q4h=1`), `0`-RTT 피기백 커밋을 지원합니다.
  - **토폴로지 적응형 파이프라인 방향 (`Remote-Head → Local-NV4-Tail`, `VX_M5_PP_REMOTE_HEAD=auto`)**: `lm_head`(`V/4`)와 1-Graph 융합 `mistral5_mtp`(`d=3..6`)를 더 고속인 `4× NVLink4` 노드에 로컬 배치합니다. `9× V100` `NemoChonk-Flash-422B`(`100.0%` All-VRAM, 환경변수 0개, 엄격 무손실) 기준 `T=0.0` **`88.79 tok/s`** / `T=0.7` **`88.45 tok/s`** 10도메인 평균(최고 **`137.90 tok/s`**, `RAW 54.21` 대비 `256/256` 비트-정확), **`C=8` `196.26 / 214.09` overlap-dec**, `32K` 순수 프리필 **`3,315.8 tok/s`**(`VX_M5_PP_REMOTE_HEAD=0` 시 **`3,892.7 tok/s`**)를 달성했습니다.
- **Mistral 5 실리콘 하한 캠페인 (Wave 1A–3B)**:
  - 정렬 버킷·가변 밴드 `StridedBatched` cuBLAS MoE, Sequence-Parallel MoE, Volta `HMMA.884` LM-Head(`N_TILES ∈ {1,2,4}`), 다중 타일 `Q8S HMMA`(`R <= 32`), 평탄 행 32-슬롯 검증 풀(`-176 MB/GPU`)을 적용했습니다.
  - **`Nano-95B 4.2bpw`**(`4× V100` NVLink2): `4K/16K/32K` 프리필 **`7,313.7 / 6,615.8 / 6,837.0 tok/s`**(`chunk=4096`), `C=1` **`417.94 tok/s`**(`6×` **`428.74`**), `C=16` 1-Graph 무손실 **`1,162.05 / 1,353.09 tok/s`**.
  - **`Flash-422B VTQ_NM`**(`9× V100` `4+2+3R` `100%` All-VRAM): 프리필 **`2,615.5 / 2,590.1 / 2,525.3 tok/s`**, `T=0.0` **`147.69 평균 / 220.39 최고 tok/s`**, `T=0.7` **`138.29 tok/s`**, `C=8` **`298.28 / 318.97 tok/s`**.
- **DeepSeek-V4.1-Flash 2-노드 RoCEv2 PP (`32K` 프리필 `3,894.7 tok/s`) & Volta `sm_70` 하이퍼 흡수**:
  - `9× V100` `DeepSeek-V4.1-Flash` 2-노드 PP가 `100%` All-VRAM(CPU 오프로드 `0%`), `4K/16K/32K` 프리필 **`2,204.8 / 3,465.7 / 3,894.7 tok/s`**, `T=0.0` 무손실 **`123.83 tok/s`**(`DSpark` + `TreeSpark`)를 달성했습니다.
  - 대칭 `LL16`, 토폴로지 적응형 `VX_DECODE_DCP`, `2D` KV 블록 테이블, CUDA OOM 장애 격리 + `DFlash2` eager 폴백, 공식 `VX_*` 환경변수 `148`종, `vx plan` 토폴로지 어드바이저를 통합했습니다([CHANGELOG.md](CHANGELOG.md)).

<details>
<summary><b>이전 릴리스 주요 성과 (<code>v0.4.4</code> · <code>v0.4.3</code> · <code>v0.4.2</code> · <code>v0.4.1</code> · <code>v0.4.0</code> · <code>v0.3.9</code> · <code>v0.3.8</code> · <code>v0.3.7</code> · <code>v0.3.6</code> · <code>v0.3.5</code>)</b></summary>

### `v0.4.4` — `--mode default` 1-패스 `pf_hi` 기본 활성 & 일반 `llama.cpp` GGUF cuBLAS MoE

- `--mode default`에서 1-패스 FP16 텐서 코어 S4 프리필(`pf_hi`, `KL_mean = 9.87e-3`)을 기본 활성화하고, 엄격 모드(`exact`/`lossless`/`reproducible`)에서는 2-패스 `HiLo`를 유지했습니다.
- 4-스트림 LPT `cublasGemmBatchedEx` MoE 프리필을 모든 일반 행-우선 GGUF 포맷(`Q4_K`..`Q8_0`/`IQ4_XS`/`F16`/`BF16`)으로 확장하고 `120B` `w_cache` 상한(`8192 → 16384`)을 해제했습니다.

### `v0.4.3` — `4× V100-32GB NVLink` `VX_PF_TPEP_CUBLAS=1` 프리필 핫픽스

- `cublasSetStream_v2` 워크스페이스 초기화 버그를 TP+EP 프리필·Mistral 5·`DFlash2Engine` 전 호출부에서 수정했습니다.
- 배리어 전 사전 워밍업(`pf_tpep_cublas_prewarm`), 배리어 구간 `no_alloc` 가드, NVLink 배리어 즉시 중단 매핑 호스트 `abort_flag`를 추가했습니다.
- `x_hi_ext`/`can_hc_f16_io` 손상 가드 및 64K 모델 기반 cuBLAS VRAM 예산을 적용했습니다.

### `v0.4.2` — 100% 무손실 서빙 기본값 · 툴콜/추론 안정화 · 장애 격리

- `vx serve --mode default` 기본값을 100% 무손실 투기 수락(`relax_r=0.0, relax_r_prose=0.0`; 완화 수락은 `--mode fast` 또는 `--relax`)으로 전환했습니다.
- Qwen4·Mistral 5 `--mode lossless`/`--mode exact`에서 FP32 KV를 강제 적용했습니다.
- `ThinkFenceTracker` 추론 동기화, 툴 블록 `<think>` 가드, 멀티-토큰 투기 예산 클램핑을 통합했습니다.
- 단일 요청 장애 격리와 함께 `KvTier::Ram` 오버플로, WDDM NVML 클램핑, CUDA 13.x `fitq.h` 호환성을 수정했습니다.

### `v0.4.1` — 커뮤니티 패치 릴리스 (`#49/#50/#52/#54/#55/#57/#61/#62`)

- `auto-ko-only` Qwen reasoning-effort 프리앰블 및 `<think>` 제어 태그 수정(`#50`), `4096` All-VRAM PP V-레짐 프리필 청킹(`+20~53%`, `#52`).
- 다수결 NUMA 공유 호스트 메일박스·`HostL3Reducer` 친화도(`#54`) 및 `PfHyperI8sBlk128` 와이어 포맷(`#55`).
- 멀티 GPU `vx-prefill --logits-out`/`--kl-ref`(`#57`), 공개 `--mode exact` 인증 기준(`#61`), 릴리스별 [커뮤니티 벤치마크](docs/COMMUNITY_BENCHMARKS.md)(`#49`, `#62`).

### `v0.4.0` — `Mistral 5` (`NemoChonk-Nano-95B`) Volta `sm_70` 전용 엔진 & 비대칭 `TP(N)+EP(N+K)`

- **6-TU 모듈형 `src/mistral5/` 엔진**:
  - `40L` 하이브리드(`32× GDP + 8× Sparse MQA/DSA`, `3`-스트림 Wide Residual, `512E` Latent MoE on `VTQ 1.0`).
  - `R_BLK=8` 레지스터 다이어트 GEMV/LM-head, 제로-스택 `HMMA.884` 프리필, **Tekken v15 (`tekken-num3`)**, `[THINK]` / 병렬 `[TOOL_CALLS]` 서빙.
- **멀티-슬롯(`wb=1..4`) 1-Graph GPU 융합 `MtpChain + Verify`**:
  - 고정 호스트 `token_embd` (`0 B` VRAM), 병합 `MtpWarmupVerIdx` CUDA Graph 워밍업, 배치 24 B `LL8` argmax 브리지.
  - `DFlash2` `SlotSnapshot` 및 `/v1/status` (`engine_detail`).
- **일반화 비대칭 `TP(N)-NVLink + EP(N+K)-Asym` + `LL128_BF16`**:
  - 40층 믹서·밀집층을 순수 `N× NVLink` 클리크(`4× NVLink` `LL128_BF16`)로 유지합니다.
  - `K`장 PCIe GPU를 Direct-PUSH 링 기반 병렬 MoE 보조기 및 2-슬라이스 비동기 P2P 프리필로 활용합니다.
  - `6× V100` `4+2` `5.1bpw` 프리필: **`5,200.1 / 4,794.9 / 4,567.1 tok/s`** (`TP-EP-6` 대비 `1.97×`), NVLink 카드당 `+2.34 GB` KV 여유.
  - `6× V100` `4+2` `5.1bpw` 디코드: 무손실 **`267.79 tok/s`**, `C=4` 가변완화 **`449.78 tok/s`**.
- **진정한 `S3` CPU+GPU 하이브리드 오프로드**:
  - `60`스레드 NUMA 인터리브 AVX2+FMA `int8` VTQ CPU MoE(`T=5..32` 멀티셀 타일)와 GPU VRAM 적중을 중첩 실행합니다.
  - 비동기 LFU/LRU 동적 VRAM 캐시 및 VRAM 상주 MTP CUDA Graph를 지원합니다.
  - `1× PCIe`: 무손실 **`101.85 tok/s`** (`11.6×`↑), `4K` 프리필 **`1,639.4 tok/s`**; `2× PCIe`: 무손실 **`163.86 tok/s`** (`7.4×`↑).
  - `gpu-kcheck`(`bit_diffs=0`) 및 `C=4` 불변성 검증 통과.

### `v0.3.9` — Wave 1~4 백포트, 가변 완화 수락, 7모드 KV, HiCache & 런타임 LoRA

- **가변 완화 수락(`VX_ADAPTIVE_RELAX=1`)**:
  - 고수락 구간 정적 완화 손실 제거(`4× V100` `EN Struct` **`732.1 tok/s`**, `KO Struct` **`765.6 tok/s`**, `EN Prose` 오탐 0건).
  - `2× V100 120B` `EN Prose`: **`131.6 tok/s (+13.1%)`**.
- **무손실 문법 점프(`VX_GRAMMAR_JUMP=1`) & Suffix 2.0**:
  - `4× V100` 무손실 `EN Guided JSON` **`467.7 tok/s (+21.9%)`**, `KO Guided` **`487.2 tok/s (+19.4%)`**.
  - `--no-reuse` 격리 `SharedSuffixPool` (`KO Struct` **`744.4 tok/s`**).
- **저-VRAM 다이어트 · 7모드 KV · HiCache**:
  - `DFlash2` Volta `m8n8k4` Q4(`1× V100` VRAM 전문가 `+11.1%`, 미스 `-25.6%`) 및 Volta `m8n8k4` 융합 `lm_head+argmax`.
  - `Q4`+1-bit QJL / `K16V8` / `K8V4` + `KvTier::Ram`, HiCache L2 RAM + L3 NVMe(`.vxp`).
- **API · 샘플러 · 빌드 가속**:
  - Anthropic `/v1/messages`, 무중단 `/v1/models/swap`, 런타임 GGUF LoRA(`/v1/lora`), `--ko-en-penalty`, Top-N-Sigma / XTC, 12-TU No-RDC 병렬 빌드.

### `v0.3.8` — 전 토폴로지 Volta 프리필 Wave 1~3 (순정 최대 `+61.6%`)

- **Volta 프리필 커널**: `128×128` XOR-스위즐 `HMMA.884` QSA 인덱서, 2-스테이지 제로-스필 WY GDN, 2D 무나눗셈 `Q8_0` 디퀀트 + `EPI_SILU_DIV4`.
- **MoE · 스테이징**: 4-스트림 LPT 병렬 `cuBLAS` MoE + 핑퐁 이중버퍼 MoE, 영속 `TpEpHostStaging`, 기본 `VX_PF_LASTDEAD=1`(엄격 모드 자동 OFF).
- **표준 18/18 항목 전면 향상 (`next token` 100% 일치)**:
  - `Qwen4-35B` `4× NVLink2`: **`14,531 / 13,756 / 13,525 tok/s`** `pf_hi` (**`15,082 / 15,986 tok/s`** `--mode fast`).
  - `2× PCIe` `4K` **`+61.6%`**, `120B` **`7,818 / 7,639 tok/s`** `--mode fast`.

### `v0.3.7` / `v0.3.6` / `v0.3.5` — 언어 프로필, 정밀도 프리셋 & VTQ Direct-HMMA 루프라인

- **`v0.3.7`**:
  - 선택형 `--lang-profile ko` (`auto-ko-only` / `force-ko-only`).
  - 영문 특화 `DFlash2-B16` 순정 A/B 검증(`Qwen4-35B` **`806.46 tok/s`** EN Code; `120B` `4+1` **`570.29 tok/s`**).
- **`v0.3.6`**:
  - 원클릭 `--mode lossless` / `--mode fast` 및 개별 플래그(`--route-tau`, `--pf-far-topk`, `--dry-multiplier`).
  - 글로벌 `--lang-profile ko-en|en|latin` 및 순수 영문 64K 드래프트 어휘(`99.86%` 커버리지, OOV `14.4×` 감소).
- **`v0.3.5`**:
  - Volta `HMMA.884` 인과 FlashAttention-2, 제로-스필 4-way 융합 `Gate+Up+SiLU` Direct-`VTQ` MoE 프리필, SMEM 스테이징 128B VTQ 디퀀타이저(`631 GB/s`).
  - 시퀀스 병렬 `TP-EP` 프리필, `chain7`/`chain6` VR MTP(`1× 16GB` `120B` `E[τ]` `3.98 → 7.97`), GPU/AVX2 `int64` 문법 비트마스크.

</details>

---

## 표준 100% 공장 순정 실측 벤치마크

아래 모든 수치는 **오버클럭 없는 100% 공장 순정 상태**에서 표준 `sparkDash`(EN) + `sparkDash-KO` 세트로 실측했습니다:

- **순정 조건**: `877.5 MHz` HBM2, `<= 1,530 MHz` SM, `300 W` SXM2 / `250 W` PCIe TDP, `ECC DBE = 0`, 워밍업 제외 Best-of-3, 환경변수 오버라이드 0개.
- **모드 안내**:
  - `v0.4.2`부터 `vx serve` 및 `vx bench` 기본값은 **100% 무손실** 투기 수락(`relax_r=0.0`)입니다.
  - 아래 표의 `Fast T=0.0` / `Relaxed T=0.0` 열은 `v0.4.2` 이전 가변 완화 프로파일(`--relax 0.30 --relax-prose 0.10`) 기준입니다.
- **순수 프리필**:
  - 단독 `vx-prefill` `pf_hi`(`v0.4.4` 기본 활성; 기존 `v0.3.8` 수치는 `--opt-in pf_hi`로 TTFT 분리 실측) 기준입니다.
  - `--mode fast` 적용 시 `4× NVLink 2.0`은 `Qwen4-35B` **`14,517.8 / 15,082.1 / 15,985.7 tok/s`**, `120B` **`6,764.3 / 7,817.8 / 7,639.3 tok/s`**까지 도달합니다.
- **상세 표**: 전체 10개 도메인 표, `v0.3.9` A/B 결과, 대표본 `KL` 95% CI는 **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**를 참고하세요.

### 1. 표준 6종 `qwen4exp` 토폴로지 (`Qwen4-35B` & `Qwen3.8-Flash-Next 120B`)

| 모델 (`VTQ 1.0`) | V100 토폴로지 (순정) | 병렬화 · 드래프터 | **무손실 `T=0.0`** (`최고` · `코드` · `E[τ]`) | **무손실 `T=0.7`** (`최고` · `코드`) | **Fast `T=0.0`** (`최고` · `코드`) | **순수 프리필 `4K / 16K / 32K`** (`tok/s`) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| **`Qwen4-35B`** (`5.1bpw`) | **`1× V100-16GB`** (PCIe + RAM) | 단일 `VR` + AVX2 `i8`, `DFlash2` | **`391.55`** (`291.82`, `7.97`) | **`351.90`** (`229.02`) | **`387.74`** (`288.04`) | **`4,246.9` / `4,720.6` / `4,450.8`** |
| **`Qwen4-35B`** (`5.1bpw`) | **`2× V100-16GB`** (순수 PCIe) | `TP-EP-2` (`host`, 미스 `0`, `DFlash2`) | **`530.83`** (`529.51`, `9.11`) | **`470.52`** (`389.19`) | **`531.59`** (`531.14`) | **`5,622.7` / `5,574.7` / `5,564.3`** |
| **`Qwen4-35B`** (`5.1bpw`) | **`4× V100-16GB`** (NVLink 2.0) | `TP-EP-4` (미스 `0`, `DFlash2`) | **`742.02`** (`742.02`, `9.33`) | **`662.74`** (`607.96`) | **`787.69`** (`787.69`) | **`14,530.9` / `13,755.8` / `13,525.0`** |
| **`Flash-Next 120B`** (`3.4bpw`) | **`1× V100-16GB`** (PCIe + RAM) | 단일 `VR` + AVX2 `i8`, `mtp.vxd` | **`178.02`** (`115.50`, `7.97`) | **`168.15`** (`103.15`) | **`179.38`** (`112.78`) | **`1,147.9` / `1,914.8` / `1,876.5`** |
| **`Flash-Next 120B`** (`3.4bpw`) | **`2× V100-16GB`** (순수 PCIe) | `PP-2` (`host` + AVX2 `i8`, `mtp.vxd`) | **`271.43`** (`179.42`, `7.15`) | **`248.68`** (`188.55`) | **`257.35`** (`183.73`) | **`1,503.0` / `2,541.3` / `2,755.2`** |
| **`Flash-Next 120B`** (`3.4bpw`) | **`4× V100-16GB`** (NVLink 2.0) | `TP-EP-4` (미스 `0`, `mtp.vxd`) | **`405.07`** (`344.93`, `7.50`) | **`382.58`** (`346.52`) | **`403.31`** (`377.70`) | **`6,702.4` / `6,533.6` / `6,178.0`** |

> **왜 `120B` 대표 티어로 `VTQ-3.4bpw`인가요?**
>
> 코어 `55.05 GB`(유효 `3.50 bpw`)로 `4× 16 GB`(`64 GB`) V100에 `100%` All-VRAM 적재되는 최고 정밀도 `VTQ 1.0` 티어입니다.
>
> 미스 `0`건과 넉넉한 `f16` KV 여유를 동시에 확보할 수 있습니다.

### 2. Mistral 5 (`NemoChonk-Nano-95B-A7B-Preview`, `mistral5` + `mistral5_mtp`) 순정 실측 요약

순정 `V100-SXM2-16GB`(`300 W` TDP, `877.5 MHz` HBM2, `ECC DBE = 0`, `sparkDash` / `sparkDash-KO` 비-JSON 6개 도메인 기준; 상세 표: **[docs/BENCHMARKS.md](docs/BENCHMARKS.md#25-mistral-5-nemochonk-nano-95b-a7b-preview-verified-pure-stock-volta-sm_70-benchmarks)**):

| 토폴로지 (`VTQ 1.0`) | 상주 · 병렬화 | **RAW `T=0.0`** | **무손실 MTP `T=0.0`** (`최고` · `코드` · `E[τ]`) | **무손실 MTP `T=0.7`** (`최고` · `코드`) | **완화 `T=0.0`** (`최고` · `코드`) | **순수 프리필 `4K / 16K / 32K`** (`tok/s`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`1× V100-16GB`** (`4.2bpw`) | `S3` (`21.1–23.2%` VRAM + AVX2 `i8` + MTP Graph) | `74.81` | **`101.85`** (`78.15`, `2.91`) | **`98.12`** (`66.77`) | **`117.27`** (`90.29`) | **`1,639.4` / `1,542.2` / `1,449.9`** |
| **`2× V100-16GB`** (`4.2bpw`, PCIe) | `TP-EP-2` `S3` (`52.4–55.8%` VRAM + `LL8_BF16`) | `105.93` | **`163.86`** (`144.57`, `2.97`) | **`134.64`** (`119.96`) | **`164.23`** (`155.65`) | **`2,181.7` / `1,969.3` / `1,847.2`** |
| **`4× V100-16GB`** (`4.2bpw`, NVL2) | `TP-EP-4` (`100%` VRAM, `LL128_BF16`) | `161.67` | **`417.94`** (`KO Code 259.91` · `EN 237.37`, `5.88`) | **`382.25`** (`238.52`) | **`305.79`** (`278.74`) | **`6,464.4` / `6,425.0` / `6,303.1`** *(c4096: `7,313.7` / `6,615.8` / `6,837.0`)* |
| **`5× Hybrid`** (`5.1bpw`, `1+4`) | `TP4-NVL + EP5-Asym` (`100%` VRAM, `112E` 보조) | `152.99` | **`260.94`** (`256.39`, `2.98`) | **`223.02`** (`211.83`) | **`312.96`** (`282.91`) | **`5,031.1` / `4,679.3` / `4,464.4`** |
| **`6× Hybrid`** (`5.1bpw`, `2+4`) | `TP4-NVL + EP6-Asym` (`100%` VRAM, `192E` 보조) | `144.36` | **`267.79`** (`247.55`, `3.04`) | **`216.04`** (`188.34`) | **`302.80`** (`281.01`) | **`5,200.1` / `4,794.9` / `4,567.1`** |
| **`6× Hybrid`** (`4.2bpw`, `2+4`) | `TP4-NVL + EP6-Asym` (`100%` VRAM, `192E` 보조) | — | **`428.74`** (`KO Code 264.31` · `EN 256.44`, `5.84`) | **`378.70`** (`245.38`) | **`301.44`** (`278.97`) | **`5,850.7` / `5,505.6` / `5,315.9`** *(c4096: `5,950.9` / `5,653.9` / `5,331.0`)* |

### 3. 초대형 프론티어 2-서버 `9× Tesla V100` 순정 실측 요약 (`Mistral 5 Flash 422B` & `DeepSeek-V4.1-Flash`)

100% 공장 순정 클럭(`6× V100-SXM2-16GB` 주 서버 + `2× 16 GB + 1× 32 GB` 원격 서버, `40GbE/RoCEv2 RDMA`, `ECC DBE = 0`, 워밍업 제외 Best-of-3, 엄격 무손실 `--no-relax --no-think --no-reuse`; 전체 10도메인 상세 표: **[docs/BENCHMARKS.md](docs/BENCHMARKS.md#26-deepseek-v41-flash-1214-multi-tier-vtq-opt265-active-3156-bpw-verified-pure-stock-volta-sm_70-benchmarks)**):

| 프론티어 모델 | 토폴로지 · VRAM 상주율 | **무손실 `T=0.0`** (`10도메인 평균` · `최고`) | **무손실 `T=0.7`** (`평균` · `최고`) | **순수 프리필 `4K / 16K / 32K`** (`tok/s`) |
| :--- | :--- | ---: | ---: | ---: |
| **`NemoChonk-Flash-422B`** (`VTQ_NM` + `NM_QP`) | `9× V100` (`4+2+3R` RoCEv2 RDMA, **`100%` All-VRAM**) | **`147.69`** (`220.39` EN Struct · `196.71` KO Guided) | **`138.29`** (`10`도메인 · `213.22`) | **`2,615.5` / `2,590.1` / `2,525.3`** |
| **`NemoChonk-Flash-422B`** (`VTQ_NM` + `NM_QP`) | `9× V100` (`2-노드 RoCEv2 PP + MTP`, **`100%` All-VRAM**) | **`88.79`** (`137.90` EN Struct · `114.92` KO Guided; `C=8`: `214.09` overlap-dec) | **`88.45`** (`10`도메인 · `136.03`) | **`2,627.1` / `3,252.0` / `3,315.8`** *(Local-Head: `2,872.1` / `3,768.9` / `3,892.7`)* |
| **`DeepSeek-V4.1-Flash`** (`VTQ-Opt265`) | `9× V100` (`4+2+3R` RoCEv2 RemoteAux, `72.4%` VRAM) | **`143.83`** (`173.41` EN Code · `170.35` EN Struct) | **`140.41`** (`10`도메인 · `168.95`) | **`1,021.9` / `1,360.0` / `1,415.7`** |
| **`DeepSeek-V4.1-Flash`** (`VTQ-Opt265`) | `9× V100` (`2-노드 RoCEv2 PP`, **`100%` All-VRAM**) | **`123.83`** (`143.61` KO JSON · `138.73` EN Code) | **`105.41`** (`7`도메인 · `122.99`) | **`2,204.8` / `3,465.7` / `3,894.7`** |

<details>
<summary><b>지원되는 특수 · 이기종 Volta 토폴로지 (<code>32GB</code>, 혼합 VRAM, <code>3×</code>, <code>5×/6×</code>, <code>VRS</code> SSD)</b></summary>

- **단일 대용량 / 컴팩트**: `1× V100-32GB`(`Qwen4 VTQ-4.5/5.1bpw` `100%` All-VRAM 최대 `128K` ctx), `Titan V 12GB`(`VR` 오프로드 또는 `VTQ-2.2bpw`).
- **비대칭 혼합 VRAM PCIe**: `16 + 32 GB`(`48 GB` `PP-2`), `16 + 16 + 32 GB`(`64 GB` All-VRAM `PP-3`, `120B 3.4bpw` 미스 `0`건).
- **홀수 카드(`3×`) 및 크로스-NUMA(`SYS`)**: `3× V100` 순수 `EP-3`(`--parallel tp_ep`), `2+1`(`TP-EP-2` + 전용 `DFlash2-B16`), `4×` 크로스-NUMA PCIe.
- **`5×` / `6×` 하이브리드 및 멀티 레플리카**: `1+4 NVLink Hybrid`(`80 GB`에서 `82.7 GB` `5.1bpw`를 구동하는 `Prefix-S3` 포함), `4+1` / `4+2` 듀얼 드래프터, 멀티 레플리카(`--stages "0,1;2,3"`).
- **3계층 `VRAM + RAM + NVMe SSD` (`VRS`)**: 호스트 RAM 부족 시 `O_DIRECT` + `io_uring` 비동기 SSD 스트리밍(`vx-tier`)으로 `Q8_0` / `BF16`(`251 GB`) 구동.
- **커뮤니티 프로필**: **[docs/COMMUNITY_BENCHMARKS.md](docs/COMMUNITY_BENCHMARKS.md)** (실행 플래그 예시: **[docs/OPTIMAL_SETUP_GUIDE.ko.md](docs/OPTIMAL_SETUP_GUIDE.ko.md)** · **[profiles/volta/README.md](profiles/volta/README.md)**).

</details>

---

## 실사용 최적 추론 조합 요약 (`sm_70` V100)

보유한 V100 구성에 맞춰 포맷(`VTQ` vs `FITQ`), 병렬화, 드래프터를 선택하면 실사용 속도가 **`1.3×~2.3×`** 향상됩니다.

| 보유 V100 구성 | `Qwen4-35B` 최적 조합 | `Flash-Next 120B` 최적 조합 | 핵심 토폴로지 원칙 |
| :--- | :--- | :--- | :--- |
| **`1× V100-16GB`** | `qwen4-vtq-5.1bpw` / `qwen4-4.2bpw` *(또는 `vtq-2.2bpw` 미스 0)* | `flash-vtq-3.4bpw` (`>= 96 GB` RAM) | `AVX2 int8` CPU 레인이 PCIe와 병렬 동작; `4.2/2.2bpw`가 VRAM 적중률을 높임. |
| **`1× V100-32GB`** | **`qwen4-vtq-4.5bpw`** (`128K` KV) 또는 **`5.1bpw`** | `flash-vtq-3.4bpw` (`VR` 오프로드) | 단일 카드 `100%` All-VRAM `VTQ` Direct-`HMMA.884` + 동거 `DFlash2-B16`. |
| **`2× V100-16GB`** *(PCIe / NVL2)* | **`qwen4-vtq-5.1bpw`** (`--stages 0,1 --parallel tp_ep`) | `flash-vtq-3.4bpw` (`PP-2`) | **NVLink 없는 순수 PCIe에서도** Qwen4는 `PP-2` 대신 `TP-EP-2 + DFlash2-B16`이 훨씬 빠름! |
| **`4× V100-16GB`** *(64 GB NVL2)* | **`qwen4-vtq-5.1bpw`** (`C=1`: `TP-4`; `C=8+`: `0,1;2,3`) | **`flash-vtq-3.4bpw`** (미스 `0`, `TP-4`) | `100%` 정적 VRAM 절벽 유지(`3.4bpw` 미스 `0`이 `3.7bpw` `98%`보다 `+35%` 빠름). |
| **`6× V100-16GB`** *(96 GB NVL2)* | **`qwen4-vtq-5.1bpw`**: **`4+2`** ([1,002 tok/s](docs/SHOWCASE_QWEN4_1000TOK_V100.ko.md)) | **`flash-vtq-5.1bpw`** (`100%` All-VRAM) | `4× TP-EP-4` (`0,1,2,3`) + `2×` 듀얼 `DFlash2-B16` (`VX_DFLASH2_DEVICE=4`, `DEVICE2=5`). |

- `1×..6×` 복사·실행 템플릿, NUMA 코어 배정, `volta-doctor` 클럭 튜닝 체크리스트: **[docs/OPTIMAL_SETUP_GUIDE.ko.md](docs/OPTIMAL_SETUP_GUIDE.ko.md)**

---

## 상세 문서 안내

| 문서 | 내용 |
| :--- | :--- |
| **[docs/SHOWCASE_QWEN4_1000TOK_V100.ko.md](docs/SHOWCASE_QWEN4_1000TOK_V100.ko.md)** | `6× V100` (`4+2`) `1,002.26 tok/s` 디코드 · `10,148.6 tok/s` `4K` 프리필 쇼케이스 + 순정 비교·재현법 |
| **[docs/OPTIMAL_SETUP_GUIDE.ko.md](docs/OPTIMAL_SETUP_GUIDE.ko.md)** | `1×~6×` PCIe·NVLink 최적 매트릭스, `VTQ` vs `FITQ`, 샘플링·시스템 튜닝 가이드 |
| **[docs/QUALITY_GUIDE.ko.md](docs/QUALITY_GUIDE.ko.md)** | 외국어 혼입·이상한 조어 방지(`--lang-guard`, `min_p`/`top_k`/`dry_multiplier`, BPW 기준선) |
| **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** | 표준 6종 10개 도메인 · `4K/16K/32K` 프리필, Mistral 5 전체 표, 대표본 `KL` 95% CI, 재현 명령 |
| **[docs/COMMUNITY_BENCHMARKS.md](docs/COMMUNITY_BENCHMARKS.md)** | 커뮤니티 실측 벤치마크(`V100-32GB`, `Titan V`, 듀얼소켓 NUMA 등) 및 제출 가이드 |
| **[benchmarks/prompts/README.md](benchmarks/prompts/README.md)** | 재현용 `.tok` / `.json` 프롬프트셋, `SHA256SUMS.txt`, `gen_long_ctx.py` |
| **[docs/MODELS.md](docs/MODELS.md)** | Qwen4, Flash-Next, Mistral 5 전체 모델·드래프터 카탈로그, 3계층 메모리 및 `vx fetch-mtp` |
| **[docs/PRECISION_MODES.md](docs/PRECISION_MODES.md)** | `--mode default\|reproducible\|exact\|lossless\|fast`, Strict vs Relax 규칙 및 `sm_70` KL 공개 |
| **[docs/CLI_AND_ENV.md](docs/CLI_AND_ENV.md)** | 상세 빌드 방법, CLI 레퍼런스, HTTP 루프백 보안, 공식 지원 `VX_*` 환경변수 148종 |
| **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** | 내부 엔진 설계, 3계층 이동 시장, Volta `sm_70` 커널 구조 및 코드베이스 로드맵 |
| **[CHANGELOG.md](CHANGELOG.md)** · **[SECURITY.md](SECURITY.md)** · **[CONTRIBUTING.md](CONTRIBUTING.md)** | 릴리스 이력(`v0.4.5`), 보안 정책 및 기여 가이드 |

---

## 라이선스

- **엔진**: MIT — 자세한 내용은 [LICENSE](LICENSE) 및 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)를 참고하세요.
- **Hugging Face 동반 모델** *(모든 저장소에 업스트림 `LICENSE` 전문 동봉)*:
  - **Qwen4-35B-A3B** 파생 모델: **Apache-2.0**.
  - **Qwen3.8-Flash-Next** 파생 모델: **Qwen Community License 1.0**.
