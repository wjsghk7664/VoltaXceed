# VoltaXceed

[English](README.md) · **한국어** · [벤치마크 상세](docs/BENCHMARKS.md) · [모델·드래프터](docs/MODELS.md) · [정밀도 모드](docs/PRECISION_MODES.md) · [CLI·환경변수](docs/CLI_AND_ENV.md) · [아키텍처](docs/ARCHITECTURE.md)

[![Target: NVIDIA Volta sm_70](https://img.shields.io/badge/Target-NVIDIA%20Volta%20sm__70-76B900.svg)](#지원-범위-및-요구-사양)
[![CUDA](https://img.shields.io/badge/CUDA-12.8%20%7C%2012.9-blue.svg)](docs/CLI_AND_ENV.md#1-build-instructions-linux-x86_64--volta-sm_70--cuda-128--129)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

VoltaXceed는 **1~6장의 NVIDIA Volta (`sm_70`) GPU**(Tesla V100 16/32 GB, Titan V)에서 **Qwen3.8-Flash-Next** (`qwen4exp`, 120B MoE)를 고속 추론하기 위해 만든 전용 C++20/CUDA 엔진입니다. 자동 3계층(`VRAM ↔ 고정 RAM ↔ SSD`) 오프로딩, 투기적 디코딩(`MTP` / `DFlash2` / `DMTP`), OpenAI·Ollama 호환 HTTP 서버를 하나의 바이너리로 제공합니다.

### 지원 범위 및 요구 사양
VoltaXceed는 범용 추론 프레임워크가 아니라 V100에 의도적으로 특화된 엔진입니다.
- **GPU**: NVIDIA Volta `sm_70` (`Tesla V100-SXM2 / PCIe 16/32 GB`, `Titan V 12 GB`).
- **플랫폼**: Linux `x86_64` (`AVX2`), **CUDA 12.8 / 12.9** (CUDA 13.x에서 `sm_70` 제거), **NVIDIA 독점 드라이버 `< R590`** (`nvidia-open`은 Volta 미지원).
- **모델**: `Qwen3.8-Flash-Next` GGUF v2/v3 (`general.architecture == "qwen4exp"`), 총 38종 가중치 형식 지원(`1.5–16 bpw`: 캘리브레이션 없는 GGUF 네이티브 `FITQ-128`, 커스텀 `NL3`/`NL4`, 표준 `llama.cpp` 호환 `IQ3_*`..`Q8_0`/`BF16`).
- **검증 안내**: GitHub Actions CI는 호스트 빌드(`-DVX_CUDA=OFF`)와 단위/시뮬레이터 테스트(`CTest 9/9`)만 실행합니다. 아래 실기 V100 벤치마크와 `vx gpu-kcheck` 결과는 보유 V100 서버 실측치이며, 재현 명령은 [docs/BENCHMARKS.md](docs/BENCHMARKS.md#6-reproducing-benchmarks--verification-gates)에 공개되어 있습니다.

---

## 스톡 클럭(`877.5 MHz`) V100 토폴로지별 실측 요약

아래 표는 **오버클럭 없는 기본 `877.5 MHz` HBM2 클럭**의 실기 V100 서버에서 측정한 결과입니다(`VX-P6-Uncensored-NL3-CNY256`, `55.5 GB` 코어, `KV f16`, 무플래그 `--stages auto`). 비표준 `1,053 MHz` HBM2 오버클럭 수치(`~+4.6%~+7.0%` 디코드 차이)는 바로 아래 Strict vs Relax 표(행별 클럭 명시)와 [docs/BENCHMARKS.md](docs/BENCHMARKS.md#5-optional-non-stock-hbm2-overclock-1053-mhz-20--full-precision-sweep)에 별도 표기했습니다.

> **모드·프리필 안내**: `No-MTP`는 순수 자가회귀(`T=1`)입니다. `MTP (relax 0.30)`는 기본 무제약 그리디 완화 수락(`--relax 0.30, prose=0.10`) 기준이며 **엄격 무손실이 아닙니다**. 엄격 무손실(`--no-relax`) 속도는 바로 아래 표에서 나란히 확인할 수 있습니다(Relax 대비 약 8~10% 낮음). 프리필은 기본 `hi+lo`(정확 GEMM)와 옵트인 `--opt-in pf_hi`를 모두 표기합니다.

| V100 토폴로지 (스톡 `877.5 MHz`) | 병렬화 모드 | No-MTP (`256t` / `512t`) | MTP (`relax 0.30`, `256t` / `512t`) | 32K 프리필 (`def hi+lo` / `--opt-in pf_hi`) | 동시 서빙 `N=8` (`steady-sum`, TTFT) |
|---|---|---:|---:|---:|---:|
| **`1× V100-16GB`** (PCIe 오프로드) | 단일 (`VR`) | `51.2` / `53.3 tok/s` | `96.1` / `104.7 tok/s` | `995` / `1,449 tok/s` | `N=4`: `83.3 tok/s` (`1,044 ms`) |
| **`1× V100-32GB`** (PCIe 오프로드) | 단일 (`VR`) | `53.7` / `56.4 tok/s` | `102.4` / `114.0 tok/s` | `973` / `1,436 tok/s` | `135.3 tok/s` (`1,286 ms`) |
| **`2× V100-16GB`** (순수 PCIe) | `PP-2` (2-레인) | `56.7` / `61.8 tok/s` | `130.7` / `134.4 tok/s` | `1,632` / `2,249 tok/s` | `160.1 tok/s` (`1,493 ms`) |
| **`16+32 GB`** (비대칭 PCIe) | `PP-2` (2-레인) | `59.0` / `62.8 tok/s` | `131.5` / `137.4 tok/s` | `1,413` / `1,966 tok/s` | `211.1 tok/s` (`851 ms`) |
| **`16+16+32 GB`** (64 GB 순수 PCIe) | `PP-3` (2-레인, 미스 `0`) | `67.3` / `72.7 tok/s` | `156.5` / `163.7 tok/s` | `1,928` / `2,667 tok/s` | `329.7 tok/s` (`704 ms`) |
| **`3× V100-16GB`** (48 GB NVLink) | `PP-3` | `64.5 tok/s` | `157.0 tok/s` | `2,061` / `2,320 tok/s` (`IQ3`: `3,052`) | `156.5 tok/s` (`IQ3`: `200.0`) |
| **`4× V100-16GB`** (64 GB NVLink 2.0) | `TP-4+EP-4` (미스 `0`) | `106.1` / `114.7 tok/s` | `250.7` / `281.0 tok/s` | `3,504` / `5,437 tok/s` (`IQ3`: `5,611`) | `527.8 tok/s` (`324 ms`) |

9종 전체 스톡 매트릭스(`1×`/`2×` 8-NUMA SXM2 및 `4K`/`16K`/`32K` 상세 포함): [docs/BENCHMARKS.md](docs/BENCHMARKS.md#2-stock-clock-8775-mhz--9-topology-matrix-nl3-cny256-555-gb-core).

---

## 엄격 무손실(`--no-relax`) vs 완화 그리디(`--relax 0.30`) 병기

`--mode default`의 무제약 그리디(`temperature = 0`, 문법 미적용)에서는 완화 그리디 수락(`--relax 0.30, prose=0.10`)이 기본 활성화됩니다. 투기적 디코딩을 유지하면서 타깃과 100% 일치하는 **엄격 무손실 검증**을 원하면 `--no-relax`를 지정하세요(또는 `--mode exact` / `--mode reproducible` / `temperature > 0` / JSON 문법; 단 `--mode reproducible`은 별도 지정이 없으면 드래프트 깊이를 기본 `0`으로 설정합니다).

| 모델 및 하드웨어 (실측 HBM2 클럭 명시) | No-MTP (`T=1`) | **엄격 무손실 (`--no-relax`)** | 완화 그리디 (`--relax 0.30`) | 비고 |
|---|---:|---:|---:|---|
| **`NL3-CNY256`** (`55.5 GB`, `4× NVLink @ 1,053 MHz` OC) + `mtp.vxd` | `98.0 tok/s` | **`261.0 tok/s`** (`2.66×`) | `285.6 tok/s` (`2.91×`) | `#120` 12프롬프트 자연 EOS |
| **`NL3-CNY256`** + `4+1` `vx-p6-ko-dflash2-gen3` (`1,053 MHz` OC) | `98.0 tok/s` | **`276.2 tok/s`** (`2.82×`) | `301.1 tok/s` (`3.07×`) | `B=16` 보조 V100 |
| **`NL3-CNY256`** + `4+1` `vx-p6-ko-dmtp` (`1,053 MHz` OC) | `98.0 tok/s` | **`269.0 tok/s`** (`2.74×`) | `299.3 tok/s` (`3.05×`) | `N=2` Strict: `398.6 tok/s` |
| **`FITQ-3.4bpw`** (`55.0 GB`, imatrix 없음, `4× NVLink`, GPU 2 `877.5 MHz` / 3–5 `1,053 MHz`) + `mtp.vxd` | `103.5 tok/s` | **`157.0 tok/s`** (`1.52×`) | `169.0 tok/s` (`1.63×`) | `NL3-CNY256` 대비 KL `2.48×`↓ · `4+1` DMTP Strict `156.5` / Relax `180.1 tok/s` |
| **`FITQ-2.2bpw`** (`37.4 GB`, imatrix 없음, `3× V100` `48 GB @ 1,053 MHz` OC) + `mtp.vxd` | `68.4 tok/s` | **`126.3 tok/s`** (`1.85×`) | `139.7 tok/s` (`2.04×`) | 48 GB 미스 `0` · `NL3-XXS` 대비 KL `1.55×`↓ |

> **측정 조건 및 트레이드오프 설명**:
> - *왜 `#120` 자연 EOS(`1,053 MHz`)의 `No-MTP`가 `98.0 tok/s`이고 고정 `512t`(`877.5 MHz`)는 `114.7 tok/s`인가*: `#120` 자연 EOS는 짧은 가변 길이 생성(`vx-spec` 프롬프트별 프리필 포함) 기준이며, 고정 `512t` 4도메인 측정은 2,048토큰 구간 평균(스톡 `113.9–114.7 tok/s` / `1,053 MHz` `121.9 tok/s`)입니다. 스톡 `877.5 MHz` 카드에서는 위 `1,053 MHz` Strict 수치 대비 약 5~6% 낮게 측정됩니다.
> - *왜 `FITQ-3.4bpw`가 다중 행 투기 시 `NL3-CNY256`보다 느린가*: `FITQ-128`은 **imatrix 없이 `Q8_0` 대비 KL을 `2.48×` 낮추는 대신**(`0.01124` vs `0.02789`, `argmax 98.7%`), 행별 FWHT-128·트렐리스 상태 디코드 연산(1사이클 LUT 셔플인 `NL3` 대비), 근무손실 `Q8_0` 밀집층, 그리고 해당 `TP-4` 측정 시 GPU 2가 스톡 `877.5 MHz`로 동작한 영향으로 속도를 트레이드오프합니다.

---

## 빠른 시작

### 1. 빌드 (Linux `x86_64`, CUDA 12.8 / 12.9, GCC 13–14)
```bash
cmake -S . -B build-volta -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-volta -j
```
*(GPU가 없는 환경에서는 `-DVX_CUDA=OFF`로 빌드해 `ctest`, `vx sim`, `vx inspect`, `vx plan --cards ...`를 실행할 수 있습니다.)*

### 2. 권장 양자화 모델 선택 (`Hugging Face: karwin7664`)
모든 `karwin7664` 모델 저장소에는 추가 GPU가 필요 없는 공용 1-레이어 `mtp.vxd` (`1.89 GB`)가 동봉되어 있습니다.
- **64 GB 최고 품질 (imatrix 미사용)**: [VX-P6-Uncensored-FITQ-3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.4bpw) (`55.0 GB` 코어, `Q8_0` 대조 `KL 0.01124`, `4× 16 GB` `128K f16 KV` 검증)
- **64 GB 최고 속도**: [VX-P6-Uncensored-NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-CNY256) (`55.5 GB` 코어)
- **48 GB (`3× 16 GB` / `16+32 GB`)**: [VX-P6-Uncensored-FITQ-2.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-2.2bpw) (`37.4 GB`) 또는 [VX-P6-Uncensored-NL3-XXS](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-XXS) (`46.5 GB`)
- **표준 `llama.cpp` 호환 GGUF (`Q4`..`Q8_0`)**: `T4-IQ4XS-IQ4NL`, `T5-Q5K-Q51`, `T6-Q6K-Q80`, `Q8_0` — 전체 16종 목록은 [docs/MODELS.md](docs/MODELS.md) 참고.

### 3. 점검 · 대화 · HTTP 서빙 실행
```bash
# V100 하드웨어 프로브 및 3계층 메모리 계획 확인
./build-volta/vx probe
./build-volta/vx plan /path/to/model-00001-of-00004.gguf --notice

# 터미널 대화형 실행 (엄격 무손실 그리디는 --no-relax 추가)
./build-volta/vx chat /path/to/model-00001-of-00004.gguf --stages auto --no-relax

# OpenAI · Ollama 호환 HTTP 서버 (127.0.0.1:8080)
./build-volta/vx serve /path/to/model-00001-of-00004.gguf --stages auto --host 127.0.0.1 --port 8080
```

---

## 상세 문서 안내

| 문서 | 내용 |
|---|---|
| **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** | 스톡 `877.5 MHz` 9종 토폴로지 매트릭스, Strict vs Relax 대조표, 7단계 FITQ-128 KL·속도 표, 분리된 `1,053 MHz` OC 스윕(`2.96–16 bpw`) 및 재현 명령 |
| **[docs/MODELS.md](docs/MODELS.md)** | `karwin7664` Hugging Face 전체 모델·드래프터 카탈로그(`FITQ`, `NL3`, `NL4`, `T4..Q8_0`, `mtp.vxd`, `DFlash2`, `DMTP`), 3계층 메모리 및 `vx fetch-mtp` 가이드 |
| **[docs/PRECISION_MODES.md](docs/PRECISION_MODES.md)** | `--mode default|reproducible|exact`, Strict vs Relax 수락 규칙, 기본/옵트인 손실 항목별 `sm_70` KL 수치 및 정확 커널 범위 |
| **[docs/CLI_AND_ENV.md](docs/CLI_AND_ENV.md)** | 상세 빌드 방법, CLI 명령어 레퍼런스, HTTP 루프백 보안, 주요 플래그 및 공식 지원 `VX_*` 환경변수 |
| **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** | 내부 엔진 설계, 3계층 이동 시장, Volta `sm_70` 커널 구조 및 전체 소스 디렉터리 지도 |
| **[CHANGELOG.md](CHANGELOG.md)** · **[SECURITY.md](SECURITY.md)** · **[CONTRIBUTING.md](CONTRIBUTING.md)** | 릴리스 이력, 보안 정책 및 기여 가이드 |

## 라이선스
MIT — 자세한 내용은 [LICENSE](LICENSE)와 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)를 참고하세요. Hugging Face 동반 모델은 Apache-2.0 라이선스로 배포됩니다.
