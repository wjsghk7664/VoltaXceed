# VoltaXceed

[English](README.md) · **한국어** · [벤치마크 상세](docs/BENCHMARKS.md) · [모델·드래프터](docs/MODELS.md) · [정밀도 모드](docs/PRECISION_MODES.md) · [CLI·환경변수](docs/CLI_AND_ENV.md) · [아키텍처](docs/ARCHITECTURE.md)

[![Target: NVIDIA Volta sm_70](https://img.shields.io/badge/Target-NVIDIA%20Volta%20sm__70-76B900.svg)](#지원-범위-및-요구-사양)
[![CUDA](https://img.shields.io/badge/CUDA-12.8%20%7C%2012.9-blue.svg)](docs/CLI_AND_ENV.md#1-build-instructions-linux-x86_64--volta-sm_70--cuda-128--129)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

VoltaXceed는 **1~6장의 NVIDIA Volta (`sm_70`) GPU**(Tesla V100 16/32 GB, Titan V)에서 **`qwen4exp` 계열 MoE 모델** — **Qwen3.8-Flash-Next** (120B MoE)와 **Qwen4-35B-A3B** (35B MoE) — 을 고속 추론하기 위해 만든 전용 C++20/CUDA 엔진입니다. 자동 3계층(`VRAM ↔ 고정 RAM ↔ SSD`) 오프로딩, 투기적 디코딩(`MTP` / `DFlash2` / `DMTP`), 프롬프트 인지형 `--lang-guard`, OpenAI·Ollama 호환 HTTP 서버를 하나의 바이너리로 제공합니다.

### 지원 범위 및 요구 사양
VoltaXceed는 범용 추론 프레임워크가 아니라 V100에 의도적으로 특화된 엔진입니다.
- **GPU**: NVIDIA Volta `sm_70` (`Tesla V100-SXM2 / PCIe 16/32 GB`, `Titan V 12 GB`).
- **플랫폼**: Linux `x86_64` (`AVX2`), **CUDA 12.8 / 12.9** (CUDA 13.x에서 `sm_70` 제거), **NVIDIA 독점 드라이버 `< R590`** (`nvidia-open`은 Volta 미지원).
- **모델**: `Qwen3.8-Flash-Next` (`48L / 512E`) 및 `Qwen4-35B-A3B` (`40L / 256E`) GGUF v2/v3 (`general.architecture == "qwen4exp"`), 총 38종 가중치 형식 지원(`1.5–16 bpw`: 캘리브레이션 없는 GGUF 네이티브 `FITQ-128`, 커스텀 `NL3`/`NL4`, 표준 `llama.cpp` 호환 `IQ3_*`..`Q8_0`/`BF16`).
- **검증 및 재현성 안내**: GitHub Actions CI는 호스트 빌드(`-DVX_CUDA=OFF`, `CTest 11/11`), ASan+UBSan 새니타이저, Volta `sm_70` CUDA 12.9 컴파일·스모크 검증(`-DVX_WERROR=ON`)을 자동 실행합니다. 아래 실기 V100 벤치마크와 `vx gpu-kcheck` / `vx-prefill pf-kcheck` 결과는 저장소에 포함된 프롬프트셋([`benchmarks/prompts/`](benchmarks/prompts/README.md), `SHA256SUMS.txt`)으로 보유 V100 서버에서 직접 실측했으며, 재현 명령은 [docs/BENCHMARKS.md](docs/BENCHMARKS.md#6-reproducing-benchmarks--verification-gates)에 공개되어 있습니다.

> **`v0.3.2` 주요 성과 (100% 순정 기본 클럭 `877.5 MHz` 기준 — 총 243건 실측, JSON `172/172` 불변성 불일치 `0`, `ECC DBE = 0`)**: **6대 다중 GPU·FITQ P1 버그 수정**(이슈 #25 `FITQ-128` 다중 GPU CPU 스칼라 폴백 `5.7×` 복구, `3× NVLink` `tp_ep` S4 프리필 크래시 수정, `--parallel pp` 내장 MTP 누락 수정, `hc_q8` 유령 절감 제거로 `P6 5.1bpw 1+4 Hybrid` **`+32.4%` 디코드 향상** 및 `TP+EP` RAM 스필 `0`, 하이브리드 서픽스 `chunk/sub` 분리로 `P6 5.1bpw` `32K` 순수 프리필 **`4.79×`** `523.9 → 2,510.0 tok/s`, 비대칭 `16+32 GB` PP 균형 분할 **`+24~28%`**)과 함께 **전체 PCIe · NVLink (`TP 2 / 3 / 4`, `4+1`, `1+4 Hybrid`) 토폴로지를 100% 순정 `877.5 MHz`로 전면 재측정**했습니다. 순정 `877.5 MHz` 기준 **`Qwen4-35B-A3B` (`4.2 / 5.1bpw`)**는 `4+0 NVLink` `C=16` (`rows=128`) 무손실 **`1,316.9 / 1,294.0 tok/s`**(풀가속 **`1,322.1 / 1,307.2`** = `4× 900 GB/s` 물리 한계 대비 **`115.9% / 119.2%`** · STREAM **`127.7% / 131.3%`**, `Code C=16` 무손실 `1,165.9 / 1,143.0` · 풀가속 **`1,209.8 / 1,225.1`**), `2× NVLink` `C=16` **`1,077.5 / 1,102.5 tok/s`**, `C=1` `4+1` **`663.2 / 652.8 tok/s`**(`T=0.7` `607.6 / 598.2`, `E[τ]=7.97`), 순수 `vx-prefill` **`9,649 / 9,617 tok/s`**(`4K pf_hi`)를 달성했습니다. **`Qwen3.8-Flash-Next` (`P6-Uncensored`)**는 `1+4 Hybrid` `4.2bpw`(100% VRAM)에서 **`390.8` EN / `386.9` KO**(`T=0.7` `371.9 / 368.3`), `C=16` **`519.4 / 540.8 tok/s`**, `16K / 32K pf_hi` **`3,653 / 3,419 tok/s`**; `5.1bpw`(Prefix-S3) **`327.2` EN / `322.7` KO**(`PP-5` 대비 **`+50.3%`**), `C=16` **`379.2`**, `32K pf_hi` **`2,510.0 tok/s`**; `4× NVLink` `3.4bpw` **`383.9`**(`C=8` **`594.4`**, `NL3-CNY256` **`400.1`** / `C=8` **`607.5`**); 순수 PCIe `16+16+32 GB` `3.4bpw`(100% 정적 VRAM) **`249.0 tok/s`**(`C=8` **`375.2`**)를 기록했습니다. 전역 밀집 `Q8S` GEMV는 **`892 GB/s` (`900 GB/s`의 `99.1%`)**를 유지합니다. 상세: [docs/BENCHMARKS.md §1.5](docs/BENCHMARKS.md#15-v032-pure-stock-8775-mhz-all-topology-benchmarks-baseline-v032-243-runs) · [CHANGELOG.md](CHANGELOG.md).

---

## 순수 기본 클럭(`877.5 MHz`) 전 토폴로지 V100 실측 (`v0.3.2`)

아래 두 표의 모든 수치는 **`VoltaXceed v0.3.2` · 오버클럭 없는 100% 순정 `877.5 MHz` HBM2 클럭**에서 직접 측정한 실측치입니다(`ECC DBE = 0`, `sparkDash` EN + `sparkDash-KO` KO 워밍업 제외 Best-of-3, JSON `172/172` 불변성 불일치 `0`). 과거 `v0.1.7–v0.3.1` 기준표와 분리된 `1,053 MHz` OC 스윕은 [docs/BENCHMARKS.md](docs/BENCHMARKS.md)에 보존되어 있습니다.

> **모드·프리필 안내**: **Raw**는 비투기 자가회귀(`--no-drafter`, `T=1`), **100% 무손실**은 `--no-relax`(`T=0.0` / `T=0.7` 타깃 분포 완전 일치), **풀가속**은 품질 게이트 통과 완화 그리디(`--relax 0.30, prose=0.10`, 비제약 `T=0.0`, 비무손실) + `--opt-in pf_hi` 기준입니다. **순수 프리필**은 단독 `vx-prefill`(`def` 정확 `hi+lo` / `--opt-in pf_hi`, TTFT 분리) 실측치입니다.

### 1. Qwen3.8-Flash-Next (`120B MoE`, `FITQ` 주력 + `NL3-CNY256`, 순정 `877.5 MHz`)

| V100 토폴로지 (순정 `877.5 MHz`) | 모델 (`bpw`) · 병렬화 | Raw (`T=1`) | **100% 무손실 (`T=0.0` / `T=0.7`)** | **풀가속 (`--relax 0.30`)** | 32K 순수 프리필 (`def` / `--opt-in pf_hi`) | 동시 배치 (`C=8` / `C=16`, overlap) |
|---|---|---:|---:|---:|---:|---:|
| **`1×16 GB`** (PCIe 오프로드) | `FITQ-3.4` (`VR`) | `50.2` | **`115.4`** / `112.6` (`τ 3.98`) | `114.3` (`Code 79.3`) | `874` / `1,152` | *(NL3 `C=4`: `140.3`)* |
| **`1×32 GB`** (PCIe 오프로드) | `FITQ-3.4` / `3.7` (`VR`) | `48.8` / `48.6` | **`117.2`** / `114.5` · `114.7` / `112.3` | `117.0` / `114.2` | `920` / `1,184` · `928` / `1,191` | — |
| **`2×16 GB`** (순수 PCIe) | `FITQ-3.4` (`PP-2`) | `54.6` | **`193.8`** / `186.5` (`τ 3.81`) | `190.1` (`JSON 157.7`) | `1,457` / `1,898` | *(2× NVLink `NL3 C=8`: `282.1`)* |
| **`16+32 GB`** (비대칭 PCIe, Fix #6) | `FITQ-3.4` / `3.7` / `4.2` (`PP-2`) | `52.9` / `52.2` / `53.5` | **`182.7`** (`182.9`) / **`174.1`** / **`177.3`** (`177.6`) | **`182.7`** / **`176.8`** / **`180.4`** | `1,210/1,549` · `1,244/1,589` · `1,249/1,605` | — |
| **`16+16+32 GB`** (64 GB PCIe) | `FITQ-3.4` (`PP-3`, 미스 `0`) | `70.9` | **`249.0`** / `238.9` (`KO 222.3`, `τ 6.07`) | `248.3` (`Code 200.6`) | `1,344` / `1,744` | **`C=8`: `375.2`** (`steady 341.9`) |
| **`16+16+32 GB`** (64 GB PCIe) | `FITQ-3.7` (`PP-3`, `98.3%` VRAM) | `69.7` | **`183.7`** / `177.9` (`τ 5.80`) | `183.1` (`Code 154.1`) | `1,331` / `1,730` | `C=8`: `250.1` (`steady 230.8`) |
| **`4×16 GB NVLink`** (64 GB) | `FITQ-3.4` (`TP-4+EP-4`, 미스 `0`) | `114.4` | **`383.9`** / `363.4` (`τ 7.50`) | `381.8` (`Code 349.6`, `JSON 334.5`) | `1,968` / `2,916` (`4K 4,342`) | **`C=8`: `594.4`** (`steady 555.0`) |
| **`1+4 NVLink Hybrid`** (`5×16G`) | **`FITQ-4.2`** (미스 `0`, 주력) | `104.5` | **`390.8`** / **`371.9`** (`s2 τ 10.20`; `s1 368.5`) | `390.5` (`JSON 320.7`, `Prose 247.4`) | **`2,468`** / **`3,419`** (`16K 3,653`) | **`C=16`: `519.4`** / **`540.8`** (`fa`) |
| **`1+4 NVLink Hybrid`** (`5×16G`) | **`FITQ-5.1`** (`82.7 GB` Prefix-S3) | **`87.8`** (`+53%`) | **`327.2`** / **`299.3`** (`KO 322.7`, `PP-5`比 `+50%`) | **`328.2`** (`JSON 245.9`, `Prose 188.6`) | **`2,175`** / **`2,510`** (`4.79×` Fix #5) | **`C=16`: `379.2`** (`steady 351.1`) |
| **`4×16 GB NVLink`** *(속도 대조)* | `NL3-CNY256` (`TP-4+EP-4`, 미스 `0`) | `114.4` | **`400.1`** / `377.1` (`τ 7.50`) | `396.9` (`Code 368.6`, `JSON 365.1`) | `2,277` / `3,348` (`4K 5,070`) | **`C=8`: `607.5`** (`steady 564.6`) |

*(PCIe `16+16+32 GB` 스위트스팟 안내: `FITQ-3.4bpw`는 `13/13/22` 분할로 3장 전량 100% 정적 VRAM에 들어가 `249.0 tok/s`를 내는 반면, `3.7bpw`는 `dev 2`가 `98.3%` 동적 S3 경로가 됩니다. 추가 `NL3-CNY256` `v0.3.2` 순정 실측: `1×16G` `139.5`, `1×32G` `148.9`, `2×16G NVLink PP-2` `230.4`, `16+32G PCIe` `230.0`, `3×16G PP-3` `263.8 tok/s` — 전체 상세 [docs/BENCHMARKS.md §1.5](docs/BENCHMARKS.md#15-v032-pure-stock-8775-mhz-all-topology-benchmarks-baseline-v032-243-runs).)*

---

### 2. Qwen4-35B-A3B (`35B MoE`, `FITQ 4.2bpw / 5.1bpw`, 순정 `877.5 MHz`)

| V100 토폴로지 (순정 `877.5 MHz`) | 병렬화 · 드래프터 | Raw (`4.2 / 5.1`) | **100% 무손실 (`T=0.0` / `T=0.7`)** | **풀가속 (`--relax 0.30`, `Code / JSON`)** | 순수 프리필 `4K / 32K` (`--opt-in pf_hi`) | **`C=16` (`rows=128`, overlap · `N×900` 대비)** |
|---|---|---:|---:|---:|---:|---:|
| **`1×16 GB`** (오프로드, `4.2bpw`) | 단일 (`VR`, `@emb`) | `86.5` | **`246.3`** / `237.0` (`τ 5.80`) | `244.4` (`Code 220.0`, `JSON 218.2`) | `3,190` / `2,988` | — |
| **`1×32 GB`** (100% VRAM) | 단일 (`DFlash2 128K`) | `113.4` / `111.0` | **`379.3`** (`354.4`) / **`373.4`** (`357.4`) | `376.5` / `370.9` (`Code 350.6 / 333.7`) | `2,118/2,008` · `2,069/1,965` | **`523.0`** / **`539.5`** (`fa`, `189.2%`) |
| **`2×16 GB`** (순수 PCIe) | `PP-2` (`@emb`) | `121.9` / `119.4` | **`345.1`** (`326.5`) / **`317.2`** (`298.2`) | `314.4` (`5.1`, `Code 294.8`, `JSON 302.5`) | `2,271/3,368` · `2,219/3,292` | — |
| **`16+32 GB`** (비대칭 PCIe, `4.2`) | `PP-2` (`@emb`) | `117.2` | **`323.4`** / `305.0` (`τ 5.54`) | `320.5` (`Code 269.4`, `JSON 271.0`) | `2,204` / `2,863` | — |
| **`2×16 GB NVLink`** | **`TP-2+EP-2`** (`DFlash2`) | `148.6` / `146.4` | **`562.9`** (`521.4`) / **`551.6`** (`511.3`, `τ 7.97`) | `559.7` / `546.2` (`Code 530.2 / 497.0`) | `5,772/5,374` · `5,716/5,334` | **`1,077.5`** / **`1,102.5`** (`fa`, `193.3%`) |
| **`3×16 GB NVLink`** (Fix #2) | **순수 `EP-3`** (`DFlash2`) | `118.0` / `116.7` | **`439.3`** (`416.4`) / **`434.6`** (`412.4`) | `437.7` / `431.9` (`Code 408.1 / 393.5`) | `4,738/4,301` · `4,711/4,276` | **`961.1`** / **`995.2`** (`fa`, `116.3%`) |
| **`4+0 NVLink`** | **`TP-4+EP-4`** (`DFlash2`) | `167.8` / `165.0` | **`659.2`** (`606.7`) / **`647.9`** (`595.1`, `τ 7.97`) | `658.2` / `643.4` (`Code 626.9 / 585.6`) | **`9,649/6,874`** · **`9,617/6,793`** | **`1,316.9 / 1,294.0`** (**`fa 1,322.1 / 1,307.2`**, **`115.9–119.2%`**) |
| **`4+1 NVLink`** (+ 보조 V100) | **`TP-4+EP-4`** (`DFlash2`) | `167.8` / `165.0` | **`663.2`** (`607.6`) / **`652.8`** (`598.2`, `τ 7.97`) | **`661.1`** / **`648.2`** (`Code 635.1 / 590.4`) | *(동일 4장 타깃)* | *(4+0 Code `C=16`: **`1,209.8 / 1,225.1`**)* |

> **품질 · `DMTP-v4` · `3× NVLink` 안내**: `DMTP-v4` (`4+0` / `4+1` NVLink)는 무손실 **`589.6 / 577.7 tok/s`**(`EN Prose` **`326.1 / 309.3`**, `KO JSON Guided` **`324.9 / 339.4 tok/s`**)를 기록합니다. `Qwen4` 어텐션 헤드 수(`16`)가 3으로 나누어떨어지지 않아 `3× NVLink --parallel tp_ep`는 **순수 `EP-3`**(밀집층 복제 + 라우팅 엑스퍼트 3분할 NVLink P2P)으로 동작하며, `3× PP-3`(`388.7 tok/s`) 대비 디코드·`C=16`·프리필 전 구간에서 앞섭니다. 모든 FITQ KL 지표(`Q8_0` 대조, 10,000회 부트스트랩 95% CI)는 전 구간 단조 감소하며(`FITQ-3.4bpw`는 `NL3-CNY256` 대비 KL `1.84× [1.52×, 2.15×]`↓), 상세 신뢰구간은 [docs/BENCHMARKS.md §4](docs/BENCHMARKS.md#4-calibration-free-gguf-native-fitq-128-quality-ladders-large-sample-kl--95-bootstrap-cis)에 공개했습니다.

---

## 빠른 시작

### 1. 빌드 (Linux `x86_64`, CUDA 12.8 / 12.9, GCC 13–14)
```bash
cmake -S . -B build-volta -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-volta -j
```
*(GPU가 없는 환경에서는 `-DVX_CUDA=OFF`로 빌드해 `ctest`, `vx sim`, `vx inspect`, `vx plan --cards ...`를 실행할 수 있습니다.)*

### 2. 권장 양자화 모델 선택
- **Qwen3.8-Flash-Next (`Hugging Face: karwin7664`, 공용 `mtp.vxd` 동봉)**:
  - **64 GB 최고 품질 (imatrix 미사용)**: [VX-P6-Uncensored-FITQ-3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.4bpw) (`55.0 GB` 코어, `4× 16 GB` `128K f16 KV` 검증)
  - **64 GB 최고 속도**: [VX-P6-Uncensored-NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-CNY256) (`55.5 GB` 코어)
  - **48 GB (`3× 16 GB` / `16+32 GB`)**: [VX-P6-Uncensored-FITQ-2.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-2.2bpw) (`37.4 GB`) 또는 [VX-P6-Uncensored-NL3-XXS](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-XXS) (`46.5 GB`)
- **Qwen4-35B-A3B (`Hugging Face: karwin7664`, 공식 12/7 MTP `e45bb95` 내장 및 외부 표준 GGUF 호환)**:
  - **주력 플래그십 (`4× 16 GB` `128K f16 KV` / `1× 32 GB`)**: [VX-Qwen4-35B-A3B-KO-FITQ-4.5bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-4.5bpw) (`21.86 GB` 코어 `+ 11.52 GB` RAM PLE) 또는 [VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw) (`17.16 GB` 코어)
  - **`1× 16 GB` 단일 카드 코어 VRAM 상주(라우팅 미스 `0`)**: [VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw) (`12.46 GB` 코어 `+ 11.52 GB` RAM PLE, 총 `23.98 GB`)
  - **풀 8비트 표준 GGUF 및 `4+1` 보조 드래프터**: [VX-Qwen4-35B-A3B-KO-Q8_0](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-Q8_0) (`38.13 GB` 코어) 및 [Qwen4-35B-A3B-KO-DMTP-v4](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-v4) (`770 MiB`, `FITQ-5.1bpw` `m=0.15` + 공식 12/7 MTP `e45bb95` 기반 재증류; 구형 [DMTP-v3](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-v3) 아카이브 병행 제공); 전체 7단계 FITQ(`2.2 → 5.1 bpw`) 및 외부 GGUF 안내: [docs/MODELS.md](docs/MODELS.md).

### 3. 다운로드 · 점검 · 대화 · HTTP 서빙 실행
```bash
# 큐레이션 모델 원커맨드 다운로드(이어받기 + SHA-256 검증) 및 공식 VX_* 환경변수 확인
./build-volta/vx pull --list
./build-volta/vx pull qwen4-4.5bpw --dir ./models/qwen4
./build-volta/vx env

# V100 하드웨어 프로브 및 3계층 메모리 계획 확인
./build-volta/vx probe
./build-volta/vx plan ./models/qwen4/VX-Qwen4-35B-A3B-KO-FITQ-4.5bpw-00001-of-00002.gguf --notice

# 터미널 대화형 실행 (엄격 무손실 그리디는 --temperature 0 --no-relax, Qwen4 한/영 스크립트 가드는 --lang-guard auto 추가)
./build-volta/vx chat /path/to/model-00001.gguf --stages auto --lang-guard auto --temperature 0 --no-relax

# OpenAI · Ollama 호환 HTTP 서버 (127.0.0.1:8080, /metrics 및 스트리밍 Tool Calls 지원)
./build-volta/vx serve /path/to/model-00001.gguf --stages auto --lang-guard auto --host 127.0.0.1 --port 8080
```

---

## 상세 문서 안내

| 문서 | 내용 |
|---|---|
| **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** | 순수 스톡 `877.5 MHz` 9종 토폴로지 및 Strict/Relax 대조표(Flash-Next·Qwen4), 대표본 FITQ-128 KL·95% CI, 분리된 `1,053 MHz` OC 스윕 및 재현 명령 |
| **[benchmarks/prompts/README.md](benchmarks/prompts/README.md)** | 저장소 커밋 재현용 `.tok`/`.json` 프롬프트셋, `SHA256SUMS.txt` 및 `gen_long_ctx.py` |
| **[docs/MODELS.md](docs/MODELS.md)** | Flash-Next(`karwin7664` HF) 및 Qwen4-35B-A3B 전체 모델·드래프터 카탈로그(`FITQ`, `NL3`, `NL4`, `T4..Q8_0`, `@embedded`, `mtp.vxd`, `DFlash2`, `DMTP`), 3계층 메모리 및 `vx fetch-mtp` |
| **[docs/PRECISION_MODES.md](docs/PRECISION_MODES.md)** | `--mode default|reproducible|exact`, Strict vs Relax 수락 규칙, 기본/옵트인 손실 항목별 `sm_70` KL 수치 및 정확 커널 범위 |
| **[docs/CLI_AND_ENV.md](docs/CLI_AND_ENV.md)** | 상세 빌드 방법, CLI 명령어 레퍼런스, `--lang-guard`, HTTP 루프백 보안, 주요 플래그 및 공식 지원 `VX_*` 환경변수 |
| **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** | 내부 엔진 설계, 3계층 이동 시장, Volta `sm_70` 커널 구조, 디렉터리 지도 및 코드 규모·모듈화 로드맵 |
| **[CHANGELOG.md](CHANGELOG.md)** · **[SECURITY.md](SECURITY.md)** · **[CONTRIBUTING.md](CONTRIBUTING.md)** | 릴리스 이력, 보안 정책 및 기여 가이드 |

## 라이선스
MIT — 자세한 내용은 [LICENSE](LICENSE)와 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)를 참고하세요. Hugging Face 동반 모델은 각 업스트림 원작 라이선스를 따르며(모든 리포에 `LICENSE` 전문 동봉), **Qwen4-35B-A3B** 파생 모델·드래프터는 **Apache-2.0**, **Qwen3.8-Flash-Next** 파생 모델·드래프터는 **Qwen Community License 1.0**으로 배포됩니다.
