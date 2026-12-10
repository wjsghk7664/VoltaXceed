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

> **`v0.3.1` 주요 성과**: Server B(`Tesla V100-SXM2-16GB`, 혼합 클럭: GPU 2 `877.5 MHz` 스톡 배리어 + GPU 1/3/4/5 OC `1,026–1,080 MHz`, `ECC DBE = 0`; 상세 클럭 `§5.7` 참조) 실사용 **`4.2bpw` / `5.1bpw` 100% 무손실(`--no-relax`)** `sparkDash` · `sparkDash-KO` 실측 기준, **`Qwen4-35B-A3B`** 진성 **`C=16` 풀배치(`rows=128`)**가 **`1,201.0 / 1,179.0 tok/s`**(`v0.3.0` 대비 **`+45.6% / +45.2%`**, `eqBW 3,790 / 3,870 GB/s` = `4×900 GB/s` 스톡 HBM2 R=1 벽의 **`105.3% / 107.5%`** · Server B STREAM `100.5% / 102.6%`, `Code C=16` **`1,032.9 / 1,004.6 tok/s`** = **`90.6% / 91.6%`**)를 기록했습니다. `C=1` `DFlash2 128K`는 `4+0` **`738.1 / 712.0 tok/s`**(`T=0.7` `679.3 / 655.0`, `E[τ]=8.00`) · `4+1` `732.2 / 718.8` · `2× NVLink` **`604.1 / 580.4 tok/s`**(`T=0.7` `481.9 / 459.8`, `E[τ]=7.92/8.00`, `2×900 GB/s`의 `105.9% / 105.8%`), 문법 제약 `DMTP-v4` JSON Guided **`+57.3%` EN (`307.5`) / `+35.1%` KO (`292.2`, `T=0.0`)**, 순수 다중 GPU `vx-prefill` **`10,234 / 9,631 tok/s`**(`4K pf_hi`, `H2D 0 bytes`)를 달성했습니다. **`Qwen3.8-Flash-Next`(`P6-Uncensored`)**는 주력 **`1+4 NVLink Hybrid`**(`5×16G`)에서 `4.2bpw`(100% ALL-VRAM 미스 `0`) **`423.9 tok/s`**(`--slots 2`, `T=0.7` `358.0`, `E[τ]=10.24`, JSON Guided **`+70.8%` EN / `+35.9%` KO**; `--slots 1` `360.1`, JSON Guided `184.7 / 195.1`) · `C=16` **`517.9 tok/s`** · 순수 `vx-prefill` **`3,103 tok/s`**(`H2D 0 bytes`)를 기록했고, **신규 Prefix-S3 `1+4 NVLink Hybrid`**로 `82.73 GB` **`5.1bpw`** 모델을 `5×16GB`(`80 GB` VRAM)에서 **Raw `96.1 tok/s`(`PP-5` 대비 `+55.5%`) · MTP `332.4 tok/s`(`T=0.7` `279.4`, `E[τ]=3.86`, `+39.8%`, EN/KO 20/20 전 항목 압승) · `C=16` `408.8 tok/s`**(`55.3%`)로 가속했습니다. **풀가속(`--relax 0.30` + `--opt-in pf_hi`, 품질 게이트 통과 · 비무손실, 비제약 `T=0.0`)** 적용 시 **`Qwen4`**는 `Struct C=16` **`1,210.7 / 1,190.0 tok/s`**(**`106.1% / 108.5%`**), `Code C=16` **`1,083.0 / 1,083.7 tok/s`**(**`94.9% / 98.8%`**), `Prose C=16` **`801.8 / 833.0 tok/s`**(`+13.1% / +15.7%`), `C=1` EN Code **`679.9 / 624.4 tok/s`**(`+24.2% / +22.4%`)까지 상승하며, **`P6`** `1+4 Hybrid`는 `4.2bpw` **`427.9 tok/s`**(`EN JSON Free 293.0` `+33.4%`, `EN Prose 230.7` `+30.4%`, **`C=16` `552.1 tok/s`** `71.8%`) 및 `5.1bpw` **`361.4 tok/s`**(`PP-5` 대비 `+52.0%`, `C=16` `409.3 tok/s`)를 달성합니다. 전역 밀집 `Q8S` GEMV는 순수 스톡 `877.5 MHz`에서 **`892 GB/s` (`900 GB/s` 물리 한계의 `99.1%`)**를 유지합니다. 상세: [docs/BENCHMARKS.md §5.7](docs/BENCHMARKS.md#57-v031-true-full-batch-c16-rows128-prefix-s3-14-hybrid-l1-grammar-fix--roofline-breakthrough) · [CHANGELOG.md](CHANGELOG.md).

---

## 순수 기본 클럭(`877.5 MHz`) V100 실측 요약

아래 두 표의 모든 수치는 **오버클럭 없는 100% 기본 `877.5 MHz` HBM2 클럭**에서 직접 측정한 실측치입니다(추정치·혼합 클럭 행 없음). 비표준 `1,053 MHz` HBM2 오버클럭 스윕은 [docs/BENCHMARKS.md](docs/BENCHMARKS.md#5-optional-non-stock-hbm2-overclock-1053-mhz-20--full-precision-sweep)에 별도 분리했습니다.

### 1. 토폴로지별 매트릭스 (`Qwen3.8-Flash-Next NL3-CNY256`, `55.5 GB` 코어, 스톡 `877.5 MHz`)

> **모드·프리필 안내**: `No-MTP`는 순수 자가회귀(`T=1`)입니다. `MTP (relax 0.30)`는 기본 무제약 그리디 완화 수락(`--relax 0.30, prose=0.10`) 기준이며 **엄격 무손실이 아닙니다**. 순수 스톡 엄격 무손실(`--no-relax`) 직접 실측치는 바로 아래 2번 표에서 확인할 수 있습니다. 프리필은 기본 `hi+lo`(정확 GEMM)와 옵트인 `--opt-in pf_hi`를 모두 표기합니다.

| V100 토폴로지 (스톡 `877.5 MHz`) | 병렬화 모드 | No-MTP (`256t` / `512t`) | MTP (`relax 0.30`, `256t` / `512t`) | 32K 프리필 (`def hi+lo` / `--opt-in pf_hi`) | 동시 서빙 `N=8` (`steady-sum`, TTFT) |
|---|---|---:|---:|---:|---:|
| **`1× V100-16GB`** (PCIe 오프로드) | 단일 (`VR`) | `51.2` / `53.3 tok/s` | `96.1` / `104.7 tok/s` | `995` / `1,449 tok/s` | `N=4`: `83.3 tok/s` (`1,044 ms`) |
| **`1× V100-32GB`** (PCIe 오프로드) | 단일 (`VR`) | `53.7` / `56.4 tok/s` | `102.4` / `114.0 tok/s` | `973` / `1,436 tok/s` | `135.3 tok/s` (`1,286 ms`) |
| **`2× V100-16GB`** (순수 PCIe) | `PP-2` (2-레인) | `56.7` / `61.8 tok/s` | `130.7` / `134.4 tok/s` | `1,632` / `2,249 tok/s` | `160.1 tok/s` (`1,493 ms`) |
| **`16+32 GB`** (비대칭 PCIe) | `PP-2` (2-레인) | `59.0` / `62.8 tok/s` | `131.5` / `137.4 tok/s` | `1,413` / `1,966 tok/s` | `211.1 tok/s` (`851 ms`) |
| **`16+16+32 GB`** (64 GB 순수 PCIe) | `PP-3` (2-레인, 미스 `0`) | `67.3` / `72.7 tok/s` | `156.5` / `163.7 tok/s` | `1,928` / `2,667 tok/s` | `329.7 tok/s` (`704 ms`) |
| **`3× V100-16GB`** (48 GB NVLink) | `PP-3` | `64.5 tok/s` | `157.0 tok/s` | `2,061` / `2,320 tok/s` (`IQ3`: `3,052`) | `156.5 tok/s` (`IQ3`: `200.0`) |
| **`4× V100-16GB`** (64 GB NVLink 2.0) | `TP-4+EP-4` (미스 `0`) | `106.1` / `114.7 tok/s` | `250.7` / `281.0 tok/s` | `3,504` / `5,437 tok/s` (`IQ3`: `5,611`) | `527.8 tok/s` (`324 ms`) |

9종 전체 스톡 매트릭스(`1×`/`2×` 8-NUMA SXM2 및 `4K`/`16K`/`32K` 상세 포함): [docs/BENCHMARKS.md](docs/BENCHMARKS.md#2-stock-clock-8775-mhz--9-topology-matrix-flash-next-nl3-cny256-555-gb-core).

---

### 2. 순수 기본 클럭(`877.5 MHz`) 엄격 무손실(`--no-relax`) vs 완화 그리디(`--relax 0.30`) 직접 실측

`--mode default`의 무제약 그리디(`temperature = 0`, 문법 미적용)에서는 완화 그리디 수락(`--relax 0.30, prose=0.10`)이 기본 활성화됩니다. 투기적 디코딩을 유지하면서 타깃과 100% 일치하는 **엄격 무손실 검증**을 원하면 `--no-relax`를 지정하세요(또는 `--mode exact` / `--mode reproducible` / `temperature > 0` / JSON 문법; 단 `--mode reproducible`은 별도 지정이 없으면 드래프트 깊이를 기본 `0`으로 설정합니다).

| 모델 및 하드웨어 (전 GPU 순수 스톡 `877.5 MHz`) | No-MTP (`T=1`) | **엄격 무손실 (`--no-relax`)** | 완화 그리디 (`--relax 0.30`) | 비고 |
|---|---:|---:|---:|---|
| **Flash-Next `NL3-CNY256`** (`55.5 GB`, `4× NVLink`) + `mtp.vxd` | `108.1 tok/s` | **`235.8 tok/s`** (`2.18×`) | `256.6 tok/s` (`2.37×`) | `#120` 자연 EOS (`4D 512t` Strict: `259.8 tok/s`) |
| **Flash-Next `NL3-CNY256`** + `4+1` `vx-p6-ko-dmtp` / `dflash2-gen3` | `108.1 tok/s` | **`246.6`** / **`243.7 tok/s`** | `272.0` / `282.1 tok/s` | `#120` 자연 EOS, 보조 V100 스톡 `877.5 MHz` |
| **Flash-Next `FITQ-3.4bpw`** (`55.0 GB`, imatrix 없음, `4× NVLink`) + `4+1` `dmtp` | `85.5 tok/s` | **`162.0 tok/s`** (`mtp`: `143.0`) | **`229.6 tok/s`** (`mtp`: `197.6`) | `4D 512t`; `NL3-CNY256` 대비 KL `1.84× [1.52×, 2.15×]`↓ (`n=2,017`, `Q8_0` 대조); S4 `32K` `2,349 / 3,856 tok/s` |
| **Qwen4-35B-A3B `FITQ-4.5bpw`** (`21.9 GB`, `4× NVLink`) + `@embedded` | `141.5 tok/s` | **`223.4 tok/s`** (`1.58×`) | `235.5 tok/s` (`1.66×`) | `bench12`; `R=8` steady `703.3`; S4 `32K` `5,070 / 7,938`, `128K` `4,273 / 6,354 tok/s` |
| **Qwen4-35B-A3B `FITQ-4.5bpw`** (`4× NVLink`) + `4+1` `DMTP-v3` | `141.5 tok/s` | **`254.3 tok/s`** (`1.80×`) | **`269.6 tok/s`** (`1.91×`) | `bench12` 속도 (`--lang-guard auto`; `komix15` CJK 누출 `0/15`); `calib4` Strict **`286.7 tok/s`** |
| **Qwen4-35B-A3B `FITQ-3.4bpw`** (`17.2 GB`, `4× NVLink`) + `4+1` `DMTP-v3` | `135.0 tok/s` | **`257.4 tok/s`** (`@emb`: `220.9`) | `262.7 tok/s` (`@emb`: `217.1`) | `bench12`; S4 `32K` `5,158 / 8,054 tok/s` |
| **Qwen4-35B-A3B `FITQ-2.2bpw`** (`12.5 GB` 코어 `+ 11.5 GB` RAM PLE, **`1×16G`**) + `@embedded` | `90.4 tok/s` | **`112.5 tok/s`** (`1.24×`) | `133.3 tok/s` (`1.47×`) | 코어 단일 16 GB VRAM 상주(라우팅 엑스퍼트 미스 `0`) + `11.52 GB` 호스트 RAM PLE; S4 `4K` `1,975 / 2,846`, `16K` `1,633 / 2,262 tok/s` |

> **품질·트레이드오프 안내**: 모든 FITQ KL 지표는 각 모델군의 `Q8_0` 기준(`BF16` 아님) teacher-forced 측정과 10,000회 프롬프트-클러스터 부트스트랩 95% 신뢰구간(CI)으로 보고합니다. Flash-Next `FITQ-3.4bpw`는 imatrix 없이 `NL3-CNY256` 대비 KL을 `1.84× [1.52×, 2.15×]` 낮추는 대신(`0.01506` vs `0.02763`, `n_pos=2,017`, `N=12`) 행별 FWHT-128 트렐리스 디코드와 `Q8_0` 밀집층으로 속도를 트레이드오프합니다. Qwen4-35B-A3B `FITQ-2.2..5.1bpw`(`n_pos=4,946`, `N=27`, `KO-Q8_0` 대조)는 `0.51530 → 0.04593`으로 전 구간 단조 감소(`4.5bpw`: `0.07574 [0.0626, 0.0899]`)하며, 상세 신뢰구간 및 중첩 여부는 [docs/BENCHMARKS.md](docs/BENCHMARKS.md#4-calibration-free-gguf-native-fitq-128-quality-ladders-large-sample-kl--95-bootstrap-cis)에 공개했습니다.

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
