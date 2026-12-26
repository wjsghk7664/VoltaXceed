# AdaXceed (`sm_89` Ada Lovelace · `Ada-Dual-8`) 하드웨어 프로파일

> **[English](README.md)** | **한국어**

**AdaXceed** 및 **AdaXceed-Dense** (`adx`, `v0.1.0`)는 **NVIDIA Ada Lovelace (`sm_89`)** 아키텍처를 타깃으로 하며, **GPU 카드명 하드코딩 0%** 원칙하에 **소비자 주력 GeForce RTX 40 시리즈(RTX 4060–4090, Windows WDDM 및 Linux)**를 최우선으로 지원하면서 **워크스테이션·데이터센터 Ada(RTX 6000 Ada, L40S)**까지 하나의 적응형 경로로 최적화합니다.

모든 하드웨어 정책 결정은 런타임 디바이스별 CUDA 텔레메트리(`sm_count`, `l2_bytes`, `max_persisting_l2_bytes`, `optin_smem_bytes`, WDDM/TCC 드라이버 모드, 그리고 GeForce `2×` 풀레이트 `F16Block128` vs 데이터센터 `F32Direct`를 30 us 만에 실측 판별하는 4-워프 `FP8 f32/f16` MMA 사이클 비율 프로브)에서 동적으로 도출됩니다.

- **`AdaPair-S8` Direct-IMMA (`src/arch/ada/adapair_s8_imma_sm89.cuh`)**: 6종 `VTQ 1.0` 티어(`64..69`) 전체를 대상으로 Zero-SMEM, Zero-Shuffle, Zero-`xsum` 대칭 `s8` (`m ^ 0x80`) `mma.m16n8k32` INT8 Tensor Core를 구동합니다. `M=1` 2-슈퍼타일/워프(`64 rows/CTA`), 적응형 Split-K, 그리고 뱅크 충돌 없는 SMEM 스테이징 기반 코얼레스드 `VTQ -> E4M3/128` 프리필을 포함합니다.
- **Zero-Scratch Fused & L2-상주 `NVFP4 -> FP8 E4M3/128` QMMA (`src/arch/ada/ada_nvfp4_e4m3_sm89.cuh`, `ada_fp8_gemm_sm89.cuh`)**:
  - **배치 디코딩 (`M = 32..511`, `C=2..16`)**: `k_ada_nvfp4_fused_fp8_gemm_sm89`가 코얼레스드 `[8×64]` `NVFP4-SP` 로드 + 1사이클 `PRMT` + `cvt.rn.f16x2.e4m3x2` + `__hmul2` + 네이티브 `sm_89` `cvt.rn.satfinite.e4m3x2.f16x2`를 FP8 GEMM 메인루프 안에 직접 융합합니다(**가중치 VRAM 스크래치 `0 B`**, **스트립 분할 `0`**, **레지스터 스필 `0`** — `64×64` `94 regs` / `128×64` `128 regs`).
  - **장문 프리필 (`M >= 512`, `4K..32K`)**: 스크래치가 `32 MiB` 이상이면 L2 상주 2-Pass `64×128` (`305 TFLOPS`, 0-스필)로 자동 전환해 1회 가중치 언팩을 `8..16`개 M-타일에 걸쳐 분할 상각합니다(VRAM 여유가 부족하면 자동으로 Fused Zero-Scratch로 폴백).
  - **적응형 누적 모드**: 실측 `f32/f16 >= 1.35` 시 `F16Block128` (`2×` GeForce 풀레이트: RTX 4090 `660.6 TFLOPS`, 실측 비율 `1.71×`)을, 그렇지 않으면 `F32Direct` (L40S / RTX 6000 Ada 풀레이트)를 자동 선택합니다.
- **배치 프리필 · 풀-VRAM CUDA Graph · 적응형 L2 (`src/dense/engine/hybrid_engine.cu`, `src/arch/ada/ada_l2_policy.cuh`, `ada_policy.h`)**: 모든 동시 슬롯을 단일 패스로 처리하는 `prefill_batch()`, OOM 시 안전하게 eager 폴백하는 배치 풀-VRAM CUDA Graph 캡처, `float4` 벡터화 3-in-1 `k_postnorm_res_rmsnorm_f16`, 그리고 `24 MB..96 MB` Ada L2 캐시 용량에 맞춘 적응형 스트립(`<= 62.5%` L2) 및 L2 영속 윈도우(WDDM `50%` / Linux-TCC `70%`)를 제공합니다.
- **`head_dim=512` Tensor Core FlashPrefill 및 Zero-D2H GPU SpecInfer (`src/dense/kern/gpu_dense_ops.cuh`)**: Gemma 4 Global 어텐션용 `80.5 KiB` `mma.m16n8k16` FlashAttention-2 프리필(`FlashAttn_Glob` `9.74×` 가속), GPU Dense 잔차 SpecInfer(`T=0.7`), 및 GPU 마스킹 그리디 Argmax(`T=0.0` Grammar-Guided)를 제공합니다.

> **검증 상태 (`AdaXceed-Dense v0.1.0` / `CUDAXceed`)**: **1× RTX 4060 Ti 16GB**(가성비 하위 소비자 Ada) 및 **1× RTX 4090 24GB**(플래그십 소비자 Ada) 실기 `sm_89` 전수 벤치마크를 표준 [`sparkDash (EN)` + `sparkDash-KO`](../../benchmarks/prompts/README.md) 세트에서 완료했습니다 (`Best-of-3 excl. warmup`, `lossless=yes`, `adx dense kcheck 0 failure(s)`, `CTest PASS`, 환경변수 0개 기본 AUTO).

---

## Ada 호환 HuggingFace 사전 양자화 모델

AdaXceed는 기존 **`BX-*` (`NVFP4` / `NVFP4+VTQ`)** 및 **`VX-*` (`VTQ`)** 체크포인트를 중복 양자화 없이 풀스피드 `Ada-Dual-8` 경로로 네이티브 실행하며, 기존 허브에 없던 **Ada `Pure QAT NVFP4`** GGUF 체크포인트만 전용으로 신규 배포합니다:

| 모델 | 레시피 | HuggingFace 저장소 | 용량 / VRAM | 권장 Ada 티어 |
| :--- | :--- | :--- | ---: | :--- |
| **Muse-Glimmer-1.5-30B** *(신규)* | **순수 QAT `NVFP4`** (`4.50 bpw`) | [`karwin7664/AX-Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/karwin7664/AX-Muse-Glimmer-1.5-30B-NVFP4) | `14.61 GiB` (`13.89 GiB` VRAM) | RTX 4090 24GB / RTX 6000 Ada / L40S |
| **Muse-Glimmer-1.5-30B 무검열** *(신규)* | **순수 QAT `NVFP4`** (`4.50 bpw`) | [`karwin7664/AX-Muse-Glimmer-1.5-30B-Uncensored-NVFP4`](https://huggingface.co/karwin7664/AX-Muse-Glimmer-1.5-30B-Uncensored-NVFP4) | `14.61 GiB` (`13.89 GiB` VRAM) | RTX 4090 24GB / RTX 6000 Ada / L40S |
| **Muse-Glimmer-1.5-30B Win16G** | `NVFP4` Attn + `VTQ_T3P5` FFN (`3.85 bpw`) | [`karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ) | `12.48 GiB` | RTX 4060 Ti / 4070 Ti Super / 4080 Super 16GB · 4090 |
| **Gemma-4-12B-it** | 순수 `NVFP4` (`4.50 bpw`) | [`karwin7664/BX-Gemma-4-12B-it-NVFP4`](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-NVFP4) | `6.25 GiB` | RTX 4060 8GB / 4070 12GB / 4060 Ti 16GB / 4090 |
| **Gemma-4-31B-it** | 순수 `NVFP4` (`4.50 bpw`) · `Win16G` | [`karwin7664/BX-Gemma-4-31B-it-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-it-NVFP4-VTQ) | `16.10` / `13.98 GiB` | RTX 4090 24GB (`NVFP4`) · 16GB (`Win16G`) |

---

## 타깃 Ada 하드웨어 기준 매트릭스 (텔레메트리 자동 적응)

| SKU / 티어 | 아키텍처 | SM 수 | VRAM | L2 캐시 | 최대 대역폭 | FP8 (`f16`-acc) / INT8 | 권장 레시피 |
| :--- | :---: | ---: | :---: | ---: | ---: | ---: | :--- |
| **RTX 4060 8GB** | `sm_89` | 24 | `8 GB` GDDR6 | `24 MB` | `272 GB/s` | `121.0 TFLOPS` | `Gemma-4-12B` (`NVFP4`/`VTQ`) + 3-Way 하이브리드 오프로드 |
| **RTX 4060 Ti 16GB** *(실기 검증)* | `sm_89` | 34 | `16 GB` GDDR6 | `32 MB` | `288 GB/s` | `176.5 TFLOPS` | `Muse-30B-Win16G` (`12.48 GiB`) 및 `Gemma-4-12B NVFP4` Full-VRAM |
| **RTX 4070 / 4070 Super 12GB** | `sm_89` | 46 / 56 | `12 GB` GDDR6X | `36 / 48 MB` | `504 GB/s` | `233 / 284 TFLOPS` | `Gemma-4-12B NVFP4` Full-VRAM · `Win12G` 30B/31B |
| **RTX 4070 Ti Super 16GB** | `sm_89` | 66 | `16 GB` GDDR6X | `48 MB` | `672 GB/s` | `352.8 TFLOPS` | `Muse-30B-Win16G` (`100%` VRAM + `DFlash-2`) |
| **RTX 4080 Super 16GB** | `sm_89` | 80 | `16 GB` GDDR6X | `64 MB` | `736 GB/s` | `417.8 TFLOPS` | `Muse-30B-Win16G` / `Gemma-4-31B-Win16G` Full-VRAM |
| **RTX 4090 24GB** *(실기 검증)* | `sm_89` | 128 | `24 GB` GDDR6X | `72 MB` | `1,008 GB/s` | `660.6 TFLOPS` | Full-VRAM `AX-Muse-30B-NVFP4` / `Muse-30B-Win16G` / `Gemma-4-12B & 31B` + `C=16` |
| **L40S / RTX 6000 Ada 48GB** | `sm_89` | 142 | `48 GB` GDDR6 | `96 MB` | `864 / 960 GB/s` | `733 / 729 TFLOPS` *(풀레이트 `f32`-acc)* | `Llama-3.3-70B` / `Gemma-4-31B` Full-VRAM (`F32Direct` 자동 선택) |

---

## 실기 검증 결과 (`sparkDash EN + KO`, 순수 디코딩 및 순수 프리필, Best-of-3, `lossless=yes`)

### 1. 순수 AR 디코딩 (`M=1`, `T=0.0`, `E[τ]=1.00`) 및 순수 프리필 (`vx-prefill`, `INT8 KV`, Best-of-3)

| GPU | 모델 및 코덱 | 순수 AR (`code` / `structured`) | `4K` 프리필 | `16K` 프리필 | `32K` 프리필 |
| :--- | :--- | :---: | ---: | ---: | ---: |
| **1× RTX 4060 Ti 16GB** | `Gemma-4-12B` (`NVFP4`) | **`33.77 tok/s`** | **`1,512.0`** | **`799.6`** | **`478.5`** |
| **1× RTX 4060 Ti 16GB** | `Muse-30B-Win16G` (`NVFP4+VTQ`) | **`19.74 tok/s`** | **`962.9`** | **`941.2`** | **`905.9`** |
| **1× RTX 4090 24GB** | **`Gemma-4-12B` (`NVFP4`, `6.24 GiB`)** | **`106.06` / `108.40 tok/s`** *(99.5% 루프라인)* | **`6,670.9`** | **`6,435.4`** | **`5,607.4`** |
| **1× RTX 4090 24GB** | **`Muse-30B-Win16G` (`NVFP4+VTQ`, `12.48 GiB`)** | **`62.71` / `62.70 tok/s`** | **`3,896.6`** | **`4,108.5`** | **`3,984.5`** |
| **1× RTX 4090 24GB** | **`AX-Muse-30B-NVFP4` (`순수 QAT NVFP4`, `13.89 GiB`)** | **`55.32` / `55.37 tok/s`** | **`3,755.2`** | **`3,961.4`** | **`3,847.5`** |
| **1× RTX 4090 24GB** | **`Gemma-4-31B` (`순수 NVFP4`, `16.10 GiB`)** | **`44.16` / `44.82 tok/s`** | **`2,841.0`** | **`2,609.7`** | **`2,254.4`** |

### 2. 다중 요청 순수 디코딩 (`C=1..16`, `DFlash`/`DFlash-2` 무손실, `T=0.0`, Best-of-3, 기본 AUTO)

| 모델 및 코덱 | 워크로드 | GPU | `C=1` 순수 디코딩 | `C=4` 순수 디코딩 | `C=8` 순수 디코딩 | `C=16` 순수 디코딩 (`E2E agg`) | `E[τ]` / `parity` |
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

### 3. 단일 요청 순수 투기 디코딩 (`C=1`, `sparkDash EN + KO`, Best-of-3, `lossless=yes`)

#### A. 1× RTX 4090 24GB — `Gemma-4-12B` (`NVFP4`) 및 `Gemma-4-31B` (`NVFP4`) (`DFlash B=16`, `tok/s (E[τ])`)

| 스위트 / 프롬프트 (`json` vs `json_guided` 분리) | `Gemma-4-12B` `T=0.0` | `Gemma-4-12B` `T=0.7` | `Gemma-4-31B` `T=0.0` | `Gemma-4-31B` `T=0.7` |
| :--- | :---: | :---: | :---: | :---: |
| **EN** `structured_c1` (`1→200`) | **`688.96 (8.50)`** | **`714.52 (9.11)`** | **`448.78 (12.75)`** | **`422.35 (12.14)`** |
| **EN** `code_c1` (`binary_search`) | **`701.34 (8.79)`** | **`679.19 (8.79)`** | **`342.85 (9.81)`** | **`364.24 (10.62)`** |
| **EN** `prose_c1` (hash-map) | `255.75 (3.19)` | `230.17 (2.93)` | `109.00 (3.11)` | `111.00 (3.23)` |
| **EN** `json_c1` (**자유 JSON**) | `400.86 (5.00)` | `415.09 (5.31)` | `241.20 (6.89)` | `237.08 (6.89)` |
| **EN** `json_guided_c1` (**Grammar-Guided**) | **`599.05 (8.23)`** | **`561.04 (7.97)`** | `225.07 (6.71)` | `238.92 (7.29)` |
| **KO** `structured_c1` (`1→200`) | **`759.25 (9.44)`** | **`796.94 (10.20)`** | **`500.54 (14.17)`** | **`466.59 (13.42)`** |
| **KO** `code_c1` (`binary_search`) | **`644.67 (8.23)`** | **`664.16 (8.79)`** | **`399.01 (11.59)`** | **`360.91 (10.62)`** |
| **KO** `prose_c1` (hash-map) | `152.38 (1.89)` | `143.67 (1.85)` | `74.55 (2.12)` | `72.00 (2.09)` |
| **KO** `json_c1` (**자유 JSON**) | `479.30 (6.07)` | `511.58 (6.71)` | `231.39 (6.71)` | `263.04 (7.73)` |
| **KO** `json_guided_c1` (**Grammar-Guided**) | **`572.63 (7.97)`** | **`634.07 (9.11)`** | `247.92 (7.50)` | `264.58 (8.23)` |

#### B. 1× RTX 4090 24GB 및 1× RTX 4060 Ti 16GB — `Muse-30B-Win16G` 및 `AX-Muse-30B-NVFP4` (`DFlash-2 B=16`, `tok/s (E[τ])`)

| 스위트 / 프롬프트 | 4060 Ti `Win16G` `T=0.0` | 4090 `Win16G` `T=0.0` | 4090 `Win16G` `T=0.7` | 4090 `AX-NVFP4` `T=0.0` | 4090 `AX-NVFP4` `T=0.7` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **EN** `structured_c1` | `226.74 (15.94)` | **`746.99 (15.94)`** | **`739.59 (15.94)`** | **`672.66 (15.94)`** | **`666.81 (15.94)`** |
| **EN** `code_c1` | `205.73 (14.50)` | **`664.50 (14.50)`** | **`658.28 (14.50)`** | `504.70 (11.59)` | `528.43 (12.71)` |
| **EN** `prose_c1` | `57.20 (3.98)` | `187.90 (3.98)` | `194.94 (4.18)` | `192.53 (4.55)` | `222.22 (5.31)` |
| **EN** `json_c1` (**자유 JSON**) | `108.68 (7.50)` | `357.88 (7.50)` | `436.00 (9.11)` | `313.81 (7.29)` | `389.08 (9.11)` |
| **EN** `json_guided_c1` (**Grammar**) | `113.20 (7.97)` | `382.46 (8.23)` | `405.81 (8.79)` | `355.51 (8.50)` | `365.76 (8.79)` |
| **KO** `structured_c1` | `227.29 (15.94)` | **`744.36 (15.94)`** | **`738.44 (15.94)`** | **`669.97 (15.94)`** | **`666.75 (15.94)`** |
| **KO** `code_c1` | `176.87 (12.43)` | `570.95 (12.43)` | **`656.65 (14.50)`** | **`607.44 (14.50)`** | **`602.77 (14.50)`** |
| **KO** `prose_c1` | `44.16 (3.07)` | `145.89 (3.11)` | `131.85 (2.77)` | `129.82 (3.07)` | `127.02 (2.97)` |
| **KO** `json_c1` (**자유 JSON**) | `123.32 (8.50)` | `405.27 (8.50)` | **`462.04 (9.81)`** | `332.34 (7.73)` | **`493.22 (11.59)`** |
| **KO** `json_guided_c1` (**Grammar**) | `112.79 (7.97)` | `357.46 (7.73)` | `418.36 (9.11)` | `321.81 (7.73)` | **`480.40 (11.59)`** |

---

## 빌드 및 검증 명령

```bash
# 전체 AdaXceed 프로파일 (MoE + Universal Dense, sm_89 네이티브 SASS)
cmake -S . -B build-adaxceed -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCX_FORK_PROFILE=adaxceed -DVX_WERROR=ON
cmake --build build-adaxceed -j

# 경량 AdaXceed-Dense 프로파일 (Universal Dense/VLM 전용, vx + adx v0.1.0 별칭 생성)
cmake -S . -B build-adx -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCX_FORK_PROFILE=adaxceed-dense -DVX_WERROR=ON
cmake --build build-adx -j

# 버전, Ada 런타임 정책, Zero-Scratch Fused NVFP4->FP8 QMMA 및 6종 VTQ AdaPair-S8 티어 검증
./build-adx/adx --version
./build-adx/adx arch-matrix
./build-adx/adx dense kcheck
```
