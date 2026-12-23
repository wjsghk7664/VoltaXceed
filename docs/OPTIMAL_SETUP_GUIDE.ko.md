# NVIDIA Volta (`sm_70`) 실사용 최적 추론 조합 가이드

[English](OPTIMAL_SETUP_GUIDE.md) · **한국어** · [메인 README로](../README.ko.md)

> **문서 목적**: `1장`부터 `6장`까지의 Tesla V100(`16 GB` / `32 GB`, PCIe 및 NVLink2) 실기 검증을 바탕으로 정리한 복사·실행형 실전 가이드입니다.
>
> - **양자화 · 병렬화**: 보유 하드웨어와 작업 목적에 맞는 포맷(`VTQ` vs `FITQ` vs `NL3`) 및 병렬화(`TP-EP` vs `PP` vs `멀티 레플리카`) 선택.
>
> - **드래프터 · 옵션 조합**: 투기 드래프터(`DFlash2-B16` vs `DMTP-v4` vs `@embedded` MTP) 및 수락·샘플링·시스템 튜닝 조합.

---

## 1. 보유 GPU 구성별 최적 조합 요약표

### 1.1 `Qwen4-35B-A3B` (`35B MoE`, `+ 11.52 GB` 호스트 RAM `PLE`)

| 보유 GPU 구성 | 권장 용도 | 추천 모델 (`vx pull`) | 최적 병렬화 · 드래프터 | 핵심 실행 플래그 |
| :--- | :--- | :--- | :--- | :--- |
| **`1× V100-16GB`** *(PCIe/SXM2, `>= 32 GB` RAM)* | **품질·속도 균형 오프로드** | **`VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw`** (`qwen4-vtq-5.1bpw`) 또는 `qwen4-4.2bpw` | 단일 GPU `VR` (`AVX2 int8` `VTQ`/`FITQ` CPU 레인 + `DFlash2-B16`) | `--stages 0 --lang-guard auto` |
| **`1× V100-16GB`** *(PCIe/SXM2, `>= 24 GB` RAM)* | **미스 `0` 저지연 상주** | `VX-Qwen4-35B-A3B-KO-VTQ-2.2bpw` (`qwen4-vtq-2.2bpw`, `~12.5 GB` 코어) | 단일 GPU `100% 코어 VRAM 상주` (`@embedded` MTP 또는 `DFlash2`) | `--stages 0 --lang-guard auto` |
| **`1× V100-32GB`** | **단일 카드 무오프로드 주력** | **`VX-Qwen4-35B-A3B-KO-VTQ-4.5bpw`** (`qwen4-vtq-4.5bpw`) 또는 **`VTQ-5.1bpw`** | 단일 GPU `100% All-VRAM` + 동거 `DFlash2-B16` | `--stages 0 --ctx 32768 --lang-guard auto` *(`4.5bpw`는 `128K` KV 수용)* |
| **`2× V100-16GB` (순수 PCIe, 무-NVLink)** | **PCIe 2장 최고 속도** | **`VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw`** (`qwen4-vtq-5.1bpw`) 또는 **`VTQ-4.5bpw`** | **`TP-EP-2` (`--parallel tp_ep`) + `DFlash2-B16`** *(`PP-2`보다 훨씬 빠름!)* | `--stages 0,1 --parallel tp_ep --lang-guard auto` |
| **`2× V100-16GB` (NVLink2)** | **NVLink 2장 주력 플래그십** | **`VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw`** (`qwen4-vtq-5.1bpw`) | **`TP-EP-2` (NVLink LL16) + `DFlash2-B16`** *(`FITQ-5.1` 대비 최대 `+21.5~31.7%`, `-24 W`)* | `--stages 0,1 --parallel tp_ep --lang-guard auto` |
| **`3× V100-16GB`** *(PCIe 또는 NVLink)* | **단일 사용자 피크 (`C=1~4`)** | **`VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw`** (`qwen4-vtq-5.1bpw`) | **`2+1` 분리**: `2× TP-EP-2` 타깃 + **`1×` 전용 `DFlash2-B16`** (`GPU 2`) | `--stages 0,1 --parallel tp_ep` + `VX_DFLASH2_DEVICE=2` |
| **`4× V100-16GB` (NVLink2)** | **단일(`C=1~2`) vs 다중(`C=8~16`)** | **`VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw`** (`qwen4-vtq-5.1bpw`) | `C=1~2`: **`TP-EP-4` (`4+0`)** · `C=8~16`: **`2× TP-EP-2` 듀얼 레플리카** 또는 `TP-EP-4 --slots 16` | `C=1`: `--stages 0,1,2,3 --parallel tp_ep`<br>`C=8+`: `--stages "0,1;2,3" --parallel tp_ep --slots 8` |
| **`5× V100-16GB` (NVLink2)** | **보조 드래프터 분리 (`4+1`)** | **`VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw`** (`qwen4-vtq-5.1bpw`) | **`4+1` 분리**: `4× TP-EP-4` 타깃 + **`1×` 전용 `DFlash2-B16` / `DMTP-v4`** | `--stages 0,1,2,3 --parallel tp_ep` + `VX_DFLASH2_DEVICE=4` |
| **`6× V100-16GB` (NVLink2)** | **`C=1` `1,002.3 tok/s` 피크 & 통합 `4+2` 서빙** | **`VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw`** (`qwen4-vtq-5.1bpw`) | **`4+2` 분리**: `4× TP-EP-4` 타깃 + `2×` 듀얼 `DFlash2-B16` *(또는 `2× 3-GPU` 듀얼 레플리카)* | `--stages 0,1,2,3 --parallel tp_ep` + `VX_DFLASH2_DEVICE=4 VX_DFLASH2_DEVICE2=5`<br>[쇼케이스 레시피](SHOWCASE_QWEN4_1000TOK_V100.ko.md) 참고 |

---

### 1.2 `Qwen3.8-Flash-Next` (`120B MoE`, `+ 28.80 GB` 호스트 RAM `PLE`)

| 보유 GPU 구성 | 합산 VRAM | 추천 모델 (`vx pull`) | 최적 병렬화 · 메모리 영역 | 핵심 비고 및 실전 스위트스팟 |
| :--- | ---: | :--- | :--- | :--- |
| **`1× V100-16GB` / `1× 32GB`** *(`>= 96 GB` RAM)* | `16–32 GB` | **`VX-P6-Uncensored-VTQ-3.4bpw`** (`flash-vtq-3.4bpw`) 또는 **`FITQ-3.4bpw`** (`flash-3.4bpw`, `55.0 GB` 코어) | 단일 GPU `VR` (`AVX2 int8` `VTQ`/`FITQ` CPU 레인 `||` PCIe, 동봉 `mtp.vxd`) | 호스트 AVX2 `int8` CPU 레인이 PCIe 스트리밍과 `~50:50` 병렬 분담 |
| **`2× V100-16GB` / `16+32 GB`** *(`>= 96 GB` RAM)* | `32–48 GB` | **`VX-P6-Uncensored-VTQ-3.4bpw`** (`flash-vtq-3.4bpw`, `PP-2` 오프로드) 또는 **`VTQ-2.2bpw`** (`flash-vtq-2.2bpw`, `37.4 GB`, 48 GB 전량 상주) | `PP-2` (`--stages auto`, `mtp.vxd`) | `48 GB`(`3×16G` / `16+32G`)에서는 `flash-vtq-2.2bpw`(`37.4 GB`) 또는 `flash-nl3`(`46.5 GB`)가 미스 `0` All-VRAM 동작 |
| **`16+16+32 GB` (순수 PCIe)** | **`64 GB`** | **`VX-P6-Uncensored-VTQ-3.4bpw`** (`flash-vtq-3.4bpw`, `55.05 GB` 코어) | **`PP-3` (`13/13/22` 레이어 분할, 미스 `0`)** | **`64 GB` 정적 VRAM 절벽 원칙**: `3.4bpw`는 100% 정적 VRAM에 들어와 미스 `0`, 반면 `3.7bpw`(`60.1 GB`)는 동적 오프로드로 `~35%` 하락 |
| **`4× V100-16GB` (NVLink2)** | **`64 GB`** | **`VX-P6-Uncensored-VTQ-3.4bpw`** (`flash-vtq-3.4bpw`, `55.05 GB` 코어) | **`TP-EP-4` (`--stages 0,1,2,3 --parallel tp_ep`, 미스 `0`, `128K f16 KV`)** | `64 GB` NVLink 주력 플래그십 (`100%` All-VRAM Direct-`HMMA.884` + `3-peer` `LL16` AllReduce) |
| **`5× V100-16GB` (NVLink2)** | **`80 GB`** | **`VX-P6-Uncensored-VTQ-4.2bpw`** (`flash-vtq-4.2bpw`, `67.63 GB` 코어) | **`1+4 NVLink Hybrid` (`--stages auto`, 미스 `0`)** | `80 GB` 품질·속도 최적점 (`1×` PCIe `PP` 프리픽스 + `4×` NVLink2 `TP-EP-4` 서픽스) |
| **`6× V100-16GB` / `3× V100-32GB`** | **`96 GB`** | **`VX-P6-Uncensored-VTQ-5.1bpw`** (`flash-vtq-5.1bpw`) 또는 **`FITQ-5.1bpw`** (`82.7 GB` 코어) | **All-VRAM `96 GB` (미스 `0`)** | 무손실급 `5.1 bpw`(`28.4 dB` SQNR, `Q8_0` 대비 `KL_mean 0.0029`) 전량 HBM2 상주 |

---

## 2. 실기 검증으로 확인된 5대 핵심 원칙

### 원칙 1 — `VTQ 1.0` vs `FITQ-128`: VRAM 상주 여부에 맞춰 코덱 선택

- **라우팅 전문가가 전부 V100 VRAM에 들어갈 때(`V` 영역: `1×32GB` 또는 `2×~6×` GPU)**: **[VTQ 1.0](https://github.com/wjsghk7664/VTQ)**(`VTQ-2.2bpw .. 5.1bpw`)을 우선 선택하세요.
  - **Direct `HMMA.884` 직결**: `8×128` Quadpair 블록을 Volta 물리 `mma.sync.aligned.m8n8k4` 레지스터 프래그먼트에 1:1 매핑해 소프트웨어 역양자화 병목을 제거합니다.
  - **FP16 수치 정합성**: `Qwen4-35B-A3B` (`n_ff = 512`) `0-ULP` 일치, 일반 `n_ff` 형상 `VTQ_T2..T5` (`R <= 512`) 최대 상대오차 `< 1e-3`.
  - **`2× V100-16GB TP-EP-2` (`5.1 bpw`) 실측**: `FITQ-5.1bpw` 대비 피크 소비전력을 **`17~25 W` 절감하면서 디코드 처리량을 최대 `+21.5%~31.7%` 향상**시킵니다.
- **호스트 RAM에서 콜드 전문가를 스트리밍해야 할 때(`VR` 영역: `1×/2× V100-16GB` PCIe 오프로드)**:
  - **`VTQ 1.0` 호스트 `ram_pool`**: 추가 `down_cc` RAM 오버헤드(`0.00 GB`) 없이 `8×128` Quadpair(`QP`) 슈퍼타일로 직접 적재합니다.
  - **CPU + GPU 동시 병렬**: Volta Direct-`HMMA.884` 텐서 코어 GPU 커널과 무분기 8-와이드 AVX2 `int8` `QP` CPU 전문가 레인을 동시에 구동합니다.
  - **`FITQ-128` 오프로드**: 8-와이드 회전-활성화 AVX2 `int8` CPU 레인을 통해 약 50%의 전문가를 PCIe 전송과 병렬 연산합니다.

### 원칙 2 — 순수 PCIe `2× V100-16GB`에서도 `Qwen4-35B`는 `PP-2` 대신 `TP-EP-2`(`--parallel tp_ep`) 사용

- **`PP-2`가 불리한 이유**:
  - 파이프라인 병렬화(`PP-2`)는 레이어를 순차 분할(`GPU 0 -> GPU 1`)하므로 단일 요청(`C = 1`) 시 한 번에 GPU 1장만 연산합니다.
  - 다층 히든 탭을 추출하는 `DFlash2`를 쓸 수 없어 1-레이어 내장 `@embedded` MTP(`E[τ] ≈ 3.5–5.5`)로 제한됩니다.
- **NVLink 없이도 `TP-EP-2`가 압승하는 이유 (`--stages 0,1 --parallel tp_ep`)**:
  - 호스트 L3 메일박스 AllReduce로 두 V100이 동시 연산(`1.8~1.9×` HBM2 유효 대역폭)하고 **`DFlash2-B16` 16토큰 투기 윈도우(`E[τ] ≈ 8~11+`)** 가 전면 활성화됩니다.
  - **기본 PCIe 전송 (`default` 모드)**: `VX_TP_HOST_FP16=auto`가 F16C FP32 호스트 누산을 유지한 채 양방향 FP16 전송을 활성화해 PCIe 브리지 트래픽을 절반으로 줄입니다.
  - **수동 고정 옵션**: 필요 시 `VX_TP_HOST_FP16=2`(FP16 D2H / FP32 H2D) 또는 `VX_TP_HOST_FP16=0`(전체 FP32 전송)으로 고정할 수 있습니다.

### 원칙 3 — 단일 통합 `4+2` 서버 vs `2× 3-GPU` 듀얼 레플리카 선택

- **단일 통합 `4+2` 서버 (`4× V100 TP-EP-4` 타깃 + `2× V100` 듀얼 `DFlash2-B16`)**:
  - **권장 상황**: 재시작 없이 **단일 요청(`C = 1`) `1,002+ tok/s` 최고 반응 속도**와 다중 슬롯 서빙(`--slots 16..48 --rows 256..512 --max-save 64`)을 한 인스턴스로 처리할 때 적합합니다.
  - **실행 플래그**: `--stages 0,1,2,3 --parallel tp_ep` + `VX_DFLASH2_DEVICE=4 VX_DFLASH2_DEVICE2=5`.
- **대안 `2× 3-GPU` 듀얼 레플리카 (`--stages "0,1;2,3" --parallel tp_ep` + `VX_DFLASH2_DEVICE=4,5`)**:
  - **권장 상황**: 단일 스트림 `1,000 tok/s` 피크보다 독립적인 다중 사용자 동시 요청(`C = 2..16`) 위주 환경에 적합합니다.
  - **장점**: 2장 `TP-EP-2` 레플리카 2개에 전용 `DFlash2` 카드를 각각 붙여 4-way AllReduce 동기화를 생략합니다.

### 원칙 4 — `98%` 대신 반드시 `100% 정적 VRAM` 절벽 안쪽을 유지할 것

- **정적 VRAM 절벽 효과**: 정적 VRAM에 **`100.0%` 상주(미스 `0`)** 하는 양자화 티어가 `98%` 상주 티어보다 실제 속도가 **`+35%~45%` 더 빠릅니다**.
- **`64 GB` V100 예시**: `Qwen3.8-Flash-Next 3.4bpw`(`55.05 GB` 코어)는 100% 정적 VRAM에 상주(미스 `0`)하는 반면, `3.7bpw`(`60.08 GB`)는 동적 미스 추적으로 전환됩니다.
- **사전 점검**: 서빙 전 `vx plan`으로 목표 `--ctx`·`--slots`에서 **전문가 미스 `0`(`V` All-VRAM 영역)** 인지 확인하세요.

```bash
./build-volta/vx plan /path/to/model-00001.gguf --ctx 16384 --slots 4 --notice
```

### 원칙 5 — 작업 특성에 맞는 수락 모드 · 온도 · 가드 선택

| 실제 작업 유형 | 권장 플래그 조합 | 동작 원리 및 품질 보장 |
| :--- | :--- | :--- |
| **일상 코딩 · CLI 에이전트 · 최고 체감 속도** | `--temperature 0 --lang-guard auto --no-think` *(기본 `relax` 활성)* | 품질 게이트 완화 그리디(`relax_r = 0.30`, `prose = 0.10`)로 `E[τ]` `9~11.6`, 코드·JSON `+12~28%` 가속. |
| **수학 · 벤치마크 · 100% 무손실 결정론** | `--temperature 0 --no-relax --lang-guard auto` | **100% 엄격 무손실**: 비투기 타깃 그리디(`--draft 0`)와 `sample_token_ids` 1:1 완전 일치. |
| **창작 · 자연스러운 번역 · 다중 턴 대화** | `--temperature 0.6 --top-p 0.90 --top-k 30 --min-p 0.05 --lang-guard auto` | `temperature > 0` 시 `relax` 자동 해제 → **100% 무손실 투기적 기각 샘플링** ([품질 가이드](QUALITY_GUIDE.ko.md)). |
| **정형 JSON 스키마 · Tool Calling** | OpenAI `response_format: {"type": "json_schema", ...}` + `--lang-guard auto` | JSON 스키마를 정확한 GBNF 마스크로 컴파일; 문법 활성 시 `--lang-guard auto` 자동 비간섭. |
| **장문(`16K ~ 128K`) RAG · 대형 저장소 분석** | `--ctx 32768` *(원거리 프루닝 추가 시 `--mode fast`)* | `v0.4.4+`부터 1-패스 FP16 S4 프리필(`pf_hi`) + cuBLAS 배치 MoE가 `--mode default`에서 **기본 활성**. |

**원칙 5 상세 노트**:

- **샘플링 꼬리 잡음 제어 (`temperature > 0`)**: 타깃 분포를 100% 정확히 보존하며, `min_p 0.05` + `top_k 30`이 `248K` 꼬리 잡음을 차단합니다.
- **순수 한국어 전용 옵션**: 한국어 대화에서 영문 혼입까지 완전히 막으려면 **`--lang-guard auto-ko-only`**(또는 **`force-ko-only`**)를 사용하세요. 자세한 세팅은 **[품질 세팅 가이드](QUALITY_GUIDE.ko.md)** 참고.
- **기본 `v0.4.4` S4 프리필 (`--mode default`)**:
  - `VTQ`/`FITQ`뿐 아니라 일반 `llama.cpp` GGUF(`Q5_K+Q5_1`, `Q6_K+Q8_0`, `Q4_K_M`, `IQ4_XS`)까지 지원합니다.
  - 2-패스 정밀 HiLo 프리필이 필요하면 `--disable pf_hi` 또는 `VX_PF_HILO=1`을 지정하세요.
- **100% 공장 순정 `877.5 MHz` `4× V100 TP-EP-4` 프리필 실측**:
  - `Qwen4 VTQ-5.1bpw`: `4K` **`14,530.9 tok/s`** / `32K` **`13,525.0 tok/s`** (`--mode fast` `32K` **`15,985.7 tok/s`**).
  - `120B Flash-Next VTQ-3.4bpw`: **`6,702.4 / 6,178.0 tok/s`** (`--mode fast` `16K/32K` **`7,817.8 / 7,639.3 tok/s`**).

---

## 3. 실전 복사·실행 템플릿

### 템플릿 A — `2× V100-16GB` (PCIe 또는 NVLink) 고속 `Qwen4-35B` OpenAI 서버

```bash
./build-volta/vx pull qwen4-vtq-5.1bpw --dir ./models/qwen4-vtq51 --yes
./build-volta/vx pull qwen4-dflash2-b16 --dir ./models/dflash2_qwen4 --yes

# NVLink2 서버와 순수 PCIe 2장 서버 모두 동일 명령으로 동작합니다!
VX_DFLASH2_MODEL=./models/dflash2_qwen4 \
./build-volta/vx serve ./models/qwen4-vtq51/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf \
  --stages 0,1 --parallel tp_ep \
  --slots 4 --ctx 16384 \
  --lang-guard auto --opt-in pf_hi \
  --host 127.0.0.1 --port 8080
```

### 템플릿 B — `4× V100-16GB` NVLink `120B Qwen3.8-Flash-Next` (`64 GB` All-VRAM 서버)

```bash
./build-volta/vx pull flash-vtq-3.4bpw --dir ./models/flash-vtq34 --yes

./build-volta/vx serve ./models/flash-vtq34/VX-P6-Uncensored-VTQ-3.4bpw-00001-of-00004.gguf \
  --stages 0,1,2,3 --parallel tp_ep \
  --slots 4 --ctx 32768 \
  --opt-in pf_hi \
  --host 127.0.0.1 --port 8080
```

### 템플릿 C — `6× V100-16GB` `4+2` 타깃 + 듀얼 드래프터 서버 (`VTQ-5.1bpw`, `C=1` `1,002.3 tok/s` 피크)

```bash
VX_DFLASH2_MODEL=./models/dflash2_qwen4 \
VX_DFLASH2_DEVICE=4 VX_DFLASH2_DEVICE2=5 \
./build-volta/vx serve ./models/qwen4-vtq51/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf \
  --stages 0,1,2,3 --parallel tp_ep \
  --slots 16 --rows 256 --ctx 8192 \
  --lang-guard auto \
  --host 127.0.0.1 --port 8080
```

### 템플릿 D — `1× V100-16GB` 단일 카드 PCIe 워크스테이션 (`35B` 또는 `120B` 오프로드)

```bash
# 옵션 1: Qwen4-35B (VTQ-5.1bpw AVX2 CPU 레인 + GPU 하이브리드 오프로드)
./build-volta/vx pull qwen4-vtq-5.1bpw --dir ./models/qwen4-vtq51 --yes
./build-volta/vx chat ./models/qwen4-vtq51/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf \
  --stages 0 --ctx 16384 --lang-guard auto

# 옵션 2: Qwen3.8-Flash-Next 120B 단일 16 GB V100 서빙 (>= 96 GB DDR4 RAM 권장)
./build-volta/vx pull flash-vtq-3.4bpw --dir ./models/flash-vtq34 --yes
./build-volta/vx serve ./models/flash-vtq34/VX-P6-Uncensored-VTQ-3.4bpw-00001-of-00004.gguf \
  --stages 0 --slots 4 --ctx 8192 --opt-in pf_hi --host 127.0.0.1 --port 8080
```

---

## 4. 실기 시스템 튜닝 & 안전 운용 체크리스트

1. **듀얼 소켓 서버 NUMA 바인딩 및 HTTP 워커 코어 여유분 확보**:
   - `./build-volta/vx probe`로 V100이 연결된 NUMA 노드를 확인하고 `numactl --cpunodebind=<NODE> --preferred=<NODE>`로 실행하세요.
   - `--physcpubind`로 물리 코어를 지정할 때는 HTTP SSE 스레드가 `TP-EP` GPU 스핀 워커를 선점하지 않도록 **최소 `N_GPU + 6`개의 로컬 물리 코어**를 배정하세요.
2. **HDD 저장소 사용 시 콜드 스타트 `PLE` 페이지 폴트 방지**:
   - 회전식 HDD에 모델을 둔 경우 부팅 후 한 번 순차 프리워밍해 OS RAM 페이지 캐시에 적재하면 초기 로딩이 약 `3.5×` 빨라지고 디코드 중 탐색 지연이 사라집니다.

   ```bash
   for f in /path/to/model/*.gguf; do dd if="$f" of=/dev/null bs=32M status=none; done
   ```

3. **공장 순정(`300 W` SXM2 / `250 W` PCIe, `877.5 MHz` HBM2) vs [`volta-doctor`](https://github.com/wjsghk7664/volta-doctor) 무플래싱 클럭 튜닝**:
   - **100% 공장 순정 운용**: 별도 설정 없이 즉시 동작하며, [README.ko.md](../README.ko.md) 및 [docs/BENCHMARKS.md](BENCHMARKS.md) 기준표는 공장 기본 전력(`300 W` SXM2 / `250 W` PCIe)과 순정 `877.5 MHz` HBM2에서 검증되었습니다(`ECC DBE = 0`).
   - **선택형 무플래싱 안전 언락 ([`volta-doctor`](https://github.com/wjsghk7664/volta-doctor))**:
     - **공장 순정 TDP 유지 (`300 W` SXM2 / `250 W` PCIe)**: `1,000+ tok/s` 단일 스트림 디코드도 평균 `~275–285 W` 내에서 동작하므로 순정 TDP를 초과해 전력을 높일 필요가 없습니다(발열만 증가).
     - **카드별 Zero-SBE HBM2 수율 탐색**: 유휴 상태에서 각 GPU마다 `sudo volta-doctor probe cliff --card <PCI_BDF> --write-conf`로 안전 마진을 측정·저장하세요.
     - **Tier-1 언락 적용**: `sudo volta-doctor apply vbios --save-cache`, `sudo volta-doctor apply app-clock`, `sudo volta-doctor apply hbm`을 순서대로 적용하세요.
     - **실시간 온도·ECC 가드**: 튜닝 적용 시 `sudo volta-doctor guard`(또는 `sudo volta-doctor install`)를 반드시 함께 운용하세요.
     - **Full-VRAM(`12+ GB`) 상시 서빙 주의**: 카드당 `12 GB` 이상(`TP-EP-2`, `C=16`, `120B` 모델)은 상위 HBM2 뱅크까지 활성화되어 `6.2 GB`/카드 `C=1` 벤치마크보다 Zero-SBE 상한이 낮습니다.
     - **24시간 상시 가드밴드**: 상시 `vx serve` 운용 시 `probe cliff` 기본 가드밴드(`>= 2~3` NDIV 안전 여유)를 반드시 적용하세요.
4. **외부 WebUI · 리버스 프록시 연동 보안**:
   - `vx serve`는 기본적으로 `127.0.0.1` 루프백 보호가 켜져 API 키 없는 교차 출처 브라우저 요청을 차단(`HTTP 403`)합니다.
   - Open WebUI, Continue, Cursor 등 외부 프론트엔드 연동 시 `--api-key <SECRET>`(`VX_API_KEY`) 및 필요 시 `--cors-allow-origin http://localhost:<UI_PORT>`를 지정하세요.
