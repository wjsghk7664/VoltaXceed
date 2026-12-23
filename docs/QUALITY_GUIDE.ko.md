# 한국어·영어 추론 품질 세팅 가이드 (외국어 혼입 · 이상한 단어/조어 방지)

[English](QUALITY_GUIDE.md) · **한국어** · [최적 추론 조합 가이드](OPTIMAL_SETUP_GUIDE.ko.md) · [정밀도 모드 안내](PRECISION_MODES.md) · [메인 README](../README.ko.md)

> **목적**: `Qwen4-35B-A3B` / `Qwen3.8-Flash-Next` 등 `248K` 대형 다국어 어휘를 쓰는 MoE 모델을 `vx serve` / `vx chat`으로 운영할 때의 실전 세팅 기준입니다.
>
> 한자·중국어·일본어·키릴·베트남어 등 외국어 혼입과 이상한 신조어·깨진 어미 생성을 최소화합니다.

---

## 1. 외국어 혼입 · 이상한 단어 생성의 5대 주요 원인

| # | 원인 | 현상 | 핵심 해결책 |
| :-: | :--- | :--- | :--- |
| **1** | **클라이언트가 무제한(`248K`) 샘플링 값을 덮어씀** | 외부 클라이언트가 `min_p=0.0` 등으로 서버 기본값을 덮어써 `248K` 어휘 꼬리에서 외국어·깨진 한글 조각을 뽑음 | 클라이언트·서버 샘플링 강화: **`--temperature 0.6 --top-p 0.90 --top-k 30 --min-p 0.05`** |
| **2** | **`--lang-guard` 미지정 (기본 `off`)** | 한자·일본어·러시아어·아랍어·베트남어·전각 구두점(`，`, `。`)이 간헐적으로 섞임 | **`--lang-guard auto`** (순수 한/영 전용 서비스는 **`--lang-guard force`**) |
| **3** | **모델/양자화 편차 (`KO-LoRA` & `BPW` 절벽)** | 일반 베이스 `Qwen4-35B`는 비가드 외국어 혼입 `87.7×`; `2.2~2.8 bpw`(`KL 0.28~0.52`)는 어미 붕괴·조어 급증 | `Qwen4-35B`: **`VX-Qwen4-35B-A3B-KO-VTQ-4.2~5.1bpw`**<br>`Flash-Next 120B`: **`VX-P6-Uncensored-VTQ-3.4~5.1bpw`** |
| **4** | **`T=0.0` 그리디 + `relax` (`R=0.30/0.10`) 기호 산문** | `[참고]`, `{변수}`, 마크다운 파이프 표 등이 `ProseState`를 `R=0.30`으로 전환해 드래프터 차선 토큰을 수락 | 대화/글쓰기는 **`temperature > 0`** (무손실 rejection sampling), 정밀 그리디는 **`--no-relax`** |
| **5** | **과도한 `repetition_penalty >= 1.15` & 손실 근사 중첩** | 정상 한국어 조사 회피로 신조어·외국어 우회 유발; 손실 근사 옵션 중첩 시 장문 품질 저하 | **`--repeat-penalty 1.0`** 유지, **`--dry-multiplier 0.6`** 사용, `--kv f16` 또는 `--mode lossless`(`f32`) |

**원인별 상세 설명**:

- **원인 #1 (클라이언트 덮어쓰기)**:
  - `vx serve` 기본값은 `temperature=0.7, top_p=0.95, top_k=20, min_p=0.05`입니다.
  - Open WebUI·SillyTavern 등 외부 OpenAI/Ollama 클라이언트가 `temperature=1.0, top_p=1.0, top_k=0, min_p=0.0`을 보내면 서버 기본값을 덮어씁니다.
- **원인 #3 (KO-LoRA 및 BPW)**: 일반 베이스 `Qwen4-35B`는 KO-LoRA 병합본 대비 비가드 외국어 혼입이 `87.7×` 높습니다.
- **원인 #4 (기호 혼용 산문)**: 한국어 설명문 안에 `[참고]`, `{변수}`, 마크다운 표(`|`) 등이 들어가면 코드/구조화 영역(`R=0.30`)으로 전환되어 어색한 조사·조어가 생길 수 있으며, `temperature > 0`에서는 자동으로 `relax=0`이 됩니다.
- **원인 #5 (반복 페널티 & 손실 옵션)**: 정상 한국어 조사(`은/는/이/가/을/를`, `합니다`)를 피하려다 억지 신조어·한자·영어로 도망가며, `--kv i8` (`KL 0.074`), `--route-tau`, `--pf-far-topk 2` 중첩 시 장문 일관성이 저하됩니다.

---

## 2. 용도별 복사·실행 권장 프리셋

### 프리셋 A — 일반 한국어 대화 · 번역 · 글쓰기 (가장 추천)

- **`min_p 0.05` + `top_k 30` + `top_p 0.90` + `temperature 0.6`**: `248K` 꼬리 잡음(외국어·조어)을 99% 차단하고, `T > 0`이므로 **100% 무손실 rejection sampling (`relax=0`)**으로 동작합니다.

```bash
VX_DFLASH2_MODEL=./models/dflash2_qwen4 \
./build-volta/vx serve ./models/qwen4-vtq51/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf \
  --stages 0,1,2,3 --parallel tp_ep \
  --mode default \
  --lang-guard auto \
  --temperature 0.6 --top-p 0.90 --top-k 30 --min-p 0.05 \
  --repeat-penalty 1.0 --dry-multiplier 0.6 --repeat-stop 64 \
  --host 127.0.0.1 --port 8080
```

- **한자/일본어 완전 배제**: 순수 한국어·영어 전용 서비스라면 `--lang-guard auto` 대신 **`--lang-guard force`**를 권장합니다(프롬프트에 한자가 들어가도 가드가 풀리지 않음).
- **전각 구두점 보호**: 최신 `--lang-guard auto`는 `【참고】`, `《제목》`, `，`, `。` 같은 전각 구두점이 프롬프트에 들어와도 가드가 풀리지 않으며 출력에서 계속 차단합니다.

### 프리셋 A-2 — 순수 한국어 대화 · 창작 · 소설 전용 (영문 혼입까지 0% 차단, 선택 옵션!)

> **💡 한국어 대화 유저에게 영어가 자꾸 섞여 나와 불편할 때 (핵심 해결책)**
>
> 기본 `--lang-guard auto` (`ko-en`)는 코딩·기술 대화를 위해 **영문 알파벳을 100% 허용**합니다. 이 때문에 한자를 가드로 막았을 때 다음 후보였던 영어 단어(`Step 1`, `(Pair)`, `important`, `concept` 등)가 한국어 문장에 끼어들 수 있습니다.
>
> **코딩이 아닌 순수 한국어 대화·소설·에세이·고객응대 유저**라면 선택 옵션 **`--lang-guard auto-ko-only`** (또는 **`--lang-guard force-ko-only`** / `--lang-profile ko`)를 켜세요!

```bash
# [선택 옵션] 순수 한국어 대화 전용 (영문·한자·외국어 혼입 0% 차단, 영문 포함 질문은 자동 양보)
VX_DFLASH2_MODEL=./models/dflash2_qwen4 \
./build-volta/vx serve ./models/qwen4-vtq51/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf \
  --stages 0,1,2,3 --parallel tp_ep \
  --mode default \
  --lang-guard auto-ko-only \
  --temperature 0.6 --top-p 0.90 --top-k 30 --min-p 0.05 \
  --repeat-penalty 1.0 --dry-multiplier 0.6 --repeat-stop 64 \
  --host 127.0.0.1 --port 8080
```

- **`--lang-guard auto-ko-only`** (`--lang-guard auto --lang-profile ko`):
  - 챗 템플릿의 `<|im_start|>user` / `<|im_start|>assistant` 역할 헤더는 자동 무시하고, **순수 한국어 질문일 때만 영문·한자·외국어 출력을 0% 차단**합니다.
  - 질문에 영어 단어·코드(`Python`, `API`, `HTTP` 등)가 1개라도 들어오면 자동으로 가드가 양보하므로 코딩·기술 질문도 정상 동작합니다.
  - **영문 시스템 프롬프트 주의**: 클라이언트가 `"You are a helpful assistant."`를 자동 주입하면 `auto-ko-only`가 해제될 수 있으므로, 한국어 시스템 프롬프트 또는 **`--lang-guard force-ko-only`**를 사용하세요.
- **`--lang-guard force-ko-only`** (`--lang-guard force --lang-profile ko`):
  - 프롬프트 내용과 무관하게 **항상 한글·숫자·문장부호·이모지**로만 출력합니다(순수 한국어 소설·롤플레잉·에세이·번역 전용).
- **유연한 대안 (`--ko-en-penalty auto`, `v0.3.9+`)**:
  - `API`·`GPU`·`Python` 같은 전문 용어/약어는 허용하면서 불필요한 영어 산문 단어만 부드럽게 억제합니다.
  - `--lang-guard auto --ko-en-penalty auto` (기본 `1.5`, `[0, 10]` 숫자 지정 또는 요청별 `"vx_ko_en_penalty"`)로 조합하세요.
- **고급 샘플러 (`v0.3.9+`)**:
  - `--top-nsigma <S>` (Top-N-Sigma 노이즈 컷) 및 `--xtc-probability <P> --xtc-threshold <T>` (완전 무손실 XTC 다양성 샘플링)도 투기적 디코딩과 100% 무손실 호환됩니다.

### 프리셋 B — 코딩 · CLI 에이전트 · 수학 · 정밀 분석 (정확도 최우선)

- **`--no-relax` + `T=0.0`**: 드래프터 완화 수락을 끄고 타깃 모델과 **1:1 토큰 동일 무손실 그리디**로 생성합니다.

```bash
VX_DFLASH2_MODEL=./models/dflash2_qwen4 \
./build-volta/vx serve ./models/qwen4-vtq51/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf \
  --stages 0,1,2,3 --parallel tp_ep \
  --mode default --no-relax \
  --lang-guard auto \
  --temperature 0.0 --repeat-stop 64 \
  --host 127.0.0.1 --port 8080
```

- **최대 수치 정밀도(`FP32 KV` + 무손실 S1/`hilo` 커널)**: `--mode default --no-relax` 대신 **`--mode lossless`**를 사용하세요.
- **코드 브레인스토밍 (약간의 다양성)**: `--temperature 0.2 --top-p 0.85 --top-k 20 --min-p 0.05`.

### 프리셋 C — 초고속 프리필 + 고품질 디코드 균형 (하이브리드 추천)

- `--mode fast`는 프리필 가속(`pf_hi + pf_far + pf_lastdead`)과 디코드 완화 수락(`relax`)을 함께 켭니다.
- **속도를 살리면서 한국어 문장 품질을 유지하려면**:
  1. **대화/RAG용**: `--mode fast --lang-guard auto --temperature 0.6 --top-p 0.90 --top-k 30 --min-p 0.05`
     - 프리필은 `--mode fast` 초고속 경로를 타되, 디코드는 `T > 0`이므로 `relax`가 자동 OFF(무손실)로 동작합니다.
  2. **그리디 코딩/문서 분석용**: `--mode fast --no-relax --disable pf_far --lang-guard auto --temperature 0`
     - 장문 원거리 MoE 가지치기(`pf_far`)와 디코드 `relax`만 개별 해제하고, `pf_hi` + `pf_lastdead` 프리필 가속만 유지합니다.

### 프리셋 D — 글로벌 영어·유럽어 전용 서비스 (외국 유저용: 한글·한자 혼입 0%)

- **영어·유럽어 가드**:
  - **`--lang-guard auto-en`** (순수 영어 강제는 **`--lang-guard force-en`**)으로 한글·한자·가나·키릴 등 비영어 스크립트를 차단합니다.
  - 유럽어 악센트(`é, ü, ñ`) 허용 시 **`--lang-guard auto-latin`**을 사용하세요.
- **영문 특화 64K 드래프트 어휘 자동 선택**:
  - 영어+코드+수학 상위 64K 어휘(`assets/qwen4_en_vocab64k_ids.txt`, `assets/qwen38fn_en_vocab64k_ids.txt`, 영어 코퍼스 커버리지 `99.86%`, OOV `14.4×` 감소)를 우선 선택합니다.
  - `vocab64k_en.txt`가 동봉된 영문 특화 드래프터(`Qwen4-35B-A3B-EN-DFlash2-B16`, `VX-P6-EN-DFlash2-B16`) 사용 시 `VX_DFLASH2_VOCAB`를 따로 지정하지 않아도 자동 인식됩니다.

```bash
# Qwen4-35B 글로벌 영어 전용 서버
VX_DFLASH2_MODEL=./models/Qwen4-35B-A3B-EN-DFlash2-B16 \
./build-volta/vx serve ./models/qwen4-vtq51/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf \
  --stages 0,1,2,3 --parallel tp_ep \
  --lang-guard auto-en \
  --temperature 0.6 --top-p 0.90 --top-k 30 --min-p 0.05 \
  --repeat-penalty 1.0 --dry-multiplier 0.6 --repeat-stop 64 \
  --host 127.0.0.1 --port 8080
```

- **순정 `4× V100 NVLink` A/B 검증**:
  - `Qwen4-35B-A3B-EN-DFlash2-B16`: **`806.46 tok/s`**(`EN Code +5.1%`) · **`510.36 tok/s`**(`EN Free JSON +12.0%`).
  - `VX-P6-EN-DFlash2-B16`(`120B`, `4+1`): **`570.29 tok/s`**(`EN Code +11.2%`, `E[τ] = 13.39`) ([docs/BENCHMARKS.md](BENCHMARKS.md)).

---

## 3. OpenAI / Ollama 클라이언트 파라미터 권장값

Open WebUI, SillyTavern, Cursor, Cline 등 외부 클라이언트가 요청 JSON에 자체 샘플링 값을 실어 보내면 **서버 CLI 기본값을 덮어씁니다**. 클라이언트 쪽 설정도 아래 값으로 맞춰 주세요.

| 파라미터 | 대화 · 글쓰기 · 번역 | 코딩 · 분석 · QA | 주의사항 |
| :--- | :---: | :---: | :--- |
| `temperature` | **`0.6`** (`0.5~0.7`) | **`0.0`** (또는 `0.2`) | `>= 0.9` + `min_p=0` 조합은 외국어/조어 급증 |
| `top_p` | **`0.90`** (`0.85~0.92`) | `1.0` (`T=0`) / `0.85` (`T=0.2`) | `1.0` 단독 사용 금지 (`min_p`/`top_k` 병행 필수) |
| `top_k` | **`30`** (`20~40`) | `0` (`T=0`) / `20` (`T=0.2`) | 248K 어휘 꼬리 컷오프 핵심 |
| `min_p` | **`0.05`** (`0.05~0.08`) | `0.0` (`T=0`) / `0.05` (`T=0.2`) | **가장 효과적인 조어·외국어 꼬리 차단 파라미터** |
| `repetition_penalty` | **`1.0`** (최대 `1.05`) | **`1.0`** | **`1.15+` 금지** — 한국어 조사 회피로 이상한 조어·한자 유발 |
| `presence_penalty` / `frequency_penalty` | **`0.0`** | **`0.0`** | 높게 주면 조사·어미가 깨지며 외국어로 우회 |
| `dry_multiplier` | `0.0` (반복 시 **`0.5~0.8`**) | `0.0` | 한국어 조사를 망가뜨리지 않고 구절 반복만 차단 (`dry_allowed_length: 3`) |
| `vx_relax` | 자동 `0` (`T > 0`) | **`0`** (엄격 무손실) | `T=0` 산문에서 어색한 단어가 보이면 `0`으로 해제 |

---

## 4. 모델 · 양자화 티어별 한국어 품질 기준선

| 모델군 | 품질 최적 티어 (권장) | 허용 하한 | 주의 (조어/외국어 급증 구간) |
| :--- | :--- | :--- | :--- |
| **`Qwen4-35B-A3B` (`KO-VTQ` / `KO-FITQ`)** | **`4.5 bpw` / `5.1 bpw`** (`KL 0.046~0.076`, argmax `90~93%`) | `4.2 bpw` (`KL 0.083`) | `2.2~2.8 bpw` (`KL 0.28~0.52`, argmax `74~82%`) · 일반 비-KO 베이스 |
| **`Qwen3.8-Flash-Next` (`120B VTQ` / `FITQ`)** | **`3.4 bpw` / `4.2 bpw` / `5.1 bpw`** (`KL 0.003~0.015`) | `2.8 bpw` (`KL 0.030`) | `2.2 bpw` (`KL 0.067`) |

---

## 5. 증상별 빠른 트러블슈팅

1. **가끔 중국어 한자·일본어·러시아어·베트남어가 1~2단어씩 튀어나옴**
   - `--lang-guard auto` (또는 순수 한/영 환경이면 `--lang-guard force`) 활성화 확인.
   - `VX-Qwen4-35B-A3B-KO-*` (KO-LoRA 병합 모델) 사용 여부 확인.
   - 클라이언트와 서버 모두 **`min_p: 0.05` + `top_k: 30` + `top_p: 0.90` + `temperature: 0.6`** 적용.
2. **한국어인데 사전에 없는 이상한 합성어·깨진 어미가 나옴**
   - 클라이언트 `repetition_penalty`가 `1.1` 이상으로 설정돼 있지 않은지 확인 → **`1.0`으로 복원**하고 반복 방지는 **`dry_multiplier: 0.6`** 사용.
   - `temperature=0` 사용 중이라면 **`--no-relax`** 추가 (또는 `temperature: 0.6, min_p: 0.05`로 전환).
   - `--kv i8`, `--route-tau`, `--pf-far-topk 2` 같은 손실 근사 옵션을 끄고 `--mode default --no-relax` 또는 `--mode lossless`로 재확인.
   - `Qwen4-35B`에서 `2.2~2.8 bpw` 사용 중이라면 `4.2~5.1 bpw`로 상향.
3. **긴 답변에서 같은 문장/단어가 무한 반복됨**
   - 서버에 **`--repeat-stop 64`** 추가 및 요청에 **`dry_multiplier: 0.6, dry_allowed_length: 3`** 적용 (`repetition_penalty`를 올리지 말 것).
4. **프롬프트에 한자 인용이 1번 들어간 뒤부터 이후 멀티턴에 계속 한자가 나옴**
   - `--lang-guard auto`는 대화 히스토리에 외국어 스크립트가 있으면 다국어 대화로 판단해 가드를 해제합니다. 한국어 답변만 원하면 **`--lang-guard force`**를 사용하세요.
5. **한국어 대화/소설/글쓰기인데 영어 단어·영문 병기(`(Pair)`, `Step 1`, `concept` 등)가 자꾸 섞여 나와 불편함**
   - 기본 `--lang-guard auto` (`ko-en`)는 영어를 허용합니다.
   - 순수 한국어 대화 전용이라면 **`--lang-guard auto-ko-only`**(순수 한국어 질문 시 영문+외국어 0% 차단, 영문/코드 질문 시 자동 해제) 또는 **`--lang-guard force-ko-only`**(항상 순수 한국어 출력)를 사용하세요.
   - 기술 약어(`AI`, `API`)를 유지하면서 불필요한 영문 병기만 줄이려면 시스템 프롬프트에 `"불필요한 영문 병기나 영어 소제목 없이 자연스러운 한국어로만 답변하세요."`를 추가하세요.
   - 위 시스템 프롬프트에 `--lang-guard auto --temperature 0.6 --top-p 0.90 --top-k 30 --min-p 0.05`를 조합하면 가장 자연스럽습니다.
