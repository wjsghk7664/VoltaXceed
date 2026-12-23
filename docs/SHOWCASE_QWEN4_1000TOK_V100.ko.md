# 2017년형 NVIDIA Tesla V100 (`sm_70`, `VTQ-5.1bpw`) 단일 스트림 `1,002.26 tok/s` 디코드 · `4K` 순수 프리필 `10,148.6 tok/s` 돌파 실측 및 완전 재현 레시피

[English](SHOWCASE_QWEN4_1000TOK_V100.md) · **한국어** · [메인 README로](../README.ko.md)

> - **주력 검증 모델**: `Qwen4-35B-A3B-KO` **`VTQ-5.1bpw`** (전문가 `100% ALL-VRAM` 상주, PCIe 오프로드 `0 B`, `--max-tokens 256` 고정)
>
> - **`C = 1` 최고 속도 (순정 `300 W` TDP 내 `volta-doctor` 무플래싱 클럭 튜닝)**: **`1,002.26 tok/s`** (`Median 1,002.20`, `E[τ] = 11.59`, `TTFT = 62.0 ms`, `ECC DBE = 0`)
>
>   - 워밍업 제외 3회 연속 실측: `[1,002.26, 1,001.15, 1,002.20] tok/s`
>
> - **100% 엄격 무손실(`C = 1`, `--no-relax`, `--draft 0` 대비 `sample_token_ids` 1:1 일치)**: **`886.28 tok/s`** (`EN Code`, `E[τ] = 8.32`) · **`872.72 tok/s`** (`KO Structured`, `E[τ] = 9.11`)
>
> - **`T = 0.7` 엄격 무손실 샘플링(`C = 1`, `--no-relax`)**: **`804.50 tok/s`** (`KO Structured`, `E[τ] = 9.33`) · **`768.62 tok/s`** (`EN Structured`) · **`763.28 tok/s`** (`EN Code`)
>
> - **100% 공장 순정 클럭(`300 W` 기본 TDP, `877.5 MHz` HBM2, `<= 1,530 MHz` 순정 SM)**:
>
>   - `EN Code`: **`797.67 tok/s`** (`4+2` 기본 모드, `E[τ] = 10.52`) · **`748.34 tok/s`** (`4+1` `--no-relax`) · **`745.71 tok/s`** (`4+2` `--no-relax`) · **`9,297.7 tok/s`** (`4K` 순수 프리필)
>
> - **순수 프리필(`vx-prefill`, `4× V100 TP-EP-4`, `--opt-in pf_hi`)**: **`10,148.6 tok/s`** (`4K`, `0.404 s`) · **`8,699.7 tok/s`** (`16K`, `1.883 s`) · **`8,537.0 tok/s`** (`32K`, `3.838 s`, `H2D = 0 B`)

<p align="center">
  <img src="../assets/voltaxceed_qwen4_1000tok_live.gif" alt="VoltaXceed Live 1,000+ tok/s Decode on Tesla V100" width="92%" />
</p>

<p align="center">
  <img src="../assets/voltaxceed_qwen4_vtq51_1000tok_mobile.png" alt="VoltaXceed Qwen4-35B-A3B-KO VTQ-5.1bpw 1,002.26 tok/s Mobile Summary" width="58%" />
</p>

---

## 1. 왜 Volta (`sm_70`)에는 전용 추론 엔진과 양자화 코덱이 필요한가

2017년 출시된 **Tesla V100 (`GV100`, `sm_70`)** 은 카드당 `900 GB/s` HBM2 대역폭과 `125 TFLOPS` 텐서 코어 연산력(SXM2 기준 `300 GB/s` 양방향 NVLink 2.0)을 갖추고 있습니다.

하지만 최신 범용 추론 프레임워크에서는 대부분의 실리콘 자원이 유휴 상태로 남습니다.

1. **업스트림 생태계 지원 중단**:
   - CUDA 13.x와 NVIDIA 오픈 커널 드라이버(`R590+`)에서 `sm_70`이 제거되었습니다.
   - `vLLM`·FlashAttention-2·Marlin·FP8 등 주류 커널은 Ampere `sm_80+`(`mma.m16n8k16`) 이상을 전제로 설계되었습니다.
2. **Volta 고유의 `HMMA.884` 물리 레지스터 배치**:
   - 1세대 Volta 텐서 코어는 쿼드페어(Quadpair) 스레드 단위의 `mma.sync.aligned.m8n8k4`(`HMMA.884`) 명령을 사용합니다.
   - 일반 GGUF가 소프트웨어/공유메모리 역양자화를 거치는 반면, **[VTQ 1.0](https://github.com/wjsghk7664/VTQ)** 은 `8×128` 격자 블록을 `HMMA.884` 레지스터 순서에 1:1 직결해(`Qwen4-35B-A3B` `n_ff = 512` `0-ULP` 일치, 가중치 SMEM 스테이징 `0 B`) 병목을 제거합니다.
3. **1-스테이지 `3-Peer` NVLink2 `LL16` AllReduce**:
   - 범용 다단계 배리어 대신 `288`-스레드 `LL16` 피어 직독 커널 1회로 4-GPU NVLink2 메시 AllReduce를 처리합니다.
   - 레이어당 동기화 지연을 마이크로초 단위로 단축합니다.
4. **듀얼 GPU `DFlash2-B16` 비동기 보너스 토큰 룩어헤드**:
   - 보조 V100 2장(`GPU 4` + `GPU 5`)이 다음 `16`-토큰 블록을 타깃 4장 검증과 동시에 선행 드래프팅합니다.
   - 라운드당 평균 수락 토큰을 **`E[τ] = 11.59`**(100% 엄격 무손실 `--no-relax`에서도 `8.32~9.33`)까지 끌어올립니다.

### 사용된 핵심 오픈소스 구성요소

| 구성요소 | 역할 | 저장소 / 링크 |
| :--- | :--- | :--- |
| **VoltaXceed (`v0.3.4`)** | Volta (`sm_70`: V100 & Titan V) 전용 독립 C++20/CUDA 추론 엔진 (`TP-EP`, 3계층 오프로딩, 듀얼 `DFlash2-B16`) | [github.com/wjsghk7664/VoltaXceed](https://github.com/wjsghk7664/VoltaXceed) |
| **VTQ 1.0 (`v1.0.0`)** | 클린룸 `sm_70` `8×128` Quadpair 텐서 코어 격자 양자화 코덱 및 다중 GPU GGUF v3 변환기 (`VTQ_T2..T5`, Apache-2.0) | [github.com/wjsghk7664/VTQ](https://github.com/wjsghk7664/VTQ) |
| **VTQ-5.1bpw 모델** | `Qwen4-35B-A3B-KO` 사전 양자화 GGUF v3 (`VTQ_T5` `5.1 bpw`, `11.52 GB` `PLE` 포함; `2.2 ~ 5.1 bpw` `vx pull` 제공) | [huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw) |
| **DFlash2-B16 드래프터** | 5-레이어 Block-16(`rows = 16`) `Qwen4-35B-A3B` 한/영 증류 투기 드래프터 (`790 MB`, Apache-2.0) | [huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16) |
| **volta-doctor (`v0.1.1`)** | 무플래싱 Soft-vBIOS 언락(순정 `300 W` TDP·VFE 내 `1,912 MHz` SM), Zero-SBE HBM2 탐색기 및 온도·ECC 가드 | [github.com/wjsghk7664/volta-doctor](https://github.com/wjsghk7664/volta-doctor) |

- **VoltaXceed (`v0.3.4`)**: NVIDIA Volta (`sm_70`: Tesla V100 & Titan V) 전용으로 설계되었으며 듀얼 GPU `DFlash2-B16` 룩어헤드를 지원합니다.
- **volta-doctor (`v0.1.1`)**: 공장 순정 `300 W` TDP 및 순정 VFE 전압 범위 내에서 카드별 Zero-SBE HBM2 수율 탐색과 실시간 온도·ECC 가드를 제공합니다.

---

## 2. 정직한 하드웨어 및 통제 환경 명세

결과를 공정하게 평가하고 동일하게 재현할 수 있도록 모든 클럭·전력·냉각·코어 격리·수락 조건을 투명하게 공개합니다.

### 하드웨어 및 `4 + 2` 6-GPU 토폴로지 (`6× NVIDIA Tesla V100-SXM2-16GB`)

- **호스트 시스템**: 듀얼 소켓 `AMD EPYC` (`1.0 TiB` DDR4 ECC RAM), GPU는 **NUMA Node 5** (`물리 코어 40..47`) 직결.
- **메모리 상주 (`100% ALL-VRAM` 전문가 상주, PCIe 오프로드 `0 B`)**:
  - **`VTQ-5.1bpw` 전문가 (`5.16 GB`/카드)**: `Qwen4-35B-A3B-KO`의 모든 MoE 전문가·밀집 가중치·KV/GDN 상태가 HBM2에 100% 상주(`C = 1` 카드당 `6.24 GB`, `expert_misses = 0`).
  - **호스트 RAM `PLE`**: `11.52 GB` `IQ4_NL` 레이어별 토큰 임베딩 테이블(`00003-of-00003` 샤드 동봉)이 호스트 DDR4 페이지 캐시에 `mmap` 상주.
- **`4 + 2` 단일 스트림 룩어헤드 구조**:
  - **타깃 (`4× V100-SXM2-16GB` NVLink2 `TP-EP-4`)**: 카드당 `2,560` 전문가 슬라이스, `VTQ` Direct-`HMMA.884` 커널, `3-peer` NVLink2 `LL16` AllReduce(4-GPU 메시 자동 활성).
  - **투기 드래프터 (`2× V100-SXM2-16GB` 듀얼 `DFlash2-B16`)**: `worker0`(GPU 4) + 비동기 보너스 토큰 룩어헤드 `worker2`(GPU 5)가 타깃 검증과 병렬로 다음 `16`-토큰 블록 선행 생성.
  - **CPU 격리 (타깃)**: `numactl --physcpubind=40,41,42,43,44,45 --preferred=5` (타깃·스케줄러용 물리 코어 6개).
  - **CPU 격리 (드래프터)**: `VX_DFLASH2_WORKER_CPU=46`, `VX_DFLASH2_WORKER2_CPU=47` (`worker0`·`worker2` 전용 물리 코어 2개).

### 공장 순정 `300 W` TDP, 클럭 및 온도·ECC 안전 검증 (`100% 순정 클럭` vs `volta-doctor`)

- **공장 순정 `300 W` 전력 예산 (순정 TDP 초과 전력 해제 `0 W`)**:
  - Tesla V100-SXM2의 공장 출고 기본 TDP(`power.default_limit`)는 **`300.00 W`** 입니다.
  - 100% 순정 클럭 기준치와 `1,002.26 tok/s` `volta-doctor` 쇼케이스 모두 **공장 순정 `300 W` TDP 및 순정 VFE 전압 범위 안**에서 측정되었습니다(`0%` 전력 스로틀링).
- **카드별 클럭 명세 (전 구간 `ECC DBE = 0` 검증)**:
  - **100% 공장 순정 클럭**: `300 W` TDP, `877.5 MHz` HBM2 (`NDIV = 65`), `<= 1,530 MHz` 순정 SM 부스트(6장 동일).
  - **`volta-doctor` 디코드 (`C = 1`, 카드당 `6.24 GB`, 실리콘 절벽 1단계 아래 안전 마진)**:
    - `300 W` 순정 TDP, `1,912 MHz` Soft-vBIOS SM 상한, `27–53°C`, `ECC DBE = 0`.
    - HBM2 `[1053.0, 1093.5, 1080.0, 1080.0, 1093.5, 1107.0] MHz` (`NDIV = [78, 81, 80, 80, 81, 82]`).
  - **`volta-doctor` 프리필 (`vx-prefill` 최대 `32K`, Full-VRAM 2단계 안전 테이블)**:
    - `300 W` 순정 TDP, `29–62°C`, `ECC DBE = 0`.
    - HBM2 `[1053.0, 1026.0, 1026.0, 1053.0, 1053.0, 1080.0] MHz` (`NDIV = [78, 76, 76, 78, 78, 80]`).
- **측정 규약**:
  - **세트**: 표준 `sparkDash`(영문) 및 1:1 동일 난이도 `sparkDash-KO`(한국어), 자유 JSON(`json_c1.json`)과 스키마 강제 JSON(`json_guided_c1.json`) 분리.
  - **조건**: `--max-tokens 256`, `--ctx 4096`, `--reps 4` (워밍업 1회 제외 **Best-of-3** 및 중앙값 병기).
  - **수락 모드 명확 분리**:
    1. **기본 모드 (`T = 0.0`)**: 품질 게이트 통과 완화 투기 수락(`relax_r = 0.30`, 산문 `relax_r_prose = 0.10`).
    2. **100% 엄격 무손실 (`T = 0.0` & `T = 0.7`, `--no-relax`)**:
       - `T = 0.0`: 비투기 `--draft 0` 타깃 디코딩과 `256/256` 토큰 ID가 1:1 일치하는 무손실 그리디.
       - `T = 0.7`: 타깃 분포를 정확히 보존하는 무손실 기각 샘플링.

---

## 3. 전 구간 검증 실측 결과 (`VTQ-5.1bpw`)

### 3.0 100% 공장 순정 클럭(`300 W` / `877.5 MHz` HBM2 / `<= 1,530 MHz` SM) vs `volta-doctor` 클럭 튜닝(`300 W`)

| 구성 (`6×` / `5×` V100-SXM2-16GB, 공장 순정 `300.00 W` TDP, `ECC DBE = 0`) | 클럭 (`HBM2` / `SM 상한`) | `EN Code` 기본 모드 (`T=0.0`) | `EN Code` 100% 엄격 무손실 (`--no-relax`) | `EN Structured` 100% 엄격 무손실 (`--no-relax`) | `4K` 순수 프리필 (`--opt-in pf_hi`) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **100% 공장 순정 클럭 (`4+1` 보조 드래프터)** | `877.5 MHz` / `1,530 MHz` | — | **`748.34 tok/s`** | **`737.02 tok/s`** *(중앙값 `732.49`, `E[τ]=9.04`)* | **`9,297.7 tok/s`** (`0.441 s`) |
| **100% 공장 순정 클럭 (`4+2` 듀얼 드래프터 룩어헤드)** | `877.5 MHz` / `1,530 MHz` | **`797.67 tok/s`** *(중앙값 `745.13`, `E[τ]=10.52`)* | **`745.71 tok/s`** *(중앙값 `700.90`, `E[τ]=9.72`)* | **`698.91 tok/s`** *(중앙값 `694.19`)* | **`9,297.7 tok/s`** (`0.441 s`) |
| **`volta-doctor` 무플래싱 클럭 튜닝 (`4+2`, 동일 `300 W` TDP)** | `1,053–1,107 MHz` / `1,912 MHz` | **`1,002.26 tok/s`** *(중앙값 `1,002.20`, `E[τ]=11.59`, `+25.6%`)* | **`886.28 tok/s`** *(중앙값 `860.27`, `E[τ]=8.32`)* | **`823.22 tok/s`** *(중앙값 `816.52`, `E[τ]=8.69`)* | **`10,148.6 tok/s`** (`0.404 s`) |

### 3.1 10개 도메인 단일 스트림 디코드 (`C = 1`, `VTQ-5.1bpw`, `volta-doctor` `300 W`, `--max-tokens 256`, Best-of-3)

| 도메인 | 프롬프트 세트 | 기본 모드 (`T=0.0`, `R=0.30/0.10`) | `E[τ]` | 100% 엄격 무손실 (`T=0.0`, `--no-relax`) | `E[τ]` | `T=0.7` 엄격 무손실 (`--no-relax`) | `E[τ]` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **EN Code (`binary_search`)** | `sparkDash` | **`1,002.26 tok/s`** *(중앙값 `1,002.20`)* | **`11.59`** | **`886.28 tok/s`** *(중앙값 `860.27`)* | `8.32` | **`763.28 tok/s`** | `7.08` |
| **EN Structured (`1→200`)** | `sparkDash` | **`854.08 tok/s`** *(중앙값 `848.40`)* | `8.90` | **`823.22 tok/s`** *(중앙값 `816.52`)* | `8.69` | **`768.62 tok/s`** | `8.90` |
| **EN JSON (자유 생성)** | `sparkDash` | **`546.55 tok/s`** *(중앙값 `538.81`)* | `5.17` | **`565.57 tok/s`** *(중앙값 `527.91`)* | `5.17` | **`466.86 tok/s`** | `4.61` |
| **EN JSON (스키마 강제)** | `sparkDash` | **`418.69 tok/s`** *(중앙값 `375.95`)* | `4.75` | **`429.24 tok/s`** *(중앙값 `370.14`)* | `4.78` | **`401.23 tok/s`** | `4.72` |
| **EN Prose (해시맵 산문)** | `sparkDash` | **`424.14 tok/s`** *(중앙값 `411.12`)* | `3.59` | **`332.02 tok/s`** *(중앙값 `329.16`)* | `2.84` | **`317.15 tok/s`** | `2.82` |
| **KO Structured (`1→200`)** | `sparkDash-KO` | **`854.63 tok/s`** *(중앙값 `851.35`)* | `9.11` | **`872.72 tok/s`** *(중앙값 `858.81`)* | **`9.11`** | **`804.50 tok/s`** | **`9.33`** |
| **KO Code (`binary_search`)** | `sparkDash-KO` | **`826.13 tok/s`** *(중앙값 `754.05`)* | `8.90` | **`777.99 tok/s`** *(중앙값 `763.94`)* | `8.69` | **`673.80 tok/s`** | `7.22` |
| **KO JSON (자유 생성)** | `sparkDash-KO` | **`603.15 tok/s`** *(중앙값 `602.28`)* | `6.22` | **`500.79 tok/s`** *(중앙값 `486.00`)* | `4.78` | **`606.27 tok/s`** | `6.38` |
| **KO JSON (스키마 강제)** | `sparkDash-KO` | **`409.92 tok/s`** *(중앙값 `366.91`)* | `4.81` | **`392.58 tok/s`** *(중앙값 `391.51`)* | `4.87` | **`423.12 tok/s`** | `5.31` |
| **KO Prose (해시맵 산문)** | `sparkDash-KO` | **`348.61 tok/s`** *(중앙값 `343.86`)* | `3.14` | **`320.41 tok/s`** *(중앙값 `315.36`)* | `2.85` | **`309.68 tok/s`** | `2.92` |

> **워밍업 제외 연속 3회 실측치 (`VTQ-5.1bpw` `EN Code`, `256` 토큰)**: **`1,002.26 / 1,001.15 / 1,002.20 tok/s`**
>
> `중앙값 1,002.20 tok/s` · 검증 라운드 `22`회 · 최소 `TTFT = 62.0 ms` · `ECC DBE = 0`

---

### 3.2 순수 프리필 처리량 (`vx-prefill`, `VTQ-5.1bpw`, `4× V100 TP-EP-4`, `--opt-in pf_hi`, `H2D = 0 B`)

| 컨텍스트 길이 | `VTQ-5.1bpw` Best-of-3 (`중앙값`) | 소요 시간 | 호스트-디바이스 오프로드 |
| :--- | ---: | ---: | :--- |
| **`4K` (`4,096` 토큰)** | **`10,148.6 tok/s`** *(`9,652.0`)* | **`0.404 s`** | `0.00 GB` (`100% VRAM`) |
| **`16K` (`16,384` 토큰)** | **`8,699.7 tok/s`** *(`8,560.6`)* | **`1.883 s`** | `0.00 GB` (`100% VRAM`) |
| **`32K` (`32,768` 토큰)** | **`8,537.0 tok/s`** *(`8,533.3`)* | **`3.838 s`** | `0.00 GB` (`100% VRAM`) |

---

## 4. 단계별 완전 재현 레시피

### Step 1 — `VoltaXceed` 빌드 및 `VTQ-5.1bpw` + `DFlash2-B16` 다운로드

```bash
# 1. Volta (sm_70, CUDA 12.8 / 12.9) 타깃 빌드
cmake -S . -B build-volta -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-volta --target vx vx-prefill -j

# 2. Qwen4-35B-A3B-KO VTQ-5.1bpw (11.52 GB PLE 포함 3개 샤드 전체) 및 Block-16 DFlash2 다운로드
./build-volta/vx pull qwen4-vtq-5.1bpw --dir ./models/VTQ-5.1bpw --yes
./build-volta/vx pull qwen4-dflash2-b16 --dir ./models/DFlash2-B16 --yes

# 3. 16K · 32K 장문 프리필 토큰 파일 생성 (`ctx_4k.tok`는 저장소에 기본 포함)
python3 ./benchmarks/prompts/qwen4_35b/gen_long_ctx.py
```

### Step 2 — (선택) [`volta-doctor`](https://github.com/wjsghk7664/volta-doctor) 카드별 Zero-SBE 무플래싱 클럭 튜닝

> 100% 공장 순정(`300 W` SXM2 기본 TDP, `877.5 MHz` HBM2)으로 측정하려면 Step 2를 건너뛰세요.
>
> `volta-doctor` 적용 시에는 **반드시 본인 GPU의 Zero-SBE HBM2 수율 한계를 먼저 탐색**하고 실시간 온도·ECC 가드를 함께 실행해야 합니다.

```bash
# volta-doctor 설치 (순수 Python 표준 라이브러리, SPI 플래시 쓰기 0회 — 재부팅 시 100% 원복)
git clone https://github.com/wjsghk7664/volta-doctor.git
sudo pip3 install --no-build-isolation ./volta-doctor

# 1. GPU 상태 진단 및 카드별 Zero-SBE HBM2 안전 마진 자동 탐색 (/etc/volta-doctor/hbm.conf 저장)
sudo volta-doctor check
for bdf in $(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader); do
  sudo volta-doctor probe cliff --card "$bdf" --write-conf
done

# 2. Tier-1 Soft-vBIOS(순정 300 W TDP 내 1912 MHz SM 상한), 앱 클럭 및 Zero-SBE HBM2 클럭 적용
sudo volta-doctor apply vbios --save-cache
sudo volta-doctor apply app-clock
sudo volta-doctor apply hbm

# 3. 별도 터미널에서 실시간 온도·ECC 워치독 실행 (또는 `sudo volta-doctor install`로 서비스 등록)
sudo volta-doctor guard
```

### Step 3 — `C = 1` 단일 스트림 디코드 및 순수 프리필 실행 (`VTQ-5.1bpw`)

- `v0.3.4` 기본값이 `VTQ` Direct-`HMMA.884` 커널, `3-peer` NVLink2 `LL16` AllReduce, `VX_DFLASH2_BLOCK=16`, 듀얼 GPU 솔로 룩어헤드를 자동 활성화합니다(별도 `VX_VTQ_*` 설정 불필요).

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=2,3,4,5,1,0          # 0..3 = 4x V100 TP-EP-4, 4 & 5 = 듀얼 DFlash2-B16
export VX_DFLASH2_MODEL=./models/DFlash2-B16
export VX_DFLASH2_VOCAB=./assets/qwen4_ko_vocab64k_ids.txt
export VX_DFLASH2_DEVICE=4
export VX_DFLASH2_DEVICE2=5
export VX_DFLASH2_WORKER_CPU=46                  # `./build-volta/vx probe` 로컬 NUMA 물리 코어 지정
export VX_DFLASH2_WORKER2_CPU=47

# 1. VTQ-5.1bpw C=1 단일 스트림 피크 측정 (구버전 완화 수락 프로파일: `--relax 0.30 --relax-prose 0.10`;
#    0-ULP C=1 수락 궤적을 위해 `--opt-in pf_hi` 생략)
numactl --physcpubind=40,41,42,43,44,45 --preferred=5 \
  ./build-volta/vx bench \
  ./models/VTQ-5.1bpw/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf \
  --stages 0,1,2,3 --parallel tp_ep \
  --set ./benchmarks/prompts/qwen4_35b/sparkdash/code_c1.json --each-item \
  --n 1 --slots 1 --rows 16 --ctx 4096 \
  --reps 4 --max-tokens 256 --relax 0.30 --relax-prose 0.10 --no-think --no-reuse \
  --out ./c1_1000tok_result.json

# 100% 엄격 무손실 그리디(`886.28 tok/s`, `v0.4.2`부터 기본값)는 `--relax ...` 제거(또는 `--no-relax`),
# T=0.7 무손실 기각 샘플링(`763.28 tok/s` EN Code / `804.50 tok/s` KO Struct)은 `--temperature 0.7 --no-relax`.

# DFlash2 (`--no-relax`)와 비투기 타깃 디코딩(`--draft 0`) 간 256/256 토큰 ID 1:1 일치 검증:
#   `--each-item` 제외 후 `--no-relax --reps 1 --out ./c1_dflash2_lossless.json` 및
#   `VX_DFLASH2_MODEL="" ... --draft 0 --no-relax --reps 1 --out ./c1_target_ref.json` 실행 후:
#   python3 -c '
#     import json
#     a = json.load(open("c1_dflash2_lossless.json"))["runs"][0]["requests"][0]["sample_token_ids"]
#     b = json.load(open("c1_target_ref.json"))["runs"][0]["requests"][0]["sample_token_ids"]
#     assert a == b and len(a) == 256, (len(a), len(b))
#     print("PASS: 256/256 token IDs identical")
#   '

# 2. VTQ-5.1bpw 순수 프리필 (4K: 10,148.6 · 16K: 8,699.7 · 32K: 8,537.0 tok/s, TTFT 분리)
PROMPTS="./benchmarks/prompts/qwen4_35b/ctx_4k.tok"
PROMPTS+=",./benchmarks/prompts/qwen4_35b/ctx_16k.tok"
PROMPTS+=",./benchmarks/prompts/qwen4_35b/ctx_32k.tok"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2,3,4,5 \
numactl --cpunodebind=5 --preferred=5 \
  ./build-volta/vx-prefill prefill \
  ./models/VTQ-5.1bpw/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf \
  --stages 0,1,2,3 --parallel tp_ep --opt-in pf_hi \
  --prompts "$PROMPTS" \
  --max-requests 1 --max-context 33792 --bench 4

# 3. (선택) 공장 순정 300 W SXM2 TDP를 유지한 채 순정 HBM2 · 앱 클럭으로 원복
sudo volta-doctor restore hbm
sudo nvidia-smi -rac
```
