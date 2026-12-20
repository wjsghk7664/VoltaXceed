# VoltaXceed

[English](README.md) · **한국어** · [**1,000+ tok/s 쇼케이스**](docs/SHOWCASE_QWEN4_1000TOK_V100.ko.md) · [**실사용 최적 조합 가이드**](docs/OPTIMAL_SETUP_GUIDE.ko.md) · [벤치마크 상세](docs/BENCHMARKS.md) · [커뮤니티 벤치마크](docs/COMMUNITY_BENCHMARKS.md) · [모델·드래프터](docs/MODELS.md) · [정밀도 모드](docs/PRECISION_MODES.md) · [CLI·환경변수](docs/CLI_AND_ENV.md) · [아키텍처](docs/ARCHITECTURE.md)

[![Target: NVIDIA Volta sm_70](https://img.shields.io/badge/Target-NVIDIA%20Volta%20sm__70-76B900.svg)](#지원-범위-및-요구-사양)
[![CUDA](https://img.shields.io/badge/CUDA-12.8%20%7C%2012.9-blue.svg)](docs/CLI_AND_ENV.md#1-build-instructions-linux-x86_64--volta-sm_70--cuda-128--129)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

VoltaXceed는 **NVIDIA Volta (`sm_70`) GPU**(Tesla V100 16/32 GB, Titan V)에서 **`qwen4exp` 계열 MoE 모델**(**Qwen4-35B-A3B** `35B MoE`, **Qwen3.8-Flash-Next** `120B MoE`)과 **Mistral 5 (`mistral5`) 하이브리드 MoE 모델**(**NemoChonk-Nano-95B-A7B-Preview** `95B/7B 활성`)을 최고 처리량으로 구동하기 위해 설계된 전용 C++20/CUDA 추론 엔진입니다. 네이티브 **[VTQ 1.0](https://github.com/wjsghk7664/VTQ)** Direct-`HMMA.884` 텐서 코어 커널, 자동 3계층(`VRAM ↔ 고정 RAM ↔ SSD`) 오프로딩, 투기적 디코딩(`DFlash2-B16` / `DMTP` / 네이티브 `MTP`), 프롬프트 인지형 `--lang-guard`, OpenAI·Anthropic·Ollama 호환 HTTP 서버를 단일 바이너리로 제공합니다.

---

## Volta `sm_70` 쇼케이스: 2017년형 Tesla V100 단일 스트림 `1,002.26 tok/s` 디코드 · `4K` 순수 프리필 `10,148.6 tok/s` (`Qwen4-35B-A3B-KO VTQ-5.1bpw`)

<p align="center">
  <img src="assets/voltaxceed_qwen4_1000tok_live.gif" alt="VoltaXceed Live 1,000+ tok/s Decode on NVIDIA Tesla V100" width="92%" />
</p>

- **`volta-doctor` 무플래싱 클럭 튜닝 (`6× V100` `4+2` 특수 쇼케이스 토폴로지, 공장 순정 `300 W` SXM2 TDP 및 순정 VFE 전압 내, `ECC DBE = 0`)**: `6× Tesla V100-SXM2-16GB` (`4× TP-EP-4` 타깃 + `2×` 듀얼 GPU `DFlash2-B16` 룩어헤드, 전문가 `100% ALL-VRAM` 상주)에서 **`Qwen4-35B-A3B-KO` ([VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw) · [VTQ 1.0](https://github.com/wjsghk7664/VTQ))** 단일 스트림(`C = 1`) 기본 모드 **`1,002.26 tok/s`**(`E[τ] = 11.59`, 3회 연속 `> 1,001 tok/s`, `TTFT = 62.0 ms`), **100% 엄격 무손실(`--no-relax`, `--draft 0` 타깃 대비 `256/256` `sample_token_ids` 1:1 일치) `886.28 tok/s`(영문 코드) / `872.72 tok/s`(한국어 구조화)**, **`T = 0.7` 무손실 샘플링 `804.50 tok/s`(한국어 구조화)**, 그리고 단독 `vx-prefill --opt-in pf_hi` 순수 프리필 **`4K` `10,148.6 tok/s` (`0.404 s`) · `16K` `8,699.7 tok/s` · `32K` `8,537.0 tok/s`**에 도달합니다 ([volta-doctor](https://github.com/wjsghk7664/volta-doctor)).
- **동일 `4+2` / `4+1` 쇼케이스 장비 100% 공장 순정 클럭 (`300 W` 기본 TDP, `877.5 MHz` HBM2, `<= 1,530 MHz` 순정 SM, 무오버클럭)**: 기본 모드 **`797.67 tok/s`**(`4+2`, `E[τ] = 10.52`), **100% 엄격 무손실(`--no-relax`) `748.34 tok/s`**(`4+1`) / **`745.71 tok/s`**(`4+2`), **`4K` 순수 프리필 `9,297.7 tok/s`**(`0.441 s`)를 기록해 물리적 HBM2/SM 클럭 배율(`+23~26%`)과 1:1로 부합합니다.
- **10개 도메인 실측표 · 하드웨어 투명 공시 · 단계별 완전 재현 레시피**: **[docs/SHOWCASE_QWEN4_1000TOK_V100.ko.md](docs/SHOWCASE_QWEN4_1000TOK_V100.ko.md)**

---

### 지원 범위 및 요구 사양
VoltaXceed는 범용 추론 프레임워크가 아니라 V100(`sm_70`)에 의도적으로 특화된 엔진입니다.
- **GPU**: NVIDIA Volta `sm_70` (`Tesla V100-SXM2 / PCIe 16/32 GB`, `Titan V 12 GB`).
- **플랫폼**: Linux `x86_64` (`AVX2`), **CUDA 12.8 / 12.9** (CUDA 13.x에서 `sm_70` 제거), **NVIDIA 독점 드라이버 `< R590`** (`nvidia-open`은 Volta 미지원).
- **모델**: `Qwen4-35B-A3B` (`40L / 256E`) 및 `Qwen3.8-Flash-Next` (`48L / 512E`) (`general.architecture == "qwen4exp"`) 전 **44종** 가중치 형식(`1.5–16 bpw`: **[VTQ 1.0](https://github.com/wjsghk7664/VTQ)** Volta Tensor Quant `VTQ_T2..T5`, 캘리브레이션 없는 GGUF 네이티브 `FITQ-128`, 커스텀 `NL3`/`NL4`, 표준 `llama.cpp` 호환 `IQ3_*`..`Q8_0`/`BF16`), 그리고 **`NemoChonk-Nano-95B-A7B-Preview`** (`40L`: `32× GDP + 8× Sparse MQA/DSA`, `3`-스트림 Wide Residual, `512E` [`top-10`] Latent MoE, Tekken v15, `general.architecture == "mistral5"` — 라우팅 MoE 전문가는 **VTQ 1.0** `VTQ_T2..T5`(GGUF 타입 `64..69`) 전용이며, 밀집·어텐션·임베딩·LM 헤드 가중치는 `Q8_0`(`K % 128 == 0` 시 `Q8S` 리팩)/`F16`/`BF16`/`F32` 지원; `mistral5_mtp` 사이드카는 GGUF 메타데이터 `mistral5.mtp.file` 기반 자동 탐색 또는 `--drafter <경로>`/`--no-drafter`로 지정).
- **검증 및 재현성 안내**: GitHub Actions CI는 호스트 빌드(`-DVX_CUDA=OFF`, `CTest 11/11`), ASan+UBSan 새니타이저, Volta `sm_70` CUDA 12.9 컴파일·스모크 검증(`-DVX_WERROR=ON`)을 자동 실행합니다. 아래 실기 V100 벤치마크와 `vx gpu-kcheck` / `vx-prefill pf-kcheck` 결과는 저장소에 포함된 프롬프트셋([`benchmarks/prompts/`](benchmarks/prompts/README.md), `SHA256SUMS.txt`)으로 보유 V100 서버에서 직접 실측했으며, 재현 명령은 [docs/BENCHMARKS.md](docs/BENCHMARKS.md#6-reproducing-benchmarks--verification-gates)에 공개되어 있습니다.

> **`v0.4.0` 주요 성과 (`Mistral 5` / `NemoChonk-Nano-95B-A7B-Preview`, `mistral5` + `mistral5_mtp` Volta `sm_70` 전용 엔진 정식 지원 및 전 토폴로지 심화 최적화)**: Mistral 5 40층 하이브리드 구조(`32×` Gated Delta Product + `8×` Sparse MQA/DSA, `3`-스트림 Wide Residual, `512` 전문가 [`top-10`] Latent MoE, `VTQ 1.0`) 전용 6-TU 모듈형 Volta `sm_70` 엔진(`src/mistral5/`)으로, **멀티-슬롯(`wb = 1..4`) 1-Graph GPU 융합 `MtpChain + Verify` + 병합 `MtpWarmupVerIdx` CUDA Graph 워밍업**(`0 B` VRAM 고정 호스트 `token_embd`, 배치 24 B LL8 argmax 브리지, GPU Top-20 혼합 웨이브 `VX_ADAPTIVE_RELAX=1`), **DFlash2 프리픽스-캐시 `SlotSnapshot`** + `/v1/status` (`engine_detail`) 텔레메트리, **Volta NVLink 2.0 128B 병합 `LL128_BF16`** 집합통신, **일반화 비대칭 `TP(N)-NVLink + EP(N+K)-Asym`**(`K× PCIe + N× NVLink` 하이브리드 기본 모드: `5×` `4+1` [`112` 보조 전문가] 및 `6×` `4+2` [`192` 보조 전문가] — 40층 [44개 믹서+밀집 서브레이어] 순수 `N× NVLink` 클리크 유지 [`4× NVLink` 검증 클리크 `LL128_BF16`, 그 외 `LL8_BF16`] + `K`장 PCIe GPU를 NVLink 소유자(`a % N`, `K <= N` 시 1:1 · `K > N` 시 순환 공유)에 연결해 독립 Direct-PUSH 링 · 2-Slice 비동기 P2P 프리필 채널로 병렬 MoE 가속, 전 믹서·밀집층 PCIe AllReduce 완전 제거), **진정한 S3 CPU+GPU 하이브리드 오프로드**(`60`스레드 NUMA 인터리브 AVX2+FMA `int8` VTQ CPU MoE `T=5..32` 디코드-원스 멀티셀 타일 + GPU 적중 병렬 중첩 + 백그라운드 비동기 LFU/LRU 동적 VRAM 캐시 + `100%` VRAM 상주 MTP CUDA Graph + 예약코어 고정 `S3CopyPool` + 영속 `S3CpuAsyncRunner` + 내림차순 GPU-미스 스케줄링 + 순수 H2D `copy_stream` + 토폴로지/코어 비례 `74%`/`60%` 하이브리드 프리필), `R_BLK=8` 레지스터 다이어트 GEMV/LM-head, 제로-스택 `HMMA.884` VTQ/DSA/GDP 프리필, **Tekken v15 (`tekken-num3`)** UTF-8 토크나이저, **Mistral v15 `[THINK]` · 병렬 `[TOOL_CALLS]`** OpenAI/Anthropic/Ollama 서빙을 통합했습니다. **100% 순정 기준(`300 W` TDP · `877.5 MHz` HBM2 · `<= 1,530 MHz` SM, `ECC DBE = 0`, 환경변수 오버라이드 0개)** 실측: **`6× V100 Hybrid` (`5.1bpw`, `4+2` `100%` VRAM)** 순수 프리필 **`5,200.1 / 4,794.9 / 4,567.1 tok/s`**(`4K/16K/32K`, 구형 `6× TP-EP-6` 대비 **`1.97×`**, `5× 5.1bpw` 및 `4× NVLink 4.2bpw` 전 구간 추월; `4.2bpw` **`5,242.3 / 4,827.3 / 4,602.9 tok/s`**), **100% 무손실 `T=0.0` `267.79 tok/s`**(`E[τ]=3.04`), 기본 완화 **`302.80 tok/s`**, `C=4` 무손실 서빙 **`410.64 tok/s`**(`393.47` overlap-dec) / `VX_ADAPTIVE_RELAX=1` **`449.78 tok/s`**(`451.72` overlap-dec `code_c16`, `prose_c16` `439.99 / 450.30` `+39.0%`), NVLink 카드당 **`+2.34 GB`** KV 헤드룸 확보; **`5× V100 Hybrid` (`5.1bpw`, `4+1` `100%` VRAM)** 기본 완화 **`312.96 tok/s`**(`E[τ]=3.66`), 무손실 `T=0.0` **`260.94`** / `T=0.7` **`223.02 tok/s`**, 순수 프리필 **`5,031.1 / 4,679.3 / 4,464.4 tok/s`**; **`4× V100 NVLink` (`4.2bpw`)** 기본 완화 **`305.79 tok/s`**, 무손실 `T=0.0` **`263.95 tok/s`**, `C=4` 무손실 **`396.91`** / `VX_ADAPTIVE_RELAX=1` **`432.99` (`code_c16`) · `445.20 tok/s` (`prose_c16` `+37.5%`)**, 순수 프리필 **`5,069.0 / 4,695.6 / 4,412.1 tok/s`**; **`2× 순수 PCIe` (`4.2bpw` S3)** 완화 **`164.23`** / 무손실 **`163.86 tok/s`**(`7.4×`↑) 및 프리필 **`2,181.7 / 1,969.3 / 1,847.2 tok/s`**(`C=4` `166.05` steady / `202.47` overlap-dec); **`1× PCIe` (`4.2bpw` S3)** 완화 **`117.27`** / 무손실 **`101.85 tok/s`**(`11.6×`↑) 및 프리필 **`1,639.4 / 1,542.2 / 1,449.9 tok/s`**(`4K 3.1×`↑, `C=4` `107.79` steady / TTFT `-42%`) 달성 및 `vx gpu-kcheck --mode exact|reproducible` 전 3/3 게이트 `bit_diffs = 0` · `C=4` `--mode reproducible --draft 3 --check-invariance` 불일치 `0`건 / 융합-비융합 비트차 `0`건 통과(전체 6도메인 표: [docs/BENCHMARKS.md](docs/BENCHMARKS.md#25-mistral-5-nemochonk-nano-95b-a7b-preview-verified-pure-stock-volta-sm_70-benchmarks)).
>
> **`v0.3.9` 주요 성과 (AmpereXceed Wave 1~4 전면 백포트 · 가변 완화 수락 `VX_ADAPTIVE_RELAX=1` · 7모드 KV `Q4`+QJL/`KvTier::Ram` · HiCache L2/L3 · 런타임 LoRA · Anthropic API · Volta `m8n8k4` 융합 `lm_head+argmax`)**: VoltaXceed 기본 완화 정책(`relax=0.30/0.10`, `--no-relax` 해제)을 유지하면서 고수락 구간의 정적 완화 손실을 자동 제거하는 **가변 완화 수락(`VX_ADAPTIVE_RELAX=1`)**(순정 `4× V100` `EN Struct` `702.7 →` **`732.1 tok/s +4.2%`**, `KO Struct` **`765.6 tok/s`** [`v0.3.8` 대비 `+43.7`], `EN Prose` 오탐 **0건**; `2× V100 120B` `KO Struct 253.2` / `EN Prose 131.6 tok/s +13.1%`), **무손실 문법 점프(`VX_GRAMMAR_JUMP=1`)**(`4× V100` 무손실 `EN Schema-Guided JSON` **`467.7 tok/s +21.9%`**, `KO Guided` 중앙값 **`487.2 tok/s +19.4%`**, `1× V100` **`244.2 tok/s +13.8%`**), **`--no-reuse` 양방향 격리 Suffix 2.0**(`EN Struct +15.8 tok/s`, `KO Struct` **`744.4 tok/s`**), **DFlash2 저-VRAM 다이어트 + Volta `m8n8k4` Q4**(`1× V100` VRAM 엑스퍼트 **`4,285 → 4,761개 +11.1%`**, 미스 `-25.6%`, `EN Prose +6.3%`, TTFT `352 → 304 ms`), **7모드 KV(`Q4`+1-bit QJL / `K16V8` / `K8V4`) + 무손실 `KvTier::Ram` + `VramBudgetPlan` Rung 1~5**, **HiCache L2 RAM + L3 NVMe(`.vxp`)**, **Anthropic `/v1/messages` · 무중단 핫스왑 `/v1/models/swap` · 런타임 GGUF LoRA(`/v1/lora`) · `--ko-en-penalty` · Top-N-Sigma/무손실 XTC**, **Volta `m8n8k4` 융합 `lm_head+argmax`**, 그리고 **12-TU No-RDC 병렬 CUDA 빌드**를 통합하고 실기 V100 전수 검증(프리필 무회귀 `14,506 / 13,718 tok/s`, `ctest 11/11`, `gpu-kcheck`, `pf-kcheck`, `vx-spec check 33/33`)을 완료했습니다([docs/BENCHMARKS.md](docs/BENCHMARKS.md) · [CHANGELOG.md](CHANGELOG.md)).
>
> **`v0.3.8` 주요 성과 (전 토폴로지 Volta `sm_70` 프리필 Wave 1~3 전면 가속 — 순정 최대 `+61.6%`, `4× V100` `pf_hi` `14,531` · `--mode fast` `32K` `15,986 tok/s`, `120B` `7,818 tok/s`)**: `128×128` XOR-스위즐 `HMMA.884` QSA 인덱서(`pf_idx_c5_gemm_kernel`), 레지스터 프리페치 2-스테이지 WY GDN(`0` 스필), 2D 나눗셈 제거 `Q8_0` 디퀀트 + 융합 `EPI_SILU_DIV4` + `64 MiB` `w_cache` 슬랩(`512 MiB` 마진), 4-스트림 LPT 병렬 `cuBLAS` MoE + 2-스테이지 FLOP 균형 `pipe_gu` 중첩 + 무추가-VRAM 핑퐁 이중버퍼 MoE(`512 MiB` `w_dn_f16` 여유) + 5-슬롯 메타 슬랩, 영속 `TpEpHostStaging` 재사용 + 기본 활성 `VX_PF_LASTDEAD=1`(`Default`/`fast` 기본 ON, `exact`/`lossless`/`reproducible` 자동 OFF), 여유 VRAM 티어별 Volta `ideal_sel`(`960/480/240`), CUDA Graph 캡처 안전 가드, 그리고 제로-스필 협폭 `M` 밀집 GEMM 커널(`M <= 16` FP16 및 `w.alpha+w.beta` 융합 `T_F32`)을 통합했습니다. 100% 공장 순정(`300 W / 877.5 MHz`, 환경변수 오버라이드 0개)에서 **표준 6종 × `4K/16K/32K` 전 18/18 항목 전면 향상 + `next token` 100% 일치**를 달성했습니다: `Qwen4-35B` `1× PCIe` **`4,247 / 4,721 / 4,451 tok/s`**(`+26.6~38.2%`), `2× 순수 PCIe` **`5,623 / 5,575 / 5,564 tok/s`**(`4K` **`+61.6%`**), `4× NVLink2` `pf_hi` **`14,531 / 13,756 / 13,525 tok/s`**(`+16.8~27.4%`) · `--mode fast` **`15,082 / 15,986 tok/s`**(`16K/32K`, `+25.1% / +36.6%`); `120B Flash-Next` `4× NVLink2` `pf_hi` **`6,702 / 6,534 / 6,178 tok/s`**(`+9.3~22.7%`) · `--mode fast` **`7,818 / 7,639 tok/s`**([docs/BENCHMARKS.md](docs/BENCHMARKS.md) · [CHANGELOG.md](CHANGELOG.md)).
>
> **`v0.3.7` 주요 성과 (선택형 순수 한국어 대화 `--lang-guard auto-ko-only|force-ko-only` & 영문 특화 `EN-DFlash2-B16` 순정 A/B 검증)**: 한국어 대화·창작 중 원치 않는 영어·외국어 혼입을 0% 차단하는 선택 옵션 **`--lang-profile ko`**(`--lang-guard auto-ko-only|force-ko-only`, 챗 템플릿 역할 헤더 자동 무시 및 영어/코드 질문 시 자동 해제로 코딩 유저 무영향)을 추가하고, README·문서 전반에 품질 세팅 권장값을 전면 안내([docs/QUALITY_GUIDE.ko.md](docs/QUALITY_GUIDE.ko.md))했으며, 영문 특화 `DFlash2-B16` 드래프터 순정(`300 W / 877.5 MHz`) A/B 실측 결과(`Qwen4-35B` `4× V100` **`806.46 tok/s`** `EN Code` / **`510.36 tok/s`** `+12.0%` `EN Free JSON`, `Qwen3.8-Flash-Next 120B` `4+1` **`570.29 tok/s`** `+11.2%` `E[τ] = 13.39`, [docs/BENCHMARKS.md](docs/BENCHMARKS.md))를 등재했습니다.
>
> **`v0.3.6` 주요 성과 (통합 `lossless`/`fast` 모드 프리셋 · 글로벌 영어/라틴 `--lang-profile` · 영문 64K 드래프트 어휘 · 품질 세팅 가이드)**: 원클릭 `--mode lossless`(`F32 KV`, 손실 커널 0개, 무손실 `VTQ`/`FITQ` `dense2` + `DFlash2`)와 `--mode fast`(`pf_hi + pf_far + pf_lastdead + relax`, 순정 `4× V100 NVLink` `Qwen4 VTQ-5.1bpw` 프리필 **`16K 12,052.7 tok/s (+13.2%)` · `32K 11,703.8 tok/s (+27.9%)`**, `--pf-far-topk 2 --route-tau 0.13` 오버라이드 시 **`14,544 / 13,712 / 13,566 tok/s`**, `next token` 3/3 일치), 개별 가속·페널티 제어 플래그(`--route-tau`, `--pf-far-topk`, `--pf-far-near`, `--pf-lastdead`, `--repeat-penalty`, `--dry-multiplier`), 전각 구두점 비무력화 보강 `--lang-guard auto` + 글로벌 **`--lang-profile ko-en|en|latin`**(`--lang-guard auto-en|force-en`), 순수 영문 64K 드래프트 어휘(`assets/qwen4_en_vocab64k_ids.txt`, `assets/qwen38fn_en_vocab64k_ids.txt`, 영문 커버리지 **`99.86%`**, OOV **`14.4×` 감소**), 그리고 외국어 혼입·조어 방지 실전 가이드([docs/QUALITY_GUIDE.ko.md](docs/QUALITY_GUIDE.ko.md) · [docs/PRECISION_MODES.md](docs/PRECISION_MODES.md) · [CHANGELOG.md](CHANGELOG.md))를 추가했습니다.
>
> **`v0.3.5` 주요 성과 (전 토폴로지 Volta 프리필·디코드 루프라인 극대화 — 순정 `4K` 프리필 `12,442 tok/s` · `120B` `32K` 프리필 `+105%` · `1×16GB` `120B` 디코드 `+42%`)**: Volta `HMMA.884` 다중 쿼리 인과 FlashAttention-2(`pos < 2048`), 2-스테이지 열-분리 병렬 WY GDN 점화 커널, 제로-스필 4-way 가중치 공유 및 융합 `Gate+Up+SiLU` Direct-`VTQ` `HMMA.884` MoE 프리필 커널(전 6티어 `0` 스필) + SMEM 스테이징 128B 코얼레스드 VTQ 디퀀타이저(`1.94×` 가속, `631 GB/s`), 시퀀스 병렬(`SP`) `TP-EP` 프리필 + INT8/FP16 호스트·NVLink 집합통신 및 유휴 VRAM FP16 `cuBLAS` 가중치 캐시, `PP` `FP16` 호스트 와이어 + `8256` 토큰 패스 청킹, `VR` 오프로드 `chain7`/`chain6` MTP 깊이 해금(`1×16GB` `120B` `E[τ]` `3.98 → 7.97`), GPU/AVX2 `int64` 문법 비트마스크(스키마 JSON `+25~40%`), 4-스트림 `16`-CTA `TP-EP` 호스트 메일박스 AllReduce를 추가하여 `v0.3.4`의 **[VTQ 1.0](https://github.com/wjsghk7664/VTQ)** Direct-`HMMA.884` + AVX2 `int8` 런타임, `3-peer` NVLink2 `LL16`, 듀얼 `DFlash2-B16` 룩어헤드 기반 위에서 전 6종 표준 순정 토폴로지를 대폭 끌어올렸습니다. 상세: [docs/SHOWCASE_QWEN4_1000TOK_V100.ko.md](docs/SHOWCASE_QWEN4_1000TOK_V100.ko.md) · [docs/OPTIMAL_SETUP_GUIDE.ko.md](docs/OPTIMAL_SETUP_GUIDE.ko.md) · [docs/BENCHMARKS.md](docs/BENCHMARKS.md) · [CHANGELOG.md](CHANGELOG.md).

---

## 표준 6종 토폴로지 100% 공장 순정(`300 W` SXM2 / `250 W` PCIe, `877.5 MHz` HBM2) 실측 기준표

릴리스 간 일관되고 재현 가능한 유지보수를 위해, VoltaXceed는 **대표 표준 하드웨어 3종(`1× V100-16GB PCIe`, `2× V100-16GB 순수 PCIe`, `4× V100-16GB NVLink 2.0`) × 주력 모델 2종(`Qwen4-35B-A3B-KO VTQ-5.1bpw`, `Qwen3.8-Flash-Next 120B VTQ-3.4bpw`) = 총 6종 표준 구성**을 공식 실측 기준표로 유지합니다. 아래 모든 수치는 **오버클럭 없는 100% 공장 순정 상태(`877.5 MHz` HBM2, `<= 1,530 MHz` SM, `300 W` SXM2 기본 TDP, `ECC DBE = 0`)** 에서 워밍업 제외 Best-of-3로 직접 실측했습니다(디코드 열: `v0.3.5` 10개 도메인 `sparkDash`+`sparkDash-KO` 기준선 및 `v0.3.8` 무회귀 검증 완료, **순수 프리필 `4K / 16K / 32K` 열: `VoltaXceed v0.3.8` 환경변수 오버라이드 0개 최신 재실측**).

> **모드·프리필 안내**: **100% 무손실**은 `--no-relax`(`T = 0.0` / `T = 0.7` 타깃 분포 완전 일치), **기본 모드(`T = 0.0`)** 는 품질 게이트 통과 **가변 완화 그리디**(`--relax 0.30, prose=0.10`, `VX_ADAPTIVE_RELAX=1`, 비무손실; 고수락 구간 자동 `0.0` 바이패스), **순수 프리필**은 단독 `vx-prefill --opt-in pf_hi`(`4K / 16K / 32K`, TTFT 분리, 환경변수 오버라이드 0개) 기준입니다. **`--mode fast`** 적용 시 `4× NVLink 2.0` 순정 프리필은 `Qwen4-35B` **`14,517.8 / 15,082.1 / 15,985.7 tok/s`**, `120B Flash-Next` **`6,764.3 / 7,817.8 / 7,639.3 tok/s`**(`next token` 100% 일치)까지 도달합니다. `v0.3.9` 문법 점프·가변 완화·`1× V100` 다이어트 실측 A/B와 10개 도메인 전체 표, 대표본 `KL` 신뢰구간은 **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** 에서 확인할 수 있습니다.

| 모델 (`VTQ 1.0` 티어) | V100 토폴로지 (순정 `300 W` / `877.5 MHz`) | 병렬화 · 드래프터 | **100% 무손실 `T=0.0`** (`최고` · `코드` · `E[τ]`) | **100% 무손실 `T=0.7`** (`최고` · `코드`) | **기본 `T=0.0`** (`최고` · `코드`) | **순수 프리필 `4K / 16K / 32K`** (`v0.3.8`, `--opt-in pf_hi`, `tok/s`) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| **`Qwen4-35B-A3B-KO`** (`VTQ-5.1bpw`) | **`1× V100-16GB`** (PCIe + DDR4 오프로드) | 단일 (`VR` `VTQ-Direct` + AVX2 `int8`, `DFlash2-B16`) | **`391.55`** (`Code 291.82`, `E[τ] 7.97`) | **`351.90`** (`Code 229.02`) | **`387.74`** (`Code 288.04`) | **`4,246.9` / `4,720.6` / `4,450.8`** |
| **`Qwen4-35B-A3B-KO`** (`VTQ-5.1bpw`) | **`2× V100-16GB`** (순수 PCIe, NVLink 없음) | `TP-EP-2` (`--stage-link host`, 미스 `0`, `DFlash2-B16`) | **`530.83`** (`Code 529.51`, `E[τ] 9.11`) | **`470.52`** (`Code 389.19`) | **`531.59`** (`Code 531.14`) | **`5,622.7` / `5,574.7` / `5,564.3`** |
| **`Qwen4-35B-A3B-KO`** (`VTQ-5.1bpw`) | **`4× V100-16GB`** (NVLink 2.0, `64 GB`) | `TP-EP-4` (미스 `0`, `DFlash2-B16`) | **`742.02`** (`Code 742.02`, `E[τ] 9.33`) | **`662.74`** (`Code 607.96`) | **`787.69`** (`Code 787.69`) | **`14,530.9` / `13,755.8` / `13,525.0`** |
| **`Qwen3.8-Flash-Next`** (`120B`, `VTQ-3.4bpw`) | **`1× V100-16GB`** (PCIe + DDR4 오프로드) | 단일 (`VR` `VTQ-Direct` + AVX2 `int8`, `mtp.vxd`) | **`178.02`** (`Code 115.50`, `E[τ] 7.97`) | **`168.15`** (`Code 103.15`) | **`179.38`** (`Code 112.78`) | **`1,147.9` / `1,914.8` / `1,876.5`** |
| **`Qwen3.8-Flash-Next`** (`120B`, `VTQ-3.4bpw`) | **`2× V100-16GB`** (순수 PCIe, NVLink 없음) | `PP-2` (`--stage-link host` `VTQ-Direct` + AVX2 `int8`, `mtp.vxd`) | **`271.43`** (`Code 179.42`, `E[τ] 7.15`) | **`248.68`** (`Code 188.55`) | **`257.35`** (`Code 183.73`) | **`1,503.0` / `2,541.3` / `2,755.2`** |
| **`Qwen3.8-Flash-Next`** (`120B`, `VTQ-3.4bpw`) | **`4× V100-16GB`** (NVLink 2.0, `64 GB`) | `TP-EP-4` (미스 `0`, `100%` All-VRAM + `mtp.vxd`) | **`405.07`** (`Code 344.93`, `E[τ] 7.50`) | **`382.58`** (`Code 346.52`) | **`403.31`** (`Code 377.70`) | **`6,702.4` / `6,533.6` / `6,178.0`** |

*(왜 `Qwen3.8-Flash-Next 120B` 대표 티어로 `VTQ-3.4bpw`를 선정했나요? 코어 `55.05 GB` / 유효 `3.50 bpw`인 `VTQ-3.4bpw`는 `4× 16 GB`(`64 GB`) V100에 전문가 미스 `0`건 `100%` 정적 VRAM으로 적재되면서 여유로운 `f16` KV 헤드룸을 남기는 최고 정밀도 `VTQ 1.0` 티어이며, `1×`/`2×` PCIe 오프로드에서도 병렬 스트리밍 효율이 가장 뛰어납니다.)*

### 지원되는 다양한 특수 · 이기종 Volta 토폴로지 예시
위 6종 표준 유지보수 구성 외에도 `VoltaXceed`의 `--stages auto` 분할 계획기와 3계층(`VRAM ↔ 고정 RAM ↔ SSD`) 런타임은 다양한 단일·비대칭·홀수·하이브리드 Volta 구성을 기본 지원합니다(실행 플래그 예시: **[docs/OPTIMAL_SETUP_GUIDE.ko.md](docs/OPTIMAL_SETUP_GUIDE.ko.md)** 및 **[profiles/volta/README.md](profiles/volta/README.md)**):
- **단일 대용량 / 컴팩트 Volta**: `1× V100-32GB` (`Qwen4 VTQ-4.5/5.1bpw` `100%` All-VRAM 최대 `128K` 컨텍스트) 및 `Titan V 12GB` (`VR` 오프로드 및 `VTQ-2.2bpw`).
- **비대칭 혼합 VRAM PCIe**: `16 + 32 GB` (`48 GB` L1 균형 `PP-2`) 및 `16 + 16 + 32 GB` (`64 GB` All-VRAM `PP-3`, `Qwen3.8-Flash-Next 3.4bpw` 전문가 미스 `0`건).
- **홀수 카드 (`3×`) 및 크로스-NUMA (`SYS`) 다중 GPU**: `3× V100` **순수 `EP-3`** (`--parallel tp_ep`, `16 % 3 != 0` 제약에서 밀집층 복제 + 라우팅 전문가 3분할), `2+1` (`2× TP-EP-2` 타깃 + `1×` 전용 `DFlash2-B16`), `4×` 크로스-NUMA `SYS` PCIe.
- **`5×` · `6×` 하이브리드, 전용 드래프터 분리 및 멀티 레플리카**: `1+4 NVLink Hybrid` (`1×` PCIe `PP` 프리픽스 + `4×` NVLink2 `TP-EP-4` 서픽스, `80 GB` VRAM에서 `82.7 GB` `5.1bpw`를 구동하는 `Prefix-S3` 포함), `4+1` (`4×` 타깃 + `1×` 전용 `DFlash2-B16` / `DMTP-v4`), **`4+2` 듀얼 드래프터 룩어헤드** ([1,002.26 tok/s 쇼케이스](docs/SHOWCASE_QWEN4_1000TOK_V100.ko.md)), 멀티 레플리카 서빙(`4×` GPU `2× TP-EP-2` 또는 `6×` GPU `2× [TP-EP-2 + DFlash2]`, `--stages "0,1;2,3"`).
- **3계층 `VRAM + 고정 RAM + NVMe SSD` (`VRS`)**: 호스트 RAM보다 큰 풀 정밀도 모델(`Q8_0` / `BF16` `251 GB`) 구동 시 `O_DIRECT` + `io_uring` 비동기 SSD 전문가/PLE 스트리밍(`vx-tier`).
- **커뮤니티 벤치마크 (릴리스 버전별)**: 메인테이너가 지속 유지보수하는 위 `1× / 2× / 4×` 기준표와 분리하여, 기여자가 제출한 다양한 Volta 장비 실측(`3× V100-PCIE-32GB` Dual-Xeon 등)을 릴리스 버전별로 **[docs/COMMUNITY_BENCHMARKS.md](docs/COMMUNITY_BENCHMARKS.md)** 에 별도 정리합니다.

### Mistral 5 (`NemoChonk-Nano-95B-A7B-Preview`, `mistral5` + `mistral5_mtp`) 순정 Volta `sm_70` 실측 요약
Tesla `V100-SXM2-16GB` **100% 순정 기준**(`300.00 W` TDP, `877.5 MHz` HBM2 `[NDIV 65]`, `<= 1,530 MHz` SM, `ECC DBE = 0`, 표준 `sparkDash` / `sparkDash-KO` 비-JSON 6개 도메인 워밍업 제외 Best-of-3; 전체 도메인 표: **[docs/BENCHMARKS.md](docs/BENCHMARKS.md#25-mistral-5-nemochonk-nano-95b-a7b-preview-verified-pure-stock-volta-sm_70-benchmarks)**):

| 토폴로지 (`VTQ 1.0` 티어) | 상주 · 병렬화 | **RAW `T=0.0`** (`tok/s`) | **100% 무손실 MTP `T=0.0`** (`최고` · `코드` · `E[τ]`) | **100% 무손실 MTP `T=0.7`** (`최고` · `코드`) | **기본 완화 `T=0.0`** (`최고` · `코드`) | **순수 프리필 `4K / 16K / 32K`** (`vx-prefill`, `tok/s`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`1× V100-16GB` PCIe** (`4.2bpw`) | `S3` 오프로드 (`21.1–23.2%` VRAM + AVX2 `i8` + LFU/LRU + MTP Graph) | `74.81` | **`101.85`** (`Code 78.15`, `E[τ] 2.91`) | **`98.12`** (`Code 66.77`) | **`117.27`** (`Code 90.29`) | **`1,639.4` / `1,542.2` / `1,449.9`** |
| **`2× V100-16GB` 순수 PCIe** (`4.2bpw`) | `TP-EP-2` `S3` (`52.4–55.8%` VRAM + AVX2 `i8` + LFU/LRU + `LL8_BF16`) | `105.93` | **`163.86`** (`Code 144.57`, `E[τ] 2.97`) | **`134.64`** (`Code 119.96`) | **`164.23`** (`Code 155.65`) | **`2,181.7` / `1,969.3` / `1,847.2`** |
| **`4× V100-16GB` NVLink 2.0** (`4.2bpw`) | `TP-EP-4` (`100%` VRAM, `LL128_BF16`, 1-Graph MTP) | `156.67` | **`263.95`** (`Code 263.95`, `E[τ] 3.01`) | **`215.67`** (`Code 215.31`) | **`305.79`** (`Code 278.74`) | **`5,069.0` / `4,695.6` / `4,412.1`** |
| **`5× V100-16GB` Hybrid** (`5.1bpw`, `1+4`) | `TP4-NVLink + EP5-Asym` (`100%` VRAM, `LL128_BF16` + 1× Direct-PUSH Aux `112E`) | `152.99` | **`260.94`** (`Code 256.39`, `E[τ] 2.98`) | **`223.02`** (`Code 211.83`) | **`312.96`** (`Code 282.91`) | **`5,031.1` / `4,679.3` / `4,464.4`** |
| **`6× V100-16GB` Hybrid** (`5.1bpw`, `2+4`) | `TP4-NVLink + EP6-Asym` (`100%` VRAM, `LL128_BF16` + 2× Direct-PUSH Aux `192E`) | `144.36` | **`267.79`** (`Code 247.55`, `E[τ] 3.04`) | **`216.04`** (`Code 188.34`) | **`302.80`** (`Code 281.01`) | **`5,200.1` / `4,794.9` / `4,567.1`** |
| **`6× V100-16GB` Hybrid** (`4.2bpw`, `2+4`) | `TP4-NVLink + EP6-Asym` (`100%` VRAM, `LL128_BF16` + 2× Direct-PUSH Aux `192E`) | — | **`259.96`** (`Code 259.96`, `E[τ] 2.99`) | — | **`301.44`** (`Code 278.97`) | **`5,242.3` / `4,827.3` / `4,602.9`** |

---

## 실사용 최적 추론 조합 요약 (`sm_70` V100)

보유한 V100 구성에 맞춰 양자화 포맷(`VTQ` vs `FITQ`), 병렬화(`TP-EP` vs `PP` vs 멀티 레플리카), 드래프터를 선택하면 실사용 처리량이 **`1.3×~2.3×`** 달라집니다.

| 보유 V100 구성 | `Qwen4-35B-A3B` 최적 조합 | `Qwen3.8-Flash-Next` (`120B`) 최적 조합 | 실전 핵심 토폴로지 원칙 |
| :--- | :--- | :--- | :--- |
| **`1× V100-16GB`** *(PCIe/SXM2)* | `qwen4-vtq-5.1bpw` / `qwen4-4.2bpw` (`AVX2 int8` 오프로드) 또는 `qwen4-vtq-2.2bpw` (미스 `0` VRAM 상주) | `flash-vtq-3.4bpw` 또는 `flash-3.4bpw` (`AVX2 int8` 오프로드, `>= 96 GB` RAM 권장) | `VTQ`와 `FITQ` 모두 8-와이드 `AVX2 int8` CPU 레인이 PCIe와 병렬 동작하며, `16 GB` 단일 카드에서는 `4.2bpw`/`2.2bpw`가 VRAM 적중률을 높입니다. |
| **`1× V100-32GB`** | **`qwen4-vtq-4.5bpw`** (`128K` KV) 또는 **`qwen4-vtq-5.1bpw`** | `flash-vtq-3.4bpw` (`AVX2 int8` 오프로드) | 단일 카드 `100%` All-VRAM `VTQ` Direct-`HMMA.884` + 동거 `DFlash2-B16` (`--stages 0 --lang-guard auto`). |
| **`2× V100-16GB`** *(순수 PCIe **또는** NVLink2)* | **`qwen4-vtq-5.1bpw`** (`--stages 0,1 --parallel tp_ep`) | `flash-vtq-3.4bpw` (`PP-2` 오프로드) 또는 `flash-vtq-2.2bpw` (`48 GB`: `16+32G`) | **NVLink 없는 순수 PCIe 2장에서도** `Qwen4-35B`는 `PP-2` 대신 **`--stages 0,1 --parallel tp_ep` + `DFlash2-B16`**가 훨씬 빠릅니다. |
| **`4× V100-16GB`** *(64 GB NVLink2)* | **`qwen4-vtq-5.1bpw`** (`C=1`: `TP-EP-4`; `C=8+`: `--stages "0,1;2,3"`) | **`flash-vtq-3.4bpw`** (`55.05 GB` 코어, 미스 `0`, `TP-EP-4`) | **`100%` 정적 VRAM 절벽 안쪽**을 유지하세요(`64 GB`에서 미스 `0`인 `3.4bpw`가 `98%` 상주 `3.7bpw`보다 `+35%` 빠름). |
| **`6× V100-16GB`** *(96 GB NVLink2)* | **`qwen4-vtq-5.1bpw`**: **`4+2`** ([1,002.26 tok/s 쇼케이스](docs/SHOWCASE_QWEN4_1000TOK_V100.ko.md)) | **`flash-vtq-5.1bpw`** (`82.7 GB` 코어, `100%` All-VRAM) | `4× TP-EP-4` 타깃(`--stages 0,1,2,3 --parallel tp_ep`) + `2×` 듀얼 `DFlash2-B16`(`VX_DFLASH2_DEVICE=4 VX_DFLASH2_DEVICE2=5`) 구성을 권장합니다. |

- **`1×..6×` PCIe/NVLink 복사·실행 템플릿, 작업별 수락/온도 설정, NUMA 코어 배정 및 `volta-doctor` 클럭 튜닝 체크리스트 전문**: **[docs/OPTIMAL_SETUP_GUIDE.ko.md](docs/OPTIMAL_SETUP_GUIDE.ko.md)**

---

## 빠른 시작

### 1. 빌드 (Linux `x86_64`, CUDA 12.8 / 12.9, GCC 13–14)
```bash
cmake -S . -B build-volta -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-volta -j
```
*(GPU가 없는 환경에서는 `-DVX_CUDA=OFF`로 빌드해 `ctest`, `vx sim`, `vx inspect`, `vx plan --cards ...`를 실행할 수 있습니다.)*

### 2. 권장 양자화 모델 선택
- **Qwen4-35B-A3B (`Hugging Face: karwin7664`, 공식 12/7 MTP `e45bb95` 내장 + `DFlash2-B16` + 외부 표준 GGUF 호환)**:
  - **VTQ 1.0 전용 양자화 (`2.2 → 5.1 bpw`, 독립 양자화 레포: [wjsghk7664/VTQ](https://github.com/wjsghk7664/VTQ))**: [VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw), [4.5bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-4.5bpw), [4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-4.2bpw), [3.7bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-3.7bpw), [3.4bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-3.4bpw), [2.8bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-2.8bpw), [2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-2.2bpw) (`vx pull qwen4-vtq-5.1bpw`).
  - **Block-16 투기 드래프터**: [Qwen4-35B-A3B-KO-DFlash2-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16) (`vx pull qwen4-dflash2-b16`, `790 MB`, 권장), [Qwen4-35B-A3B-KO-DMTP-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-B16) (`vx pull qwen4-dmtp-b16`), [Qwen4-35B-A3B-KO-DMTP-v4](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-v4) (`vx pull qwen4-dmtp-v4`).
  - **FITQ-128 및 풀 8비트 표준 GGUF**: [VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw) (`vx pull qwen4-4.2bpw`), [FITQ-4.5bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-4.5bpw), [FITQ-2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw), [VX-Qwen4-35B-A3B-KO-Q8_0](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-Q8_0) (`38.13 GB` 코어).
- **Qwen3.8-Flash-Next (`120B MoE`, `Hugging Face: karwin7664`, 공용 `mtp.vxd` 동봉)**:
  - **VTQ 1.0 전용 양자화 (`2.2 → 5.1 bpw`)**: [VX-P6-Uncensored-VTQ-3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-3.4bpw) (`vx pull flash-vtq-3.4bpw`, **`55.05 GB` 코어 · `64 GB` All-VRAM 및 `1×/2×` PCIe 공식 기준 티어**), [VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-5.1bpw) (`96 GB`), [VTQ-4.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-4.2bpw) (`80 GB` `1+4` Hybrid), [VTQ-2.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-2.2bpw) (`48 GB` All-VRAM).
  - **FITQ-128 및 고밀도 `NL3`**: [VX-P6-Uncensored-FITQ-3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.4bpw) (`vx pull flash-3.4bpw`), [VX-P6-Uncensored-NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-CNY256) (`55.5 GB`), [VX-P6-Uncensored-NL3-XXS](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-XXS) (`46.5 GB`); 전체 카탈로그: [docs/MODELS.md](docs/MODELS.md).

### 3. 다운로드 · 점검 · 대화 · HTTP 서빙 실행
```bash
# 큐레이션 모델 원커맨드 다운로드(이어받기 + SHA-256 검증) 및 공식 VX_* 환경변수 확인
./build-volta/vx pull --list
./build-volta/vx pull qwen4-vtq-5.1bpw --dir ./models/qwen4-vtq51 --yes
./build-volta/vx env

# V100 하드웨어 프로브 및 3계층 메모리 계획 확인
./build-volta/vx probe
./build-volta/vx plan ./models/qwen4-vtq51/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf --notice

# 터미널 대화형 실행 (엄격 무손실 그리디는 --temperature 0 --no-relax, Qwen4 한/영 스크립트 가드는 --lang-guard auto 추가)
./build-volta/vx chat /path/to/model-00001.gguf --stages auto --lang-guard auto --temperature 0 --no-relax

# OpenAI · Ollama 호환 HTTP 서버 (127.0.0.1:8080, /metrics 및 스트리밍 Tool Calls 지원)
./build-volta/vx serve /path/to/model-00001.gguf --stages auto --lang-guard auto \
  --temperature 0.6 --top-p 0.90 --top-k 30 --min-p 0.05 --host 127.0.0.1 --port 8080

# [선택 옵션] 순수 한국어 대화 전용(영문·외국어 혼입 0% 차단, 코딩/영문 질문 시 자동 해제): --lang-guard auto-ko-only
# [선택 옵션] 글로벌 영문 전용(한글·한자 혼입 0% 차단 + 순수 영문 64K 어휘 자동 선택): --lang-guard auto-en
```

> **한국어·영어 품질 세팅 안내**: 외국어·영문 혼입이나 이상한 조어 생성을 막으려면 **[docs/QUALITY_GUIDE.ko.md](docs/QUALITY_GUIDE.ko.md)** 의 권장 샘플러(`--temperature 0.6 --top-p 0.90 --top-k 30 --min-p 0.05`, `repetition_penalty=1.0`, 반복 시 `--dry-multiplier 0.6`)와 용도별 `--lang-guard` 옵션(`auto` / `auto-ko-only` / `force-ko-only` / `auto-en`)을 꼭 확인하세요.

---

## 상세 문서 안내

| 문서 | 내용 |
|---|---|
| **[docs/SHOWCASE_QWEN4_1000TOK_V100.ko.md](docs/SHOWCASE_QWEN4_1000TOK_V100.ko.md)** | `6× V100` (`4+2`) `VTQ-5.1bpw` 단일 스트림 `1,002.26 tok/s`(무손실 `886.28`, `T=0.7` `804.50`) · `4K` 순수 프리필 `10,148.6 tok/s` 쇼케이스 + `300 W` 공장 순정 비교 및 재현 레시피 |
| **[docs/OPTIMAL_SETUP_GUIDE.ko.md](docs/OPTIMAL_SETUP_GUIDE.ko.md)** | 실사용 최적 추론 조합 가이드(`1×~6×` PCIe·NVLink 최적 매트릭스, `VTQ` vs `FITQ`, `TP-EP-2` vs `PP-2`, `4+2` vs 멀티 레플리카, 샘플링·시스템 튜닝) |
| **[docs/QUALITY_GUIDE.ko.md](docs/QUALITY_GUIDE.ko.md)** | 한국어·영어 추론 품질 세팅 가이드(외국어 혼입·이상한 단어/조어 방지, `--lang-guard`, `min_p`/`top_k`/`dry_multiplier`, BPW 기준선 및 클라이언트 설정) |
| **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** | 표준 6종 토폴로지 100% 공장 순정(`300 W` / `877.5 MHz`) `VTQ 1.0` 10개 도메인 · `4K/16K/32K` 프리필 실측표, 지원 특수 토폴로지 요약, 대표본 `KL` 95% CI 및 재현 명령 |
| **[docs/COMMUNITY_BENCHMARKS.md](docs/COMMUNITY_BENCHMARKS.md)** | 커뮤니티 제출 실측 벤치마크 (릴리스 버전별 인덱스: `V100-32GB` · `V100-PCIe` · `Titan V` · 듀얼소켓 NUMA 등) 및 제출 가이드 |
| **[benchmarks/prompts/README.md](benchmarks/prompts/README.md)** | 저장소 커밋 재현용 `.tok`/`.json` 프롬프트셋, `SHA256SUMS.txt` 및 `gen_long_ctx.py` |
| **[docs/MODELS.md](docs/MODELS.md)** | Qwen3.8-Flash-Next, Qwen4-35B-A3B 및 Mistral 5(`NemoChonk-Nano-95B`) 전체 모델·드래프터 카탈로그(`VTQ`, `FITQ`, `NL3`, `NL4`, `T4..Q8_0`, `@embedded`, `mtp.vxd`, `mistral5_mtp`, `DFlash2-B16`, `DMTP`), 3계층 메모리 및 `vx fetch-mtp` |
| **[docs/PRECISION_MODES.md](docs/PRECISION_MODES.md)** | `--mode default|reproducible|exact|lossless|fast`, Strict vs Relax 수락 규칙, 기본/옵트인 손실 항목별 `sm_70` KL 수치 및 정확 커널 범위 |
| **[docs/CLI_AND_ENV.md](docs/CLI_AND_ENV.md)** | 상세 빌드 방법, CLI 명령어 레퍼런스, `--lang-guard`, HTTP 루프백 보안, 주요 플래그 및 공식 지원 `VX_*` 환경변수 119종 |
| **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** | 내부 엔진 설계, 3계층 이동 시장, Volta `sm_70` 커널 구조, 디렉터리 지도 및 코드 규모·모듈화 로드맵 |
| **[CHANGELOG.md](CHANGELOG.md)** · **[SECURITY.md](SECURITY.md)** · **[CONTRIBUTING.md](CONTRIBUTING.md)** | 릴리스 이력(`v0.4.0`), 보안 정책 및 기여 가이드 |

## 라이선스
MIT — 자세한 내용은 [LICENSE](LICENSE)와 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)를 참고하세요. Hugging Face 동반 모델은 각 업스트림 원작 라이선스를 따르며(모든 리포에 `LICENSE` 전문 동봉), **Qwen4-35B-A3B** 파생 모델·드래프터는 **Apache-2.0**, **Qwen3.8-Flash-Next** 파생 모델·드래프터는 **Qwen Community License 1.0**으로 배포됩니다.
