# AdaXceed Phase 3 — 소비자 주력 MoE 기반 설계 (`sm_89`)

> **[English](MOE_FOUNDATION.md)** | **한국어**

이 문서는 **GPU 카드명 하드코딩 0%** 및 **중복 양자화 0건** 원칙하에 **`AdaXceed` (`sm_89`)**에 구축된 **소비자 주력 3개 MoE 모델용 Phase 3 기반 작업**을 정리합니다.

---

## 1. 소비자 주력 MoE 대상 범위 (우선 3종 한정)

| 우선순위 | 모델군 | 엔진 모듈 | 기존 비중복 포맷 및 드래프터 | 권장 소비자 Ada 티어 |
| :---: | :--- | :--- | :--- | :--- |
| **P1** | **`Qwen4-35B-A3B`** | `qwen4exp` (`src/multi/`, `src/prefill/tpep_pf_ops.cu`) | `FITQ-128` (`qwen4-2.2/3.4/4.2/5.1bpw`) + `DFlash2` / `DMTP B=16` | **8 GB** (`2.2bpw` VR) · **12–16 GB** (`3.4/4.2bpw` VR) · **24 GB RTX 4090** (풀-VRAM `4.2bpw`) · **2× 24 GB** (`TP-2 5.1bpw`) |
| **P2** | **`Qwen3.8-Flash-Next 125.7B`** | `qwen4exp` (`src/multi/`, `src/prefill/tpep_pf_ops.cu`) | `FITQ-128` (`flash-3.4/4.2/5.1bpw`) + `DFlash2` / `DMTP B=16` | **16–24 GB + 64 GB RAM** (`3.4bpw` VR 하이브리드 + AVX2) · **48 GB / 2× 48 GB** (풀-VRAM / `TP-2`) |
| **P3** | **`Mistral 5 Nano 95B`** *(NemoChonk-Nano-95B)* | `mistral5` (`src/mistral5/mistral5_engine.cu`, `mistral5_fitq1.cu`) | 공식 `FITQ 1.0` (`.fitq`, `4.0bpw`, `43.5 GB`) + `Native MTP` | **12–24 GB + 64 GB RAM** (`S3 VR 하이브리드 + AVX2`) · **2× 24 GB / 1× 48 GB** (`풀-VRAM / TP+EP`) |

---

## 2. 구현 완료된 기반 구성 요소 (Phase 3a — 유료 클라우드 비용 0원)

1. **텔레메트리 기반 Ada MoE 정책 헤더 (`src/arch/ada/ada_moe_policy.h`)**:
   - `plan_moe_l2_persist_budget()`: `24 MB..96 MB` Ada L2 캐시 전역에서 스래싱 없는 MoE 프리필·디코딩 활성화 버퍼 L2 영속 윈도우를 계산합니다(Windows WDDM `50%` / Linux-TCC `70%`, 과대 작업 세트 자동 제외).
   - `plan_m5_moe_splits()`: 기존 Ampere 고정 임계값 대신 실시간 `sm_count` 기반으로 Mistral 5 그룹드 MoE `128×128` / `128×64` IMMA 분할 계수(`1..4`)를 산출해 `24/34/66/80/128/142` SM Ada GPU 모두에서 높은 웨이브 점유율을 확보합니다.
   - `plan_qwen4_moe_persistent_ctas()`: 실시간 `sm_count`와 `optin_smem_bytes`로 Qwen4 / Flash-Next 영속 그룹드 FITQ-128 IMMA CTA 그리드를 동적 산정합니다.
   - `plan_moe_fp8_prefill_eligibility()`: Phase 3b Ada `FP8 E4M3/128` MoE 프리필 진입 게이트(GeForce `2×` 풀레이트 `F16Block128` vs L40S/RTX 6000 Ada `F32Direct`, 전문가당 최소 활성 토큰 수, L2 상주 스트립 높이)를 제공합니다.
   - `plan_moe_consumer_recipe()`: VRAM/RAM/WDDM 용량만으로 3종 MoE 모델을 기존 HuggingFace 비중복 체크포인트에 자동 매핑합니다.
2. **엔진 훅 연결 (`src/mistral5/mistral5_fitq1.cu`, `src/prefill/tpep_pf_ops.cu`)**:
   - `Mistral 5` `launch_m5_fitq1_plain8_linear`, `launch_m5_fitq1_moe_up`, `launch_m5_fitq1_moe_down`에 `AdaL2PersistGuard` 및 텔레메트리 기반 `plan_m5_moe_splits()`를 연결했습니다.
   - `tpep_pf_ops.cu` 그룹드 FITQ-128 IMMA 프리필의 `ada_tel` 조회를 레이어당 1회로 통합하고 `plan_qwen4_moe_persistent_ctas()`와 `AdaL2PersistGuard`를 연동했습니다.
3. **MoE 플래너 오라클 시뮬레이터 확장 (`vx sim`, `src/cli/vx_main.cpp`)**:
   - 소비자·워크스테이션 Ada (`sm_89`) 대표 토폴로지 7종(`RTX 4070 Super 12GB`, `RTX 4060 Ti 16GB`, `RTX 4070 Ti Super 16GB`, `RTX 4080 Super 16GB`, `RTX 4090 24GB`, `2× RTX 4090 48GB`, `RTX 6000 Ada / L40S 48GB`)을 추가해 전수 탐색 오라클 대비 플래너 정합성을 지속 검증합니다.
4. **결정론적 호스트 단위 테스트 (`tests/ada_policy_fixture.cpp` Suite 6)**:
   - L2 영속 경계, SM 수 비례 분할 계수, 영속 CTA 점유율, Phase 3b FP8 프리필 준비 게이트, `8/12/16/24/48 GB` 비중복 소비자 레시피, 그리고 `sm_89`에서의 `Qwen4Exp`·`Mistral5` `NativeSpecialized` 라우팅을 전수 검증합니다.

---

## 3. 후속 단계 (Phase 3b — 실기 `sm_89` MoE 벤치마크 및 커널 튜닝)

실기 `sm_89` 검증(예: 1× RTX 4090 + 1× RTX 4060 Ti 16GB) 진행 시:
1. **P1 (`Qwen4-35B-A3B`)**: `FITQ-128` (`4.2bpw` / `3.4bpw`) + `DFlash2`/`DMTP B=16` `sparkDash (EN + KO)` 및 `vx-prefill` (`4K/16K/32K`) 실측 후, 고밀도 청크용 `Ada-Dual-8` `FP8 E4M3/128` 전문가 프리필 확장.
2. **P2 (`Qwen3.8-Flash-Next 125.7B`)**: 소비자 Ada 환경에서 `3.4bpw` VR 하이브리드 + AVX2 오프로드 지연 및 `AdaL2PersistGuard` 적중률 실측.
3. **P3 (`Mistral 5 Nano 95B`)**: 공식 `FITQ 1.0` (`.fitq`) S3 VR 하이브리드 + 텔레메트리 분할 `128×128`/`128×64` + `Native MTP` 실측 후, Phase 1~3 전체 변경분을 업스트림 `CUDAXceed`에 일괄 통합.
