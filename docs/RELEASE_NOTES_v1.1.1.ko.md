# CUDAXceed v1.1.1 릴리즈 노트 — Hopper `sm_90a` Cycle 11b · `2× H200` 풀-VRAM Cycle 2, `DeepSeek-V4.1` 진짜 멀티슬롯 연속 배칭, `XQ v4.0` / `XQ-KV v2` 및 커뮤니티 PR (`#21`, `#24`)

<p align="center">
  <a href="RELEASE_NOTES_v1.1.1.md">English</a> &nbsp;|&nbsp; <strong>한국어</strong> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.1.1.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.1.1.ja.md">日本語</a>
</p>

**CUDAXceed v1.1.1**은 Hopper `sm_90a` 아키텍처 팩을 **1× H100 80GB SXM5 Cycle 11b** 및 **2× H200 141GB HBM3e NV18 100% 풀-VRAM Cycle 2** 루프라인 수렴 단계로 끌어올리고, `DeepSeek-V4.1-Flash` (`ds41`)의 **진짜 멀티슬롯 연속 배칭(`M = B` 상주 KV, 최대 16슬롯)**을 정식 구현하며, **`XQ v4.0`** 및 **`XQ-KV v2`** (`#25`, `#26`), `@USSUERNAME`의 **커뮤니티 PR 2건** (`#21`, `#24`, 멀티아키텍처 가드 포함), 그리고 CUDA 12.8/12.9 및 CUDA 13.x용 `nvcc --list-gpu-code` 자동 프로브를 통합한 패치 릴리즈입니다.

---

## 1. 주요 변경 사항

### 1.1 Hopper `sm_90a` Cycle 11b (`1× H100 80GB SXM5`) 및 `2× H200 141GB HBM3e` 풀-VRAM Cycle 2

- **네이티브 `MXFP8` WGMMA (`VX_HOPPER_MXFP8_WGMMA=1`, `0 B` 스필)**:
  - `GgmlType::MXFP8` (`33 B / 32 원소`)을 정확한 지수 시프트 Block-128 E4M3 스트리핑으로 `128×128` / `128×256` FP8 WGMMA (`TMA 2D + PDL`)에서 실행해, `1× H100 80GB SXM5`에서 **`667.0 TFLOPS`** (`0.32 ms`), `2× H200 141GB SXM5` GPU 0 / GPU 1에서 **`695.9 / 700.8 TFLOPS`** (`0.31 ms`)를 달성했습니다 (`4096×5120×5120`, `vx gpu-kcheck --synthetic` Test 17 및 `vx dense kcheck` `0 failures`).
- **1× H100 80GB HBM3 SXM5 Cycle 11b 루프라인 (`CUPTI dropped=0`, `STL=0`)**:
  - **`Muse-Glimmer-1.5-30B-FITQ2-16G-32k`** *(W1, 100% HBM3, INT8 KV)*: 4K/16K/32K 프리필 **`11,951.1 / 10,899.1 / 9,839.0 tok/s`** (C0 대비 `7.01× / 6.51× / 6.00×`), `M=1` RAW **`133.58 tok/s`**, `C=16` RAW 합산 **`908.65`** / 순수 **`1,036.84`** (C0 대비 `6.59×`).
  - **`AX-Muse-Glimmer-1.5-30B-NVFP4`** *(W2, `W4A8-FP8` WGMMA, 100% HBM3, INT8 KV)*: 4K/16K/32K 프리필 **`12,235.0 / 10,956.6 / 9,896.4 tok/s`** (`6.58× / 6.01× / 5.57×`), `M=1` RAW **`127.74 tok/s`** (`5.81×`), `C=16` RAW 합산 **`1,106.24`** / 순수 **`1,248.65`** (C5 대비 `+40.2% / +43.4%`).
  - **`VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw`** *(W3, QSA `br4/br8` ITS 데드락 수정 + V2 Q8 GEMV/Q8S HC, `VX_HOPPER_W3_Q8_V2=1`)*: 4K/16K/32K 프리필 **`23,262.9 / 20,747.8 / 19,212.5 tok/s`**, 무손실 `DFlash2-B16` `T=0.0` EN Struct **`826.59 tok/s`** (`E[τ]=9.07`), EN Code **`690.58`** (`8.94`), KO Struct **`742.73`** (`8.47`), `T=0.7` EN Code **`667.92`** (`9.81`), `C=16` RAW **`1,260.41`** steady / **`1,328.43`** overlap-dec.
  - **`BX-NemoChonk-Nano-95B-Uncensored-MXFP4`** *(W4, 100% HBM3)*: 4K/16K/32K 프리필 **`13,189.2 / 13,254.0 / 12,175.6 tok/s`** (`6.68× / 6.75× / 6.31×`), `M=1` RAW **`209.61`** (`VX_HOPPER_M5_MOE_R1=1` 선택 시 `213.30`), 무손실 `MTP` `T=0.0` EN Struct **`373.41`** (`E[τ]=2.90`), `C=16` RAW **`1,252.93`** steady / **`1,316.92`** overlap-dec.
  - **단일 H100 대형 MoE 오프로드 (`W5` / `W6`)**: `NemoChonk-422B-MXFP4` 32K 프리필 **`2,816.2 tok/s`**, `MTP` Struct **`62.71`**, `C=16` RAW **`152.04`**; `DeepSeek-V4.1-Flash-1214-VTQ-T3` (자동 콜드 스틸) 무손실 `DSpark` KO Struct **`49.08 tok/s`** (`E[τ]=6.35`), EN Struct **`44.46`** (C0 대비 `+18.8%`).
- **`2× NVIDIA H200 141GB HBM3e SXM5 NV18` 100% 풀-VRAM Cycle 2 (`CUPTI dropped=0`)**:
  - **`NemoChonk-Flash-422B-Pruned-MXFP4`** *(W5, `TP+EP-2` NV18, 100% HBM3e `179.95 GB`, 사전 역양자화 FP16 밀집 섀도 풀 `VX_M5_HOPPER_DENSE_F16=1`, 무플래그 `mistral5` Auto-DP 우회)*: 4K/16K/32K 프리필 **`6,023.7 / 6,235.8 / 6,103.9 tok/s`** (정확 `next=1095/1009/27602`), `M=1` RAW **`115.33`** (`45 ms` TTFT), 무손실 `MTP` EN Struct **`166.72`** (C1 7종 KO Code **`229.33`**), 무플래그 `C=16` RAW Struct **`578.54`** steady / **`642.69`** overlap-dec (C1 의도치 않은 자동-DP `168.75` 대비 `3.81×`, C1 TP+EP 대비 `+34.0% / +32.0%`).
  - **`VX-DeepSeek-V4.1-Flash-1214-Uncensored-VTQ-T3`** *(W6, `TP+EP-2` NV18, 100% HBM3e `15,360/15,360` 엑스퍼트, `lamport2=0ULP`, `P4B coop4`, 자동 `pf_super=16384`, `PINNED_RAM` Engram-FP8 + `VRAM` DSpark)*: 4K/16K/32K 프리필 **`6,241.0 / 7,920.9 / 8,227.0 tok/s`** (C1 대비 `+55.5% / +56.3% / +52.3%`, 기본 `VX_HOPPER_DS41_MHC_TF32=0`, 정확 `next=223/685/4693`), `M=1` RAW **`130.00`** (`38 ms` TTFT), 무손실 `DSpark` `T=0.0` EN Struct **`320.41`** (`E[τ]=6.35`), KO Struct **`322.38`** (`6.35`), KO Code **`305.03`** (`6.51`), `T=0.7` EN Struct **`295.26`** (`6.35`).

### 1.2 `DeepSeek-V4.1-Flash` (`ds41`) 진짜 멀티슬롯 연속 배칭 (`M = B` 상주 KV, 최대 `16`슬롯)

- **아키텍처 및 커널 (`src/ds41/`, `src/arch/hopper/hopper_ds41_sm90.cu`, `src/serve/ds41_backend.cpp`)**:
  - 기존 직렬 1-슬롯 KV 스왑 디코드를 스트라이드 `[S, ...]` GPU 상주 슬롯별 CSA2 KV (`win_kv_cache`, `compress_kv`, `index_k`, L2/L8/L14 `r=2` carryover)로 교체하고 `ds41_select_resident_kv_slots()` (`VXDS_RESIDENT_KV_SLOTS` 수동 오버라이드, 최대 `kDs41MaxSlots = 16`)로 자동 산정해 풀-VRAM 환경에서는 16슬롯 전체를 상주시키면서 오프로드 환경의 `GpuExpertPool` 고갈을 방지했습니다.
  - 1-GPU / PP / `TP+EP-2` (`lamport2=0ULP`) / `TP+EP-4` (`lamport4`) 전 토폴로지에서 단일 패스 `forward_decode_batch(M = B)`를 구현하고, 슬롯별 배치 RoPE·window-KV·압축기·scatter·indexer·CSA2 sparse attention 커널(Hopper `sm_90a` `k_hop_ds41_csa2_sparse_attn_d512_sm90`: `108–110 regs`, `0 B` 스필 포함)을 탑재했습니다.
  - `Ds41Backend` 기본 서빙 슬롯을 `8`로 상향(`--slots`/`--max-active` 최대 `16` 반영, `vx chat`은 명시적 `slots=1` 유지)하고 O(1) 제로카피 `ensure_slot_resident_locked`, 핀드 LRU 축출, `dspark_kv_stale` 가드, 그리고 Codex 검증을 거친 슬롯 0 프리필 복구 격리 및 `kv_global_reset_epoch_` 동기화를 적용했습니다.
- **실물 GPU 통제 A/B 검증 (`VX-DeepSeek-V4.1-Flash-1214-VTQ-T2`, `ctx=4096`, `T=0.0`, `PINNED_RAM` Engram-FP8)**:
  - **`4× Tesla V100-SXM2 16GB` (`sm_70`, PP-4, VRAM 상주 `37.4%` + CPU AVX2 오프로드)**: `C=1` **`30.14 tok/s`**, 구형 직렬 `C=8` (`VXDS_RESIDENT_KV_SLOTS=1`) **`29.09 tok/s`** (`0.97×`), 신규 진짜 `M = B` 배치 `C=4` **`61.60 tok/s`** (`2.04×`), `C=8` **`78.45 tok/s`** (**`C=1` 대비 `2.60×` / 구형 직렬 `C=8` 대비 `2.70×`**), `C=16` (`kv_slots=16`) **`80.40 tok/s`** (`C=1` `34.94` 대비 `2.30×`), 핀드 LRU 축출 (`8`슬롯 / `4`상주) **`52.80 tok/s`** (`36.60` 대비 `1.44×`), `DSpark` `C=1` (`63.66`) → `C=4` 배치 (`61.38`) → `C=1` (`63.54`, 완전 일치 복귀).
  - **`2× Tesla V100-SXM2 16GB` `TP+EP-2` (`lamport2=0ULP`, VRAM `13.9%`)**: `C=1` `32.27` → `C=8` 배치 **`51.01 tok/s`** (`1.58×`, `8/8` 정상 출력).
  - *참고*: `docs/BENCHMARKS.ko.md`의 `2× H200` Cycle 2 `C=8` 수치(`80.14 tok/s`)는 배치 구현 이전 직렬 1-슬롯 스왑 경로에서 측정된 값이며, `2× H200`에서의 신규 `M = B` 배치 재측정은 아직 미실측입니다.

### 1.3 `XQ v4.0`, `XQ-KV v2` 및 CUDA 13 호환성

- **네이티브 `XQ v4.0` 및 `XQ-KV v2` (`#25`, `#26`)**: 제로-배리어 4-워프 `dp4a`, 1-런치 FA+Rot128, 144-그룹 혼합 VXQ (`VXQ v2.1` / `ATXQ v2` / `TXQ v1`), 네이티브 `XQ-KV v2`, `sm_75+` VXQ IMMA 프리필 및 MoE AVX2 INT8 오프로드를 통합했습니다.
- **CUDA 12.8/12.9 및 CUDA 13.x 자동 프로브 (`CMakeLists.txt`)**: `enable_language(CUDA)` 이전에 `nvcc --list-gpu-code`를 조회해 CUDA 13.x에서는 제거된 `sm_61`/`sm_70` 플래그 없이 `sm_75..sm_121a`를 타깃팅하고, CUDA 12.8/12.9에서는 Volta `sm_70`을 포함한 전 아키텍처를 빌드합니다.

---

## 2. 통합된 커뮤니티 PR

`CUDAXceed v1.1.1`에 2건의 Volta `sm_70` 최적화 PR을 기여해 주신 **`@USSUERNAME`** 님께 감사드립니다 (커밋 작성자 이력 보존 및 7개 아키텍처 `cc==70` 가드 검증 완료):

- **`@USSUERNAME`** (**`CUDAXceed#21`**): Volta `sm_70` FP16 디코드 (`dp4a` / `HMMA.884`) 및 배치 서빙 개선.
- **`@USSUERNAME`** (**`CUDAXceed#24`**): Volta `sm_70` `Q4_K` / `Q6_K` / `Q8_0` Tensor Core 프리필·디코드 최적화.

---

## 3. 검증된 빌드·테스트·리뷰 매트릭스

| 검증 대상 | 하드웨어 / 툴체인 | 검증 결과 |
| :--- | :--- | :--- |
| **Linux CUDA 12.9 (`70-real;90a-real`, `-DVX_WERROR=ON`)** | `epyc-server` GCC 13 + CUDA 12.9 | **`257/257` 타깃**, 0경고·0에러, **`39/39` CTest 100% PASS**, `vx-export-fork-selftest` **`12/12` PASS** |
| **Windows MSVC 19.44 (`/W4 /WX`) + CUDA 12.9** | Windows x64 (`86-real`, `-DVX_WERROR=ON`) | 0경고·0에러, `vx-ds41-rdma-fixture` PASS (기본 및 `VXDS_RESIDENT_KV_SLOTS=1`), RTX 3060 `ds41_multislot_kcheck` **0 failures** |
| **Spill 감사 (`cuobjdump -res-usage`)** | `sm_70` + `sm_90a` 오브젝트 | `hopper_ds41_sm90`: **0 / 143** non-zero stack/local (`108–110 regs`); 신규/수정 `ds41_kernels` 전원 **0 B** spill/stack |
| **실물 Volta `sm_70` 커널 검증** | Tesla V100-SXM2 16GB (`vx gpu-kcheck --synthetic`) | **0 failure(s)** (`ds41_multislot_kcheck` `S=8 B=8 pos=0..16385`, `worst_max_abs=6.104e-05`, `worst_relL2=9.121e-05`) |
| **릴리즈 사전 PR 리뷰 게이트** | Codex PR Review Gate v2.1 (`gpt-6.3-astra`, `-s read-only`) | Round 1 (`max`) P1 2건 해소 (`7d1b788`) → Round 2 (`high`, 범위 봉인) **`# READY TO MERGE` (`P0=0 / P1=0`)** |
