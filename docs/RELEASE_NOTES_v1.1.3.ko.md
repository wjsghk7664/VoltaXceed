# CUDAXceed v1.1.3 릴리즈 노트 — Volta · Ampere · Hopper (`sm_70` / `sm_86` / `sm_90a`) 특화 양자화(`VXQ` / `ATXQ` / `TXQ` / `HXQ` / `XQ-KV v2` / `FITQ 2.0 MoE`) 물리 루프라인 최적화

<p align="center">
  <a href="RELEASE_NOTES_v1.1.3.md">English</a> &nbsp;|&nbsp; <strong>한국어</strong> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.1.3.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.1.3.ja.md">日本語</a>
</p>

**CUDAXceed v1.1.3**은 CUDAXceed의 전용 특화 양자화 포맷(**`VXQ`**, **`ATXQ`**, **`TXQ`**, **`HXQ WGMMA+TMA`**, **`XQ-KV v2`**, **`FITQ 2.0 MoE & Dense`**) 전반에 대한 2단계 실실리콘 물리 루프라인 최적화 패치입니다. **`Tesla V100-SXM2-16GB` (`sm_70`)**, **`RTX 3060 12GB` (`sm_86`)**, **`H100 80GB HBM3` (`sm_90a`)** 실장비에서 6개 아키텍처(`sm_70/75/80/86/89/90a`) `0 B` 로컬 스필 및 전 합성·E2E 무손실 정합성 `0 failure(s)`로 검증을 완료했습니다.

---

## 1. 주요 변경 사항

### 1.1 Hopper `sm_90a` 특화 양자화 루프라인 (`1× H100 80GB HBM3`, `132 SMs`)

- **4-Stage TMA 2D+1D `HXQ WGMMA` (`src/arch/hopper/hxq_wgmma_sm90.cuh`)**:
  - `ncu`로 규명한 K-루프 내 직렬 글로벌 스케일 `LDG` 524만 회(`stalled_long_scoreboard 70.3%`)를 4-stage TMA 1D SMEM 스케일 파이프라인으로 전면 대체해 컨슈머 K-루프 글로벌 `LDG 0회`·분기 `0개`를 달성하고, Tensor Core 활성률을 `5.5×` (`6.75% → 37.22%`, GateUp 최대 `~680 TOPS`) 끌어올렸습니다.
  - `199 KiB` SMEM 기반 4-stage `128×256` 2× A-재사용 슈퍼커널(`k_hxq_wgmma_s8_128x256_tma_sm90<OutSegT, CONST_B_SCALE>`), `2:2` `I2F:exact22` 승격 균형, 컴팩트 `unroll 1` `OutSeg4` 경계 에필로그, 그리고 `TXQ`에서 K-루프 `b_sc` TMA와 타일당 64회 `FMUL`을 생략하는 `CONST_B_SCALE=true` 고속 경로를 추가했습니다.
- **고SM(`sm_cnt >= 80`) 점유율 및 교차점 최적화 (`src/dense/kern/gpu_fitq_sm86.cuh`)**:
  - `kFitqLmArgmaxMaxChunks`를 `256 → 1024`로 확장(멀티패스 `stage2` 리덕션), Hopper 2-pass WGMMA 교차점을 `M >= 32 → M >= 128`(`VX_HXQ_HOPPER_MIN_M`)로 상향, `M=1`용 8-warp Split-K(`VXQ`/`ATXQ`) 및 4× CTA 점유율(`TXQ` `GateUp`), `M=33..64` L2 상주 A/B 실측 최적 기본값(`VX_XQ_M64_TILE`: `VXQ`/`ATXQ` `mode=2`, `TXQ` `mode=0`)을 적용했습니다.
- **`1× H100 80GB HBM3` (`sm_90a`, `Qwen3-8B`, INT8 KV, `T=0.0`, `lossless=yes`) 실측 결과**:

| 포맷 | 시나리오 | 기준 (Cycle 0) | v1.1.3 (최종) | 향상폭 |
| :--- | :--- | ---: | ---: | ---: |
| **`VXQ_T2`** (`2.43 bpw`) | `M=1` Decode (agg / pure) | `308.3 / 347.6 tok/s` (`TTFT 49.4 ms`) | **`381.2 / 408.5 tok/s`** (`TTFT 13.2 ms`) | **+23.6% / +17.5%** (`3.74×` TTFT) |
| **`VXQ_T2`** (`2.43 bpw`) | `~5K` Prefill TTFT | `783.6 ms` | **`208.3 ms`** (`~24.0K tok/s`) | **`3.76×`** |
| **`VXQ_T2`** (`2.43 bpw`) | `C=64` Decode (agg / pure) | `1,903.8 / 2,237.3 tok/s` | **`3,229.9 / 5,597.6 tok/s`** | **`2.50×` pure_dec** |
| **`ATXQ_T2`** (`2.43 bpw`) | `M=1` Decode (agg / pure) | `259.4 / 286.9 tok/s` (`TTFT 49.5 ms`) | **`353.0 / 374.1 tok/s`** (`TTFT 12.4 ms`) | **+36.1% / +30.4%** (`3.99×` TTFT) |
| **`ATXQ_T2`** (`2.43 bpw`) | `~5K` Prefill TTFT | `785.1 ms` | **`209.1 ms`** (`~23.9K tok/s`) | **`3.75×`** |
| **`ATXQ_T2`** (`2.43 bpw`) | `C=64` Decode (agg / pure) | `1,445.3 / 1,636.0 tok/s` | **`3,416.5 / 6,137.5 tok/s`** | **`3.75×` pure_dec** |
| **`TXQ_T2`** (`2.32 bpw`) | `M=1` Decode (agg / pure) | `241.8 / 267.2 tok/s` (`TTFT 49.5 ms`) | **`297.4 / 312.8 tok/s`** (`TTFT 13.3 ms`) | **+23.0% / +17.1%** (`3.72×` TTFT) |
| **`TXQ_T2`** (`2.32 bpw`) | `~5K` Prefill TTFT | `791.8 ms` | **`216.1 ms`** (`~23.1K tok/s`) | **`3.66×`** |
| **`TXQ_T2`** (`2.32 bpw`) | `C=64` Decode (agg / pure) | `977.6 / 1,054.3 tok/s` | **`3,262.3 / 5,893.3 tok/s`** | **`5.59×` pure_dec** |

### 1.2 `XQ-KV v2` 배치 Tensor-Core 프리필 및 결정론적 멀티-CTA 평균 (`gpu_xq_kv_v2.cuh`, `hybrid_engine.cu`, `tp2_engine.cu`)

- 8-CTA/head × 16-M-stripe 결정론적 FP32 `k_xq_kv2_compute_head_means_fast` / `_batch_fast`(`hybrid_engine.cu` 및 `tp2_engine.cu` 공통 연결), Stage-0 다중 시퀀스 인과 Tensor-Core 배치 프리필, CUDA Graph `xq_kv` 길이 버킷 해싱, Short-KV 저점유율 가드, 그리고 `sm_80+` 1-launch 배치 압축해제 + `k_flash_batch_prefill_m16n8k16_d128_sm86` 융합 경로(`n_seqs >= 4`, `max_seq_toks < 512`, `D=128`, non-sliding)를 도입해 `C=64` 런치 폭주를 `7,056`회(`31.3 ms`)에서 `72`회(`1.34 ms`, **`23.3×`**)로 압축했습니다.
- **`XQ-KV v2` (`Qwen3-8B VXQ_T2 + --kv-xq3`, `T=0.0`, `lossless=yes`) 실측 결과**:
  - **H100 (`sm_90a`)**: `C=64` Decode `1,116.3 / 1,223.5 →` **`2,945.9 / 4,955.0 tok/s` (`4.05×` pure_dec)**; `C=16 ~2.5K` Batched PF `wall 6,436.5 / TTFT 362.7 ms →` **`1,579.9 / 79.2 ms` (`4.07× / 4.58×`)**; `C=4 ~5K` Batched PF `wall 3,465.2 / TTFT 751.3 ms →` **`919.1 / 172.1 ms` (`3.77× / 4.37×`)**.
  - **V100 (`sm_70`, 160W cap)**: `C=16 ctx=4096` KO `635.27 →` **`774.36 tok/s` (+21.9%, `pure_dec 957.84`)**, EN `746.41 →` **`831.48 tok/s` (+11.4%, `pure_dec 975.19`)**; `C=16 ~2.5K` Batched PF `agg 13.96 / TTFT 4,335 ms →` **`63.24 tok/s` (+353%) / `828.3 ms` (`5.23×`)**; `C=4 ~5.1K` Batched PF `agg 5.87 / TTFT 10,131 ms →` **`28.56 tok/s` (+386%) / `1,821.2 ms` (`5.56×`)**.
  - **RTX 3060 (`sm_86`)**: `C=16 ctx=4096` EN `458.17 →` **`628.83 / 750.48 tok/s` (+37.2%)**.

### 1.3 `FITQ 2.0 MoE & Dense` 멀티-아키텍처 루프라인 (`gpu_fitq2_moe.cu`, `gpu_fitq2.cu`, `ds41`/`qwen4`)

- `M=1` 2-stage 레지스터 프리페치 더블 버퍼링 + Gate↔Up 핑퐁 + Split-K 점유율 상향, `sm_75`/`sm_80+` 2-stage `cp.async` XOR-Swizzle IMMA, Volta `sm_70` `HMMA.884` Grouped MoE(`G_MAX=16`), `32 MiB` L2-Strip 2-pass 프리필(`M >= 128`), Hopper `sm_90a` 3-WG `128×256` TMA+WGMMA(`M >= 128`), `M=4..32` 4-warp Split-K(`k_fitq2_packed_a8_imma_splitk16`), 희소 `M=16` MoE 그룹 게이팅(`VX_FITQ2_MOE_GRP_MIN_AVG=2`), 타이트 `gu_grid_y`/`dn_grid_y` 상한(`M=256` 빈 CTA 88–97% 제거), `ds41`/`qwen4` 쌍·삼중 프로젝션 공유 Block-128 A8 양자화, `gpu_fitq2.cu` Turing `sm_75` IMMA 및 Ada `sm_89` Block-128 FP8 프리필을 추가했습니다.
- **`VX_FITQ2_MOE_BENCH=1` 실측 결과 (3종 GPU 모두 `0 failure(s)`)**:
  - **H100 (`sm_90a`, `132 SMs`)**: `MoE Qwen4-35B-A3B` `M=16` `0.274 →` **`0.216 ms` (`667.4 GB/s`, +26.9%)**, `M=256` `0.390 →` **`0.325 ms` (`546.5 GB/s`, `39.6 TOPS`, +20.0%)**; `Dense 4096×4096 fq3` `M=1 / 16 / 256` **`0.018 / 0.021 (3.19×) / 0.055 ms (156.2 TOPS, 1.78×)`**; `fq4` **`0.018 / 0.019 (3.05×) / 0.056 ms (153.0 TOPS, 1.77×)`**.
  - **V100 (`sm_70`, 160W cap)**: `MoE` `M=1` `0.120 →` **`0.090 ms` (+33.8%)**, `M=16` `1.066 →` **`0.849 ms` (+25.5%)**, `M=256` `2.275 →` **`1.239 ms` (`10.40 TOPS`, +83.7%)**; `Dense fq3` `M=256` `15.5 →` **`20.28 TOPS` (+30.8%)**.
  - **RTX 3060 (`sm_86`)**: `MoE` `M=1` `0.293 →` **`0.173–0.198 ms` (+48–69%)**, `M=16` `1.661 →` **`0.932 ms` (+78.4%)**, `M=256` `2.250 →` **`1.432 ms` (+57.1%)**; `Dense fq3` `M=1` `0.142 →` **`0.050 ms` (`2.83×`)**, `M=256` `8.55 →` **`19.93 TOPS` (`2.33×`)**; `fq4` `M=256` `7.89 →` **`19.71 TOPS` (`2.50×`)**.

### 1.4 `XQ v4.0` (`VXQ` / `ATXQ` / `TXQ`) Volta · Ampere 개선 (`gpu_xq_v22.cuh`, `ada_*.cuh`, `turingq_imma4_sm75.cuh`)

- `VXQ` 2-stage `cp.async`(`sm_80+`, `sm_75` 4 B 스필 동시 제거), Volta `sm_70` `ATXQ` `M=2..47` `HMMA.884` 연결, Ada FP8 `sm_90a` 데드 스필(`56 B / 8 B`) 제거 및 호스트 fail-closed 가드, 멀티-GPU/그래프 캡처 안전 `turingq_device_sm_count()`를 적용했습니다.
- **`Qwen3-8B` (INT8 KV, `T=0.0`, `lossless=yes`) 실측 결과**:
  - **RTX 3060 (`sm_86`)**: `VXQ_T2` `C=16` `501.78 →` **`721.00 / 869.86 tok/s` (+43.7%)**, `~5K` PF `1,718.7 →` **`2,126.5 tok/s` (+23.7%)**; `ATXQ_T2` `C=16` `689.89 →` **`776.05 / 950.42 tok/s` (+12.5%)**; `TXQ_T2` `M=1` `78.99 →` **`84.57 tok/s` (+7.1%)**.
  - **V100 (`sm_70`, 160W cap)**: `ATXQ_T2` `C=16` `579.91 / 660.85 →` **`796.20 / 967.60 tok/s` (+37.3% / +46.4%)**; `VXQ_T2` `C=16` **`843.86 / 1,035.65 tok/s`**.

---

## 2. 검증 빌드 · 스필 · 자가검수 · 크로스플랫폼 게이트 요약

| 검증 대상 | 하드웨어 / 툴체인 | 검증 결과 |
| :--- | :--- | :--- |
| **4-도메인 라인 단위 자가검수** | 전체 17개 코드 수정 파일 (`+9,287 / -865`줄) | P0 1건(`k_hxq_wgmma_fp8_sm90` 미선언 스트라이드), P1 3건(`axd_kcheck` Test 7e Path 0a 커버리지, `Fitq2ActScratch::ensure_mid_a8` 디바이스 추적, Hopper WGMMA 선할당·폴백 오류 전파), P2/P3 하드닝 10건 전수 수정 |
| **Codex PR 리뷰 게이트 (`gpt-6.3-astra`)** | 읽기 전용 R1 (`max`) → R2 (`high`), `origin/main..d1ae21b` | R1 P1 1건(`k_hxq_wgmma_s8_sm90` 비-TMA 폴백 패딩 스케일 스트라이드) 포착 → `d1ae21b` 수정(`sm_90a` 5종 HXQ 커널 `0 B` 스필) → R2 **`# READY TO MERGE` (`P0=0 / P1=0`)** |
| **Linux CUDA 12.9 (`70;90a`, `-DVX_WERROR=ON`)** | `epyc-server` GCC 13 + CUDA 12.9 | 경고 0 / 오류 0; **`39/39` CTest 100% PASS** (`vx-audit-ptxas-spills`, `vx-kernel-stack-ratchet`, `vx-export-fork-selftest` 포함) |
| **6-아키텍처 `ptxas -v` · `cuobjdump` 스필 감사** | `sm_70 / 75 / 80 / 86 / 89 / 90a` | `gpu_fitq2_moe.cu` 6/6 아키텍처 **`0 bytes spill`**; Phase 2 신규 커널 전종 **`LOCAL:0`** |
| **실장비 GPU 커널 정합성 (`kcheck`)** | `H100 80GB` (`sm_90a`), `V100` (`sm_70`), `RTX 3060` (`sm_86`) | `vx gpu-kcheck --synthetic` + `vx dense kcheck` 3대 아키텍처 모두 **`0 failure(s)`** |
| **Windows MSVC (`/W4 /WX`, `sm_86`)** | VS 2022 BuildTools + CUDA 12.9 | `vx.exe`, `axd-host-tests.exe` **ALL HOST TESTS PASS (`0 failures`)** |
