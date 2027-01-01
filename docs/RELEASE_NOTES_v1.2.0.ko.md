# CUDAXceed v1.2.0 릴리즈 노트 — CUDA 12.5+ Green Contexts SM 파티셔닝, Persistent `ATXQ`/`VXQ` 디코드 메가커널, `CpuLane` 세대 캐시(`VoltaXceed#77`) 및 실기 이슈 수정(`#37`, `VoltaXceed#78–#82`)

<p align="center">
  <a href="RELEASE_NOTES_v1.2.0.md">English</a> &nbsp;|&nbsp; <strong>한국어</strong> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.0.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.0.ja.md">日本語</a>
</p>

**CUDAXceed v1.2.0**은 `libcuda` 정적 링크가 없는 클린룸 **CUDA 12.5+ Green Contexts SM 파티셔닝**과 `M=1` VRAM 상주 `ATXQ`/`VXQ` FFN 디코드용 **SM 단위 단일 런치 Persistent 메가커널** 두 축의 아키텍처 기능을 도입하고, **`VoltaXceed` PR `#77`** 워커 전용 `CpuLane` 세대 캐시(+동시성 결함 2건 수정)와 실기 멀티 GPU·Volta `sm_70`·오프로드·`vx serve` 이슈 6건(**`CUDAXceed #37`**, **`VoltaXceed #78–#82`**)을 함께 통합한 마이너 릴리즈입니다.

---

## 1. 주요 변경 사항

### 1.1 CUDA 12.5+ Green Contexts SM 파티셔닝 (`src/gpu/green_ctx.cuh`, `tests/green_ctx_fixture.cu`, `ds41_expert_pool.cu`, `hybrid_engine.cu`)

- `cudaGetDriverEntryPointByVersion`으로 `cuDevSmResourceSplitByCount`, `cuDevResourceGenerateDesc`, `cuGreenCtxCreate`, `cuGreenCtxStreamCreate`, `cuGreenCtxDestroy`를 런타임 동적 해석하는 클린룸 Driver API 래퍼(`src/gpu/green_ctx.cuh`)를 추가했습니다(최소 드라이버 `12050` / CUDA 12.5+, `libcuda.so` / `nvcuda.dll` 정적 링크 0건).
- 구버전 드라이버(`< 12.5`) 및 미지원 GPU에서는 시작 오류 없이 일반 non-blocking CUDA 스트림으로 자동 안전 폴백합니다.
- `src/ds41/ds41_expert_pool.cu`와 `src/dense/engine/hybrid_engine.cu`에 `VX_GREEN_CTX`(`0` / `1` / `auto`) 및 `VX_GREEN_CTX_AUX_SMS`를 연결했고, `scripts/export_fork.py`에 `gpu/green_ctx.cuh`를 반영해 12개 파생 포크 전부가 자급자족 빌드를 유지하도록 했습니다.
- **`RTX 3060 12GB` 실측 검증 (`sm_86`, 28 SMs, 드라이버 13.3, CUDA 12.9 런타임, `vx-green-ctx-fixture`)**:
  - `24+4`, `22+6`, `20+8` 분할 전체에서 하드웨어 `%smid` 중첩 **`0`건**을 검증했습니다.
  - 포화 컴퓨트 환경 A/B 보조 커널 지연(15회 반복, `24+4` SMs):

| 스트림 구성 | 보조 커널 p50 | 보조 커널 p95 | 보조 커널 평균 | 격리 배수 |
| :--- | ---: | ---: | ---: | ---: |
| 일반 Non-Blocking 스트림 | `11.721 ms` | `12.079 ms` | `11.810 ms` | `1.0×` |
| **Green Context 분할 (`24+4` SMs)** | **`0.055 ms`** | **`0.116 ms`** | **`0.063 ms`** | **`p50 212.0×` / `p95 104.5×`** |

### 1.2 `M=1` `ATXQ`/`VXQ` FFN 디코드용 SM 단위 단일 런치 Persistent 메가커널 (`src/dense/kern/gpu_persistent_decode.cuh`, `tests/persistent_decode_bench.cu`, `hybrid_engine.cu`, `axd_kcheck.cu`)

- VRAM 상주 `M=1` `ATXQ`/`VXQ` FFN 디코드용 클린룸 단일 런치 Persistent 메가커널(`VX_PERSISTENT_DECODE=auto|1|det|0`)을 추가했습니다.
- acquire-release 디바이스 아토믹(`atom.acq_rel.gpu.global.add.u32`)을 사용하며 `--mode reproducible` / `EngineConfig::deterministic` 및 활성 Green Context SM 서브셋과 호환됩니다.
- `sm_70`/`sm_86`/`sm_90a` 전 아키텍처 **`0 B` 로컬 스필**(`vx-audit-ptxas-spills` PASS) 및 `VX_GREEN_CTX=1 VX_PERSISTENT_DECODE=1` 조건 `vx dense kcheck` **실패 `0`건**(`gc_sm4_diff=0.0`, `replay_diff=0.0`)을 검증했습니다.

### 1.3 `VoltaXceed` PR `#77` 업스트림 통합 (`CpuLane` 워커 전용 세대 캐시) + 동시성 수정 2건 (`src/offload/cpu_lane.{h,cpp}`, `tests/cpu_lane_cache_fixture.cpp`)

- 워커 전용 세대 캐시 `xbuf`/`e2` 호스트 오프로드 버퍼(`src/offload/cpu_lane.{h,cpp}`)를 이식하고 `tests/cpu_lane_cache_fixture.cpp`를 추가했습니다.
- 업스트림 검수 과정에서 발견한 동시성 버그 2건(`try_dq()` 재사용 시 `w->xbuf_gen` 무효화 누락 P0, `stop()/start()` 세대 초기화 누락 P1)을 함께 수정했습니다.
- `vx-cpu-lane-cache-fixture` **`50/50` 멀티스레드 스트레스 PASS**를 검증했습니다.

### 1.4 실기 멀티 GPU · Volta `sm_70` · 오프로드 · `vx serve` 수정 (`CUDAXceed #37`, `VoltaXceed #78–#82`)

- **`CUDAXceed #37` (TP=2 `--max-slots >= 2` + DFlash-2)**: 멀티 슬롯 GPU 샘플러 생명주기, 슬롯 인덱스 기반 SWA KV 커밋(`Tp2TreeCommitPlan32::swa_slot_id`), 배치 트리 라우팅, `prefill_slot > 0` 탭 캡처, DFlash 어텐션 위치 계산 및 `release_slot_kv()` 이후 유휴 SWA 프리픽스 보존을 수정했습니다(`tp2_engine.cu`, `dflash_drafter.cu`, `batch_scheduler.cpp`).
- **`VoltaXceed #78` (`sm_70` Qwen4-35B VTQ 디코드 회귀)**: Volta `sm_70` 정규 VTQ HC3 + `vtq_direct` 융합 route-prep 경로를 복구하고(정규 VTQ 타입 ID `64..69`의 64비트 마스크 시프트 오버플로 해소), `VtqWarpCb`를 K-루프 밖으로 호이스팅했으며, Default 모드의 `VX_TP_HOST_FP16=auto` 대칭 FP16 호스트 메일박스 리덕션(Exact/Reproducible/verify에서는 FP32 유지)과 `H=2048` DFlash-2 `gamma`/`gamma_relax` 기본값을 복원했습니다.
- **`VoltaXceed #79` (P6-Flash + `mtp.vxd` greedy 결정성 / 조기 EOS / `--mtp-resident > n_expert`)**: `s3_tail_skip`(`tail-skip-r7`), `s3_tail_depth_r6`, `shadow_tail`을 OptIn으로 하향해 `--mode default`에서 라우팅된 전문가를 0건 드롭하고 draft-root 정합성을 유지하며(`--mode fast` 및 S5 window-tail opt-in에는 명시적 `--disable`을 존중해 `tail-skip-r7`을 자동 번들), `--mtp-resident > n_expert`는 경고 후 안전 클램핑합니다.
- **`VoltaXceed #80` (P6-Flash MTP 드래프터 448/512 자동 LRU 상주)**: 자동 MTP LRU 호스트 핀이 `VX_MMAP_OFFLOAD=auto` RAM 여유를 침범하지 않도록 가드하고, `>= 15 GB` 카드에 여유 VRAM이 있을 때 `<= 2.0 GB` MTP 전문가 테이블을 전량(`E/E`) VRAM 상주로 유지하며 시작 리포트에 `MTP residency:` 전용 줄을 추가했습니다.
- **`VoltaXceed #81` (P6-Flash 28.8 GB PLE 상주)**: Linux `MappedFile::lock_range()`(`mlock()`)와 `--ple-lock` / `VX_PLE_LOCK=1`(CLI 플래그가 환경변수보다 우선, `std::optional<bool>`)을 추가하고, `vx`·`vx-prefill`에 `--ple-direct` / `--ple-map` / `--ple-lock` 및 구조화된 PLE 모드/폴백 로깅을 연결했습니다.
- **`VoltaXceed #82` (Mistral 5 `vtq_mod` 프리필 청킹 & `vx serve` 옵션)**: `mistral5/vtq_mod`의 워크로드 인식 자동 프리필 청크 사이징을 복원하고, `vx serve`에서 `--chunk <rows>`를 Mistral 5·Gemma 4·DeepSeek-V4.1 및 서빙 스케줄러 `--chunk-max`로 전달하며, `vtq_mod` 네이티브 `--lora` / `--lang-guard`를 활성화하고 기본 `mistral5`/`gemma4` 백엔드의 `--lang-guard auto` / `--lang-profile`은 경고 후 비활성화(`force` / `--ban-mask`는 fail-closed 유지)하도록 정리했습니다.

---

## 2. 검증 빌드 · 스필 · Codex 머지 게이트 및 크로스 플랫폼 매트릭스

| 검증 항목 | 하드웨어 / 툴체인 | 검증 결과 |
| :--- | :--- | :--- |
| **Codex 머지 게이트 리뷰 (`gpt-6.3-astra`)** | PR `#38` 대상 3라운드 제한 (`R1 max` → `R2 high resume` → `R3 high clean`) | R1 P1 9건 검출(전량 `136a181` 수정) → R2 8/9 해소·회귀 0건(잔여 S5 결합 `86db4f9` 수정) → R3 기존 P1 전량 해소 확인(`P0=0`) 및 최종 P1 1건(`cuGreenCtxStreamCreate` 최소 드라이버 `12050` / CUDA 12.5+) 검출 후 `5e4ef03`에서 수정·재검증 완료 |
| **Linux GCC 13 Host (`-DVX_CUDA=OFF`)** | `epyc-server` GCC 13 (`86db4f9`) | `175/175` 타깃(경고 `0`건), **CTest `39/39` PASS**, `vx sim` 위반 `0`건, `vx-export-fork-selftest` **`12/12` 포크 PASS**, `vx-loss-policy-fixture` **`71/71` 체크 PASS** |
| **Linux CUDA 12.9 (`70-real;90a-real`, `-DVX_WERROR=ON`)** | `epyc-server` GCC 13 + CUDA 12.9 | `261/261` 타깃(경고 `0`건), `vx-kernel-stack-ratchet` PASS, `vx-audit-ptxas-spills` PASS(`0 B` 스필), `ldd` 기준 `libcuda.so` 정적 의존성 0건 |
| **Windows MSVC + CUDA 12.9 (`sm_86`, RTX 3060) 및 CUDA 13.5** | VS 2022 BuildTools + CUDA 12.9 & 13.5 (`5e4ef03`) | `vx-green-ctx-fixture` PASS(`p50 212.0×` / `p95 104.5×`, SM 중첩 `0`), `vx-plan-fixture` `ALL_PLAN_FIXTURE_PASS`, `vx-cpu-lane-cache-fixture` `50/50` PASS, `vx dense kcheck`(`VX_GREEN_CTX=1 VX_PERSISTENT_DECODE=1`) 실패 `0`건, CUDA 13.5 `nvcc.exe /W4 /WX` PASS, `dumpbin /IMPORTS` 기준 `nvcuda`/`cublas` 정적 임포트 0건 |

---

## 3. 클린룸 및 라이선스 고지

`src/gpu/green_ctx.cuh` 및 `src/dense/kern/gpu_persistent_decode.cuh`는 독자적인 클린룸 구현이며 외부 서드파티 소스 코드를 복제하지 않았습니다. 업스트림 라이선스 및 제3자 고지는 [LICENSE](../LICENSE)와 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)에 그대로 유지됩니다.
