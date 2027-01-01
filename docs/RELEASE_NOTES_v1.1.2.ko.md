# CUDAXceed v1.1.2 릴리즈 노트 — Hopper `sm_90a` `Qwen3-8B-Q8_0` 물리 상한 포화 (PR `#34`), FITQ 2.0 `plain8` Tensor Core 프리필 (`#28`), Paged KV 입장 제어 및 6-샤드 CI 안정화

<p align="center">
  <a href="RELEASE_NOTES_v1.1.2.md">English</a> &nbsp;|&nbsp; <strong>한국어</strong> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.1.2.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.1.2.ja.md">日本語</a>
</p>

**CUDAXceed v1.1.2**는 **Hopper `sm_90a` `Qwen3-8B-Q8_0` 물리 루프라인 포화**(PR `#34`) 성과를 정식 패치 릴리즈로 통합하고, `#28`에서 제보된 **FITQ 2.0 `plain8` 프리필 ALU `dp4a` 병목**을 추가 VRAM `0`의 스트립 언팩 FP16 cuBLAS Tensor Core 경로로 해소하며, 고동시성 장문 버스트 환경의 **Dense 연속 배칭·`OpenAIServer` 안정화** 및 16 GB GitHub 러너 7-아키텍처 CUDA 12.9 CI OOM(`exit 137`) 방지 구조를 적용했습니다.

---

## 1. 주요 변경 사항

### 1.1 Hopper `sm_90a` `Qwen3-8B-Q8_0` 물리 상한 포화 (`1× H100 80GB SXM5`, PR `#34`)

- **네이티브 Hopper `sm_90a` 커널 (`0 B` 스필, `kcheck 0 failure(s)`)**:
  - Q8S 패킹 Hopper WGMMA (`hopper_q8s_sm90.cuh`), 워프 특화 FA3 `D=128` (`WS3`, `583.9 TFLOPS = 91.7%` 오버랩 천장), `gemv_v2` (`2,683 GB/s = 87.5%` Atlas HBM3 읽기 대역폭, `lm_head` `96.1%` 포화)를 통합했습니다.
- **`1× H100 80GB SXM5` `sparkdash` 실측 검증 (`Qwen3-8B-Q8_0`, `FP16-KV`, `T=0.0`, 3회 중 최고치)**:
  - **단일 스트림 디코드 (`C=1`)**: 순정 AR **`252.83–255.48 tok/s`**, 무손실 Suffix-Spec 최대 **`396.50 tok/s`** (`E[τ]=1.70`).
  - **순수 프리필 (`vx-prefill`)**: `4K` **`45,308.8 tok/s`** / `16K` **`34,941.7 tok/s`** / `32K` **`26,573.3 tok/s`**.
  - **배치 서빙 (`structured_c16`, `C=128`)**: **`13,065.27 tok/s`** (`pure_dec 14,451.03 tok/s`).

### 1.2 FITQ 2.0 `plain8` 스트립 언팩 FP16 cuBLAS Tensor Core 프리필 (`#28`)

- **원인 및 수정 (`src/dense/kern/gpu_fitq2.cu`)**:
  - `@freshminty00` 님의 CMP 170HX (`sm_80`) `Muse-Glimmer-1.5-30B-FITQ2` 프로파일링 제보(`layers.39..51.self_attn.o_proj` `plain8` 행렬이 프리필에서도 ALU `dp4a` GEMM으로 실행되던 병목)를 해결하기 위해 `launch_fitq2_plain8_linear`의 `R >= 65` 경로(`b_a8 == 128`, `sm_70..sm_120a`, `!exact_mode && !det_mode`, `fitq2_strip_prefill_enabled()`)를 `fitq2_unpack_plain8_strip_f16_kernel` + `dynamic_cublas().gemm_f16_tn_f32` (`launch_fitq2_plain8_strip_cublas_prefill`) 및 융합 `inv_rot128` + `add_to_y` 에필로그로 연결했습니다.
  - 기존 공유 `Fitq2StripSlab`을 그대로 재사용해 추가 VRAM 소모가 `0`이며, `int8_t(u8 ^ 0x80)` → FP16 변환이 `0 ULP` 무손실이고, 결정론 모드(`det_mode=true`)는 기존 정확한 `dp4a` 폴백을 유지합니다.
  - `vx dense kcheck --fitq2`에 `M=16` (`dp4a`), `M=96/141` (`rot_out=128` `add_to_y=false/true` 및 `rot_out=1`), `M=141` (`det_mode=true`) 회귀 테스트를 추가했습니다.

### 1.3 고동시성 장문 버스트 환경의 Dense 연속 배칭·`OpenAIServer` 안정화

- **Paged KV 용량 인식 입장 제어 (`src/dense/spec/batch_scheduler.{h,cpp}`, `tests/test_axd_host.cpp`)**:
  - `ContinuousBatchScheduler::admit_pending_jobs()`에 `paged_kv_decode_reserve_blocks()`와 `paged_kv_admission_allows()`를 추가해, 활성 슬롯들의 잔여 프리필 + 디코드 예약 블록이 가용 `(blocks_free + blocks_cached)` Paged KV 블록을 초과할 경우 추가 장문 요청을 슬롯에 과입장시켜 중도 HTTP 503 선점을 일으키지 않고 `pending_jobs_`에서 안전하게 대기하도록 개선했습니다(유휴 시 `active_slots == 0`에서는 선두 요청을 항상 입장).
  - `tests/test_axd_host.cpp`에 호스트 단위 테스트 `test_paged_kv_admission_control()`을 추가했습니다.
- **고동시성 버스트 여유 확장 (`src/dense/server/openai_server.cpp`)**:
  - `kMaxConcurrentClients`를 `128 → 512`로, 소켓 `::listen` 백로그를 `32 → 256`으로 상향해 200+ 동시 스트리밍 버스트 요청이 스케줄러 도달 전에 연결 거절되지 않도록 개선했습니다.

### 1.4 6-샤드 CUDA 12.9 CI 및 컨테이너 빌드 안정화

- `.github/workflows/docker-ghcr.yml`과 `.github/workflows/release.yml`의 7-아키텍처 CUDA 12.9 컴파일을 4샤드(`ninja -j 2`)에서 **6샤드(`ninja -j 1`, `-DVX_NVCC_THREADS=2`)**로 확장하고 `scripts/ci_cuda_shard.py`의 `hopper_kernels.cu.o` LPT 가중치를 `950`으로 조정해 16 GB GitHub 러너의 `exit 137` OOM을 방지했습니다.

---

## 2. 검증된 빌드·스필·테스트 매트릭스

| 검증 대상 | 하드웨어 / 툴체인 | 검증 결과 |
| :--- | :--- | :--- |
| **Linux CUDA 12.9 (`70-real;90a-real`, `-DVX_WERROR=ON`)** | `epyc-server` GCC 13 + CUDA 12.9 | 0경고·0에러, **`39/39` CTest 100% PASS** (신규 `test_paged_kv_admission_control` 및 `vx-export-fork-selftest` 포함) |
| **`ptxas -v` 스필 감사 (`gpu_fitq2.cu`)** | `sm_70` + `sm_90a` | `fitq2_unpack_plain8_strip_f16_kernel`: **`sm_70` `13 regs` / `0 B` spill**, **`sm_90a` `15 regs` / `0 B` spill**; `vx-audit-ptxas-spills`·`vx-kernel-stack-ratchet` PASS |
| **실물 Volta `sm_70` FITQ 2.0 커널 검증** | Tesla V100-SXM2 16GB (`vx dense kcheck --fitq2`) | **`0 failure(s)`** — `plain8`: `M=1` `1.42e-04`, `M=16` `2.27e-04`, `M=141 det` `2.64e-04`, **`M=96/141 TC` `rel_l2` `1.79e-04`** (`rot`/`add`/`nr`), `argmax=95/95` |
| **PR `#34` Hopper `sm_90a` 루프라인 게이트** | `1× H100 80GB SXM5` + Codex `gpt-6.3-astra` (`-s read-only`) | Round 1→Round 2 **`# READY TO MERGE` (`P0=0 / P1=0`)** 통과 후 머지 완료 (`4f68fd6`) |
