# CUDAXceed v1.2.1 릴리즈 노트 — 실사용 전방위 하드닝(서빙·API / 멀티슬롯·멀티GPU / 오프로드·디스패치·투기디코딩) 및 영구 CI 회귀 차단 게이트

<p align="center">
  <a href="RELEASE_NOTES_v1.2.1.md">English</a> &nbsp;|&nbsp; <strong>한국어</strong> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.1.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.1.ja.md">日本語</a>
</p>

**CUDAXceed v1.2.1**은 실사용 안정성 전면 하드닝 패치 릴리즈입니다. 서빙·API·CLI, 멀티슬롯·멀티GPU 캐시, 오프로드·양자화 디스패치, CI 사각지대 4대 영역에 대한 정밀 전수 감사를 바탕으로 **실사용 P0 12건과 P1 17건**, 그리고 **Codex 머지 게이트 P1 지적 7건**을 모두 해결하고, CTest · UBSan · E2E 프로토콜 CI · 실기 GPU `kcheck`에 걸친 **영구 회귀 차단 게이트**를 구축했습니다.

---

## 1. 주요 변경 사항

### 1.1 서빙 · 프로토콜 · 토크나이저 · CLI 하드닝

- **Dense `<tool_call>` 특수 토큰 보존 (`src/dense/server/openai_server.{h,cpp}`)**: `TagOutputStreamParser::push_token()`을 개선해 단일 특수 토큰 `<tool_call>`/`</tool_call>`이 `skip_special=true`에 의해 삭제되어 평문 `content`로 유출되지 않고 구조화된 `tool_calls`로 정확히 분리되도록 수정했습니다.
- **`vx::json_escape()` UTF-8 유효성 검증 (`src/core/json.cpp`)**: 멀티바이트 UTF-8 시퀀스를 검증하고 불완전한 부분 바이트 토큰을 `U+FFFD`로 치환해 한국어·CJK·이모지 바이트 단위 BPE 토큰의 `logprobs: true` 응답이 항상 유효한 UTF-8 JSON을 생성하도록 수정했습니다.
- **Dense 스트리밍 로그 확률 정합성 및 오류 프레이밍 (`src/dense/server/openai_server.{h,cpp}`)**:
  - `TokenIdTracker`와 `LogprobTrackerT`를 `StopSequenceFilter`와 연동해 분할 UTF-8 토큰에서도 `delta_token_ids`와 `logprobs`를 동일 시점에 확정·전송하고, `/v1/completions`와 `/v1/chat/completions` 모두 종료 SSE 청크에 잔여 꼬리 로그 확률을 포함하도록 수정했습니다.
  - 스트리밍 도중 스케줄러/CUDA 오류 발생 시 소켓을 바로 끊지 않고 구조화된 SSE 오류 프레임, `[DONE]`, chunked 종료자(`0\r\n\r\n`)를 정상 전송합니다.
- **통합 `serve::Tokenizer` 사전분할 규칙 및 HF `tokenizer.json` 하드닝 (`src/serve/tokenizer.cpp`)**:
  - `qwen3`/`qwen2`/`deepseek-r1-qwen`은 `PreKind::Qwen35`, `llama-bpe`/`llama3`/`smaug-bpe`는 `PreKind::LlamaBpe`(`\p{N}{1,3}`), `deepseek-v3`는 3단계 Isolated `PreKind::HyV4`로 연결하고, OpenAI 원문 규칙의 `PreKind::Gpt2`(`split_gpt2`, 연속 `\p{N}+` 및 선택적 선행 공백)를 구현했습니다. 미구현 사전분할기는 오토크나이징 대신 명시적 거부(fail-closed)합니다.
  - 중복 빈 `""` 패딩 토큰, 결손 머지 규칙, HF `tokenizer.json` gap ID(`<SPECIAL_N>`)를 안전하게 처리합니다.
- **스트림 취소 · CLI 우선순위 · 백엔드 정합성 (`src/serve/{anthropic,ollama,http_server,openai,cli,gpu_backend,dense_backend}.cpp`, `src/dense/cli/axd_main.cpp`, `src/dense/plan/dense_planner.h`, `src/hy4/hy4_backend.cpp`, `src/gpu/qwen4_fitq2_engine.cu`)**:
  - 취소된 스트림이 Anthropic `/v1/messages`에서 가짜 `end_turn`으로 끝나거나 Ollama `/api/*`에서 NDJSON이 잘리지 않고 명시적 오류 프레임을 반환하도록 수정했고, `openai.cpp`에 `hy4` `<tool_calls:opensource>` 분할 태그 보류를 추가했습니다.
  - 환경변수 대비 CLI 우선순위(`AXD_EXACT_FP32`, `AXD_NO_RELAX`, `VX_COMMIT_SYNC`)를 바로잡고, `vx dense run --prefill-chunk` 연결, `cmd_bench_serve` 전 불리언 옵션 `parse_dense_bool_arg()`(`=false`) 통일, `parse_parallel_pref()` `--parallel split` 별칭 추가, 다중 `--track-opt "s5:...|s3:..."` `|` 분할, `--models-dir` 카탈로그 `/v1/models/swap` 시 `drafter-auto=1` 유지, `DenseBackend` exact 모드 FP16 KV 최종 정책 적용을 완료했습니다.
  - `Hy4ServeBackend`(`"stages"`, UUID/PCI 디바이스 해석, `--draft auto`, `--chunk`/`--mode`, `RequestError` 격리로 영구 503 차단) 및 `Qwen4Fitq2ServeBackend`(`open_slot()`/`forward_tokens()` 진입 시 `cudaSetDevice`, 빈 문법 분포 시 fail-closed `RequestError`, `"slots"`/`"max-slots"`, UUID/PCI 디바이스 해석)를 수정했습니다.

### 1.2 멀티슬롯 · 멀티GPU · 프리픽스 캐시 · Hopper 하드닝

- **DS4.1 공유 GPU KV 슬랩 소유권 보호 및 멀티모달 서빙 (`src/ds41/{ds41_engine.h,ds41_engine.cu,ds41_fitq2_engine.cu}`, `src/serve/{backend.h,sched.h,sched.cpp,openai.cpp,ds41_backend.cpp}`)**:
  - `clear_preserving_gpu_slabs()`와 `ensure_ds41_gpu_kv_slab()`에 `use_count() == 1` 가드를 추가해 공유 스냅샷 슬랩을 제자리 초기화하지 않고 분리 할당하도록 수정했습니다.
  - `--device >= 1` 환경 지원을 위해 `Ds41Fitq2Engine` `step_one_token()`/`forward_tokens()` 진입 시 `cudaSetDevice(cfg.device)`를 추가했습니다.
  - DS4.1 `--vision` 요청을 `openai.cpp`/`sched.cpp`(`prepare_multimodal_prompt`, `chunk_start_pos`, `vision_key`)에 정식 배선하고 `Ds41Backend::prefix_compat_hash()`를 보완했습니다.
- **Dense Paged-KV SWA 재사용 · `truncate_slot_kv()` 동기화 · GPU COW (`src/dense/engine/{paged_kv.h,hybrid_engine.{h,cu},fitq1_engine_backend.cu,fitq1_tp2_backend.cu}`)**:
  - SWA 블록 트림 기준을 `max_swa_win`으로 수정(혼합 윈도우 레이어 조기 절단 방지), SWA suffix 라딕스 재사용 보존, `truncate_slot_kv()`와 `PagedKvManager` 동기화, 공유/봉인 블록 쓰기 전 `prepare_write_range()` GPU D2D COW 복제, HTTP 503 입장 제어를 위한 `paged_glob`/`paged_swa` 보수적 통계 합산, 그리고 `HybridDenseEngine::raw_backend()` 직접 위임 단순화를 적용했습니다.
- **TP 어휘 정렬 · Hopper Split-KV 풀 · 멀티슬롯 투기디코딩 (`src/dense/engine/tp2_engine.cu`, `src/arch/hopper/hopper_kernels.cu`, `src/dense/kern/gpu_dense_ops.cuh`, `src/dense/spec/{dflash_drafter.cu,batch_scheduler.cpp}`, `src/spec/dflash2_cuda.cu`, `src/serve/sched.cpp`)**:
  - TP2/TP4 `vocab_shard` 경계를 64토큰 단위로 정렬해 64비트 GPU 문법 비트마스크 어긋남을 제거했습니다.
  - Hopper `sm_90a` 정적 Split-KV 스크래치를 디바이스·스트림별 바운드 풀(CUDA Graph 캡처 외부 사전 할당 및 해제)로 교체하고 `hopper_compute_paged_decode_gqa_splits()`로 그래프 키를 일치시켰습니다.
  - `DFlashDrafter::propose_chained_continuation()` 정합성(`slot_max_written_end[0]`, 공유 활성 상태, `adapair_s8`, 유효 SWA 경계), 슬롯별 `on_slot_prefill_tap_chunk(slot_id, ...)`, `DFlash2` 단일 슬롯 리와인드(`kv_ring_covers` + `ctx_len`), `Scheduler::deliver()` 조기 종료/`think_cap` KV 오염 차단을 수정했습니다.

### 1.3 오프로드 · 양자화 디스패치(`0..127`) · WDDM 메모리 하드닝

- **128비트 `GgmlTypeBitset` 및 에일리어싱 제거 (`src/kern/type_bitset.h`, `src/kern/hc3_expert_impl.cuh`, `src/gpu/engine_hc3_expert.cu`, `src/offload/{cpu_lane.h,cpu_lane.cpp,moe_stage_window.cuh,sched.cpp}`)**:
  - 64비트 타입 마스크와 `[64]` 텔레메트리 배열을 범위 검사 `0..127` `GgmlTypeBitset` 및 `CpuLaneStats::kMaxTypes = 128`로 전면 교체해 UB 시프트 및 `VXQ`/`VTQ` mod-64 충돌(`VXQ_T3(85)`↔`IQ3_S(21)`)을 제거하고, `launch_gu_to_hbuf`에 Volta VTQ 지원을 추가했습니다.
- **무손실 기본값 정책 및 RAM/WDDM 가드 (`src/offload/{s3_registry.cpp,engine_track.cuh,moe_stage_host.cuh}`, `src/gpu/engine_impl.cuh`, `src/spec/{spec_engine.h,spec_env_config.cuh}`, `src/gemma4/*`, `src/mistral5/*`, `cmake/arch_pack.cmake`, `scripts/export_fork.py`, `src/kern/registry.h`)**:
  - `s3_q2_live_r7`과 `moe_cpu_act`를 `OptIn`으로 하향(`--mode fast` 번들), `out.fitq` 게이트 수정 및 `e.pick` 이후 `[ROOFLINE-EST]` 출력 순서를 교정했습니다.
  - `dmtp_diet` 자동 상주 힌트(`mtp_resident_auto_hint`) 전달, `spec_env_config.cuh` 순환 `eff_pool` RAM 가드 수정, 극한 RAM 압박 시 `moe_stage_host.cuh` `usable_mm_b` 반전 조건 수정, Gemma 4·Mistral 5 Windows WDDM 가용 VRAM 상한 및 `--ctx auto` 적용, `CardMatch::matches()` `cc_minor` 가드 수정, `cmake/arch_pack.cmake` 및 `scripts/export_fork.py` `CX_ARCH_HAS_SM80_PLUS` 통합, 그리고 `src/dense/kern/gpu_persistent_decode.cuh`의 Turing `sm_75` `persistent_min_ctas_per_sm()` 상한(`<= 4` CTAs/SM = `1024` 스레드/SM) 클램프로 Linux 7-Arch `-DVX_WERROR=ON` `ptxas` 빌드를 정상화했습니다.

### 1.4 영구 회귀 차단 CI 및 GPU 게이트 (Wave 3)

- **`tests/realworld_hardening_fixture.cpp`** 신설 및 CTest 등록(9개 스위트 `144/144` 검증: UTF-8 `json_escape`, Dense `<tool_call>` 분리, 골든 사전분할 토큰 ID, `--mode default` `Lossy::DefaultOn` 화이트리스트, `GgmlTypeBitset` 0..127, `Ds41GpuKvSlab`, `PagedKvManager` SWA/truncate/COW, `CardMatch`/`CpuLaneStats`, UTF-8 스트리밍 logprob 일치, `--parallel split`).
- **`.github/workflows/ci.yml`**에 **`tests/e2e_realworld/run_ci_mock.sh`**(실제 TCP/HTTP/SSE/Anthropic/Ollama/Router 39개 테스트) 편입 및 **`CMakeLists.txt`**에 **`tests/test_staged_converters.py`** 등록.
- `plan_fixture.cpp`, `silicon_atlas_policy_fixture.cpp`, `green_ctx_fixture.cu`에 **`VX_REQUIRE_GPU=1`** 무음 스킵 금지 가드 추가 및 `src/dense/cli/axd_kcheck.cu`에 1-GPU `slot=1` + `truncate_slot_kv(1, 20)` + GPU COW + `release_slot_kv()` 검증 추가.

---

## 2. 빌드 · 감사 · Codex 머지 게이트 검증 매트릭스

| 검증 대상 | 하드웨어 / 툴체인 | 검증 결과 |
| :--- | :--- | :--- |
| **Codex 머지 게이트 리뷰 (`gpt-6.3-astra`, read-only)** | 2라운드 한정 (`R1 max` → `R2 high` 범위 봉인 `resume`) | **`# READY TO MERGE`** — **`P0=0 · P1=0`** (`75e1d9f`에서 R1 P1 7/7 전부 해소, `HybridDenseEngine` P2 단순화, `vx.exe` CLI 파서 8/8 독립 검증 통과) |
| **Linux GCC 13 Host (`-DVX_CUDA=OFF -DVX_WERROR=ON`)** | `epyc-server` GCC 13 | `177/177` 타깃(`0` 경고), **CTest `41/41` PASS**, `vx sim` `0` 위반, `vx-realworld-hardening-fixture` **`144/144` PASS**, `vx-export-fork-selftest` **`12/12` 포크 PASS** |
| **UBSan (`-fsanitize=undefined -fno-sanitize-recover=all`)** | `epyc-server` GCC 13 | `vx-realworld-hardening-fixture` **`144/144` PASS, `0` UB** |
| **E2E Real-World Lane A (`tests/e2e_realworld/run_ci_mock.sh`)** | `epyc-server` | **`39 passed, 0 failed`** (`43.10s`) |
| **Linux CUDA 12.9 (`70-real;90a-real` + `75-real`, `-DVX_WERROR=ON`)** | `epyc-server` GCC 13 + CUDA 12.9 + V100 `sm_70` | `263/263` 타깃(`0` 경고) + `sm_75` `hybrid_engine.cu`/`axd_kcheck.cu` `ptxas --warning-as-error` PASS(`0` 오류/경고), `ldd` 정적 `libcuda.so`/`libcublas` 0건, `vx-kernel-stack-ratchet` PASS, `vx-audit-ptxas-spills` PASS (`0 B`), V100 `vx-realworld-hardening-fixture` **`144/144`**, V100 `vx dense kcheck` **`0 failure(s)`** |
| **Windows MSVC `/W4 /WX` + CUDA 12.9 (`sm_86`)** | VS 2022 BuildTools + RTX 3060 12GB | 오류 `0`건, `dumpbin /IMPORTS vx.exe` 정적 `nvcuda`/`cublas` 0건, `vx-realworld-hardening-fixture` **`144/144`**, `vx-serve-protocol-fixture` **`3,517`**, `axd-host-tests` **`0 failures`**, `vx-plan-fixture` **PASS 32**, `vx-green-ctx-fixture` **PASS (`p50 224.1×` / `p95 171.0×`)**, `vx dense kcheck` **`0 failure(s)`** |

---

## 3. 클린룸 및 라이선스 고지

`v1.2.1`의 모든 변경분(`src/kern/type_bitset.h`, `split_gpt2`, `LogprobTrackerT`, `tests/realworld_hardening_fixture.cpp` 포함)은 독자 작성된 원본 구현이며 외부 프로젝트 소스 코드를 복사하지 않았습니다. 업스트림 라이선스 및 제3자 고지는 [LICENSE](../LICENSE)와 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)에 그대로 유지됩니다.
