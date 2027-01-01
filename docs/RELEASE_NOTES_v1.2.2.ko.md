# CUDAXceed v1.2.2 릴리즈 노트 — 네이티브 Gemma 4 MoE FITQ 1.0 서빙 (`VoltaXceed#83`) 및 Mistral 5 `vtq_mod` Paged/Hybrid VRAM+RAM KV (`VoltaXceed#84`)

<p align="center">
  <a href="RELEASE_NOTES_v1.2.2.md">English</a> &nbsp;|&nbsp; <strong>한국어</strong> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.2.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.2.ja.md">日本語</a>
</p>

**CUDAXceed v1.2.2**는 **`VoltaXceed #83`**(단일 GPU 및 멀티-GPU TP+EP 전 구간 네이티브 Gemma 4 MoE 26B-A4B FITQ 1.0 `.fitq` 서빙)과 **`VoltaXceed #84`**(16 GB 카드에서도 단문 프리필 속도나 전문가 VRAM 상주율을 희생하지 않고 최대 512K 장문 컨텍스트를 서빙하는 Mistral 5 `vtq_mod` 64-토큰 Paged/Hybrid VRAM+RAM KV 캐시)를 해결하는 기능·실기 수정 패치 릴리즈입니다. 영구 호스트/GPU 회귀 차단 게이트(`163/163` 하드닝 검증)와 3라운드 상한 Codex(`gpt-6.3-astra`) 리뷰 + 스트림 순서 보강(`P0=0 · P1=0`)을 모두 통과했습니다.

---

## 1. 주요 변경 사항

### 1.1 네이티브 Gemma 4 MoE FITQ 1.0 (`.fitq`) 서빙 (`VoltaXceed #83`)

- **정확한 MoE / Dense FITQ 디스패치 (`src/dense/cli/axd_main.cpp`, `src/dense/cli/bundle_hub.cpp`, `src/dense/fitq/fitq_dense_model.cpp`, `src/gguf/gguf.cpp`)**:
  - `is_dense_model_path()`와 `bind_dense_fitq()`가 `meta.model`(중첩 `config.text_config` 포함), `moe=true`, `num_experts > 1`, 전문가 텐서 역할/이름을 정밀 검사하도록 수정해 Gemma 4 MoE `.fitq` 컨테이너가 Dense 백엔드로 오라우팅되지 않고 항상 MoE 엔진으로 진입하게 했습니다.
  - `ModelFiles::open()`이 중첩 `meta.model.config.text_config`를 표준 `general.architecture=gemma4` 하이퍼파라미터로 언래핑하도록 개선했습니다.
- **Gemma 4 MoE FITQ 1.0 모델 바인딩 및 바이트 정산 (`src/model/gemma4.cpp`)**:
  - 비공유 `lm_head.weight` 감지, 무시 대상 비전 타워 텐서 바이트 정산(밀집 가중치 예산에서는 제외하되 컨테이너 총 바이트에 포함해 `vx inspect` 오경고 `0`건 달성), 필수 텐서 누락 검증(`!is_swa && hp.attention_k_eq_v`인 경우에만 `v_proj` 생략 허용)을 포함한 `bind_gemma4_fitq()`를 구현했습니다.
- **네이티브 단일 GPU 및 멀티-GPU TP+EP FITQ 1.0 실행 (`src/gemma4/gemma4_engine.cu`, `src/gemma4/gemma4_kernels.{cuh,cu}`, `src/mistral5/mistral5_fitq1.cu`)**:
  - `Int8Row` 임베딩용 GPU 커널 `launch_g4_embed_lookup_fitq1_int8row()`를 추가했습니다(`Exact`, `Int8Row`, 비회전 `Plain8` 임베딩 지원, 미지원 저장 형식은 초기화·조회 단계에서 fail-closed).
  - 기존의 무조건 실패하던 라우팅 전문가 `vx::fail(...)` 플레이스홀더와 단일 GPU 제한을 제거하고, 완전한 FITQ 1.0 라우팅 전문가 실행(fused `gate_up` 및 split `gate`+`up`, `down`, Tier 1 정적 VRAM·Tier 2 LRU·Tier 3 CPU 폴백) 및 로드 시점 회전 크기 검증(`rot_out <= 128`, `rot_in <= 4096`)을 구현했습니다.
  - `launch_g4_row_amax_f32()`, `launch_g4_quantize_a8_with_amax()`, 그리고 스트림 순서가 보장된 `cudaMemcpyAsync(..., rc.stream)` + 이벤트 동기화 기반 `run_linear_tp_ksharded()`를 추가해 멀티-GPU TP K-분할 FITQ 1.0 A8 리니어(`o_proj`, `mlp.down_proj`)가 랭크 간 행별 `amax`를 MAX-AllReduce하여 단일 GPU A8과 동일한 스케일로 양자화되도록 보장했습니다.

### 1.2 Mistral 5 `vtq_mod` 64-토큰 Paged/Hybrid VRAM+RAM KV 캐시 (`VoltaXceed #84`)

- **핫 VRAM 페이지 + Zero-Copy Mapped Pinned 호스트 RAM 오버플로 (`src/mistral5/vtq_mod/{mistral5_engine.h,mistral5_engine_impl.cuh,mistral5_engine_load.cu,mistral5_engine_decode.cu,mistral5_engine_spec.cu,mistral5_engine.cu,mistral5_kernels.{cuh,cu},mistral5_backend.cpp,mistral5_pp_plan.h,mistral5_pp_worker.cu}`)**:
  - 본체 MQA 레이어와 Native MTP(`d_kv_k`, `d_kv_v`, 스케일, `d_idx_k`, MTP KV 뷰) 전반에 VRAM 핫 페이지와 `cudaHostAlloc(Portable|Mapped)` 제로카피 호스트 RAM 오버플로 페이지로 구성된 64-토큰 페이징 KV 풀을 구현했습니다. 단·중문 프롬프트는 핫 VRAM 페이지에서 최대 프리필 속도를 유지하고, 256K/512K 장문 컨텍스트는 손실 없이 pinned RAM으로 오버플로되며 절약된 VRAM은 자동으로 전문가 상주율 향상에 즉시 투입됩니다.
  - 범용 엔진과 동일한 CLI 및 환경변수 제어 옵션을 모두 지원합니다:
    - `--kv-ram[=auto|0|1]` / `VX_KV_RAM` (`auto`: 필요 시 하이브리드 VRAM+RAM 자동 활성, `0`: 단일 VRAM 강제, `1`: 경량 핫 VRAM 링 + 하이브리드 강제)
    - `VX_KV_POOL_PAGES` (명시적 VRAM 페이지 수, `0` 지정 시 순수 `[KV-RAM]`)
    - `VX_KV_RAM_PAGES` (명시적 pinned 호스트 RAM 페이지 수)
    - `VX_KV_BUDGET_MB` (명시적 VRAM KV 예산, MiB 단위)
  - 장문 컨텍스트에서 임시 DSA 스코어 테이블(`d_idx_scores`)이 수 GB로 급증하지 않도록 행 슬라이싱(256K `slice=64`, 512K `slice=32`)으로 상한을 `64.0 MiB`로 제한했습니다.
- **동시성 · 투기 롤백 · 원격 PP · 용량 안전성**:
  - `ensure_kv_pages()`와 `release_kv_pages()`를 직렬화하는 `std::mutex kv_pool_mu`, `kv_pool.init()` 이전 `h_bt`/`d_bt` 즉시 등록(예외 시 누수 방지), 로컬·원격 PP 커밋 시 거절된 후보 꼬리 KV 페이지(`ceil(sm.pos / 64)` 초과) 즉시 반환, 원격 PP 활성 시 `EngineInfo::has_remote_pp` 기반 스냅샷/라딕스 캐시 차단, `ensure_kv_pages()`의 `end_pos <= cfg.max_context` 엄격 검사, 그리고 할당된 VRAM+RAM 페이지가 명시적 `--ctx` 또는 원격 PP 할당량을 충족하지 못할 때 초기화 단계 즉시 실패 처리를 적용했습니다.

### 1.3 영구 회귀 테스트 및 12-포크 생태계 정렬

- `tests/realworld_hardening_fixture.cpp`에 테스트 스위트 #10(`#83` Gemma 4 MoE FITQ 1.0 라우팅, 정상 Dense FITQ 1.0 바인딩, `Int8Row`/비공유 헤드, SWA 대 글로벌 `k_eq_v` `v_proj` 검증, 비전 바이트 정산)과 #11(`#84` `--kv-ram` CLI/환경변수 파싱 및 하이브리드 KV VRAM 플래너 불변식)을 추가했습니다(**`163/163` 검증 통과**).
- `vx gpu-kcheck --synthetic`에 `PagedHybridKV` F16 및 Int8(`VRAM+RAM`, `idx=VRAM/Hybrid`) 합성 GPU 검증을 추가했습니다(**`max_rel=0.000e+00`, 실패 `0`건**).
- `CMakeLists.txt`, `src/core/version.h`, `scripts/vx_pull.py`, `scripts/export_fork.py`, `.github/workflows/docker-ghcr.yml`, 전체 12개 `fork/profiles/*.cmake`, `tests/test_export_fork.py`를 `1.2.2`로 일괄 동기화했습니다(`12/12` 포크 통과).

---

## 2. 실물 Tesla V100-SXM2-16GB (`sm_70`) 검증 결과

아래 모든 실측 수치는 **`Tesla V100-SXM2-16GB`**(`sm_70`, PCIe Gen3 x16 `PIX`, Linux GCC 13 + CUDA 12.9, `-DVX_WERROR=ON`) 환경에서 단독 `1× V100`과 듀얼 `2× V100 PCIe`(비-NVLink, `TP+EP`) 모두 직접 측정했습니다.

### 2.1 `#83` — `karwin7664/gemma-4-26B-A4B-it-uncensored-FITQ-4.5bpw/model.fitq` (FITQ 1.0)

| 명령 / 모드 | 측정 조건 | 실측 결과 |
| :--- | :--- | :--- |
| `vx inspect model.fitq` | 1× V100 16GB | `12,625`개 텐서, unknown `0`, missing `0`, `15.906 GB`, **경고 `0`건** |
| `vx serve` (`default`) | 1× V100, `--slots 1 --ctx 32768 --mode default --no-relax --opt-in pf_hi` | 로드 `11.68 s`, 전문가 VRAM 상주 **`92.3%`**, TTFT `520.5 ms`, 디코드 **`42.78 tok/s`** |
| `vx serve` (`exact`) | 1× V100, `--slots 1 --ctx 32768 --mode exact` | 디코드 **`14.76 tok/s`** — `default`와 **비트 단위 동일** 그리디 출력 |
| `vx serve` (`100% LRU`) | 1× V100, `VX_G4_RESIDENT_PCT=0`, `--slots 1 --ctx 32768` | 디코드 **`6.79 tok/s`** — `default`·`exact`와 **비트 단위 동일** 그리디 출력 |
| `vx run` | 1× V100, `--gen 32 --ctx 4096` | 전문가 VRAM 상주 **`93.8%`**, **`56.81 tok/s`** (`32 tok` / `0.563 s`) |
| `vx-prefill prefill` (4K) | 1× V100, 4K 프롬프트, Best-of-2 | **`417.8 tok/s`**, 실패 `0`건 |
| `vx serve` (**2× V100 PCIe `TP+EP`**) | 2× V100 `PIX` (`--stages 0,1`, `--slots 1 --ctx 32768`, 공용 호스트 GPU `VX_G4_RESIDENT_PCT=65`) | `default`(`63.3%` 상주, 글로벌 `amax` A8) 및 `exact`(`63.2%`, `kv=f32`): **`2gpu_default == 1gpu_default` 및 `2gpu_default == 2gpu_exact`** (그리디 출력 **100% 비트 동일**) |

### 2.2 `#84` — `VX-NemoChonk-Nano-95B-VTQ-3.4bpw` + Native MTP (`vtq_mod`, 1× 및 2× V100 16GB)

통제 서빙 비교 (`--kv i8 --chunk 4096 --slots 1 --mode default --no-relax --opt-in pf_hi,kv_int8`):

| 구성 · 컨텍스트 · KV 모드 | 전문가 VRAM 상주율 | KV 할당 (랭크당) | ~4K 프롬프트 TTFT | ~10K–11K 프롬프트 TTFT | 디코드 (`tok/s`) | 그리디 / Exact 정합성 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1× V100 · 256K** `--kv-ram=0` (단일 VRAM) | `15.9%` `[6.27 / 39.41 GB]` | 단일 VRAM | `2.251 s` (`3,949 tok`) | `5.77 s` (`9,983 tok`) | `71.8` | 기준선 |
| **1× V100 · 256K** `auto` (**Paged Hybrid**) | **`20.4%`** `[8.04 / 39.41 GB]` (**`+1.77 GB`**) | VRAM `128`페이지(`8,192` tok, `55.6 MiB`) + RAM `3,968`(`1,708.9 MiB`), `d_idx_scores=64.0 MiB` | **`2.228 s`** (`3,949 tok`) | `5.989 s` (`9,983 tok`, RAM 스필) | **`72.05`** | **100% 동일** (두 프롬프트 모두) |
| **1× V100 · 256K** `VX_KV_POOL_PAGES=0` (`[KV-RAM]`) | `20.6%` `[8.11 / 39.41 GB]` | VRAM `0`페이지 + RAM 전용 | `6.376 s` (Hybrid 대비 `2.86×` 저하) | — | — | — |
| **1× V100 · 512K** `auto` (**Paged Hybrid**) | **`20.3%`** `[8.01 / 39.41 GB]` | VRAM `128`(`55.6 MiB`) + RAM `8,064`(`3,472.9 MiB`), `d_idx_scores=64.0 MiB (slice=32)` | `2.344 s` | `6.208 s` | `59.16` (4K) / `70.61` (10K) | **100% 동일** (두 프롬프트 모두) |
| **2× V100 PCIe (`PIX`, `--stages 0,1 --parallel tp_ep`, 공용 GPU `--vram-margin-gb 2.5`) · 256K** `--kv-ram=0` | `0.0%` `[0.00 / 39.41 GB]` | 단일 VRAM (`p2p=pcie`) | `4.292 s` (`4,395 tok`) | `6.984 s` (`11,145 tok`, `4,096` 라딕스 캐시) | `28.56` (4K) / `33.28` (11K) | 2× 기준선 |
| **2× V100 PCIe (`PIX`) · 256K** `auto` (**Paged Hybrid**) | **`8.1%`** `[3.19 / 39.41 GB]` (**`+3.19 GB`**) | VRAM `128`(`55.6 MiB/rank`) + RAM `3,968`(`1,708.9 MiB/rank`), `d_idx_scores=64.0 MiB` | **`4.250 s`** (`4,395 tok`) | `7.080 s` (`11,145 tok`, RAM 스필+라딕스) | **`30.26`** (4K) / **`34.87`** (11K) | 하단 `--mode exact` 검증 |
| **2× V100 PCIe (`PIX`) · 256K** `VX_KV_POOL_PAGES=0` (`[KV-RAM]`) | `8.0%` `[3.17 / 39.41 GB]` | VRAM `0` + RAM `4,096`(`1,764.4 MiB/rank`) | `13.660 s` (Hybrid 대비 `3.21×` 저하) | — | `20.70` | — |
| **2× V100 PCIe (`PIX`) · 512K** `auto` (**Paged Hybrid**) | **`7.1%`** `[2.79 / 39.41 GB]` | VRAM `128`(`55.6 MiB/rank`) + RAM `8,064`(`3,472.9 MiB/rank`), `d_idx_scores=64.0 MiB (slice=32)` | `3.995 s` (`4,395 tok`) | `6.916 s` (`11,145 tok`, 라딕스) | `24.92` (4K) / `29.90` (11K) | 하단 `--mode exact` 검증 |

- **Exact 커널 및 프리픽스 재사용 정합성 (1× 및 2× V100 PCIe)**:
  - 1× V100 실모델 `vx gpu-kcheck "$M5" --device 0 --mode exact`: `bit_diffs=0`, `max_abs_diff=0.0000e+00`, `kl=0.0000e+00` (`auto` Hybrid 및 `--kv-ram=0` 모두).
  - 결정론 `--mode exact`(`kv=f32`, `--ctx 8192 --chunk 1024 --no-drafter`) `p32=2,048` VRAM→RAM 스필 및 DSA `topk=2,048` 경계 + `snapshot_slot`/`restore_slot` 라딕스 프리픽스 재사용 검증:
    - **1× V100**: 신규(3,949토큰)·프리픽스 재사용(3,955토큰) 모두 `exact_p32 == exact_vram0` (**True**) 및 `exact_p0 == exact_vram0` (**True**).
    - **2× V100 PCIe (`PIX`, `--stages 0,1 --parallel tp_ep`)**: 신규(4,395토큰) 및 4,096토큰 라딕스 재사용 모두 `exact_2gpu_p32 == exact_2gpu_vram0` (**True**).

---

## 3. 검증된 빌드 · 감사 · Codex 리뷰 게이트 매트릭스

| 검증 대상 | 하드웨어 / 툴체인 | 검증 결과 |
| :--- | :--- | :--- |
| **Codex 머지 게이트 리뷰 (`gpt-6.3-astra`, read-only)** | 3라운드 상한 (`R1 max` `0d70c89`: P1 9건 → `ad3a25e`; `R2 high` `resume`: P1 3건 → `9bd04c7`; `R3 high` 클린: 스트림 순서 H2D 1건 → `c40ff49`) | **`c40ff49` 기준 전 항목 해소 (`P0=0 · P1=0`)** |
| **Linux GCC 13 Host (`-DVX_CUDA=OFF -DVX_WERROR=ON`)** | `epyc-server` GCC 13 | 경고 `0`, **CTest `41/41` PASS**, `vx-realworld-hardening-fixture` **`163/163` PASS**, `test_export_fork.py` **`12/12` 포크 PASS** |
| **E2E 실사용 Lane A (`tests/e2e_realworld/run_ci_mock.sh`)** | `epyc-server` | **`39 passed, 0 failed`** (`36.50 s`) |
| **Linux Multi-Arch CUDA 12.9 (`70-real;75-real;90a-real`, `-DVX_WERROR=ON`)** | `epyc-server` GCC 13 + CUDA 12.9 + V100 `sm_70` | 경고 `0` / 오류 `0` (`c40ff49`), `ldd` 정적 `libcuda.so`/`libcublas` `0`건, `vx-kernel-stack-ratchet` PASS, `vx-audit-ptxas-spills` **`0 B`** PASS, `vx-realworld-hardening-fixture` **`163/163`**, V100 `vx gpu-kcheck --synthetic` **실패 `0`건** |
| **Windows MSVC `/W4 /WX` + CUDA 12.9 (`sm_86`)** | VS 2022 BuildTools | 변경 `.cu`/`.cpp` 오브젝트 전체 컴파일 통과(`0` 오류), Windows 호스트 `vx-realworld-hardening-fixture`·`axd-host-tests` **실패 `0`건** |

---

## 4. 클린룸 및 라이선스 고지

`v1.2.2`의 모든 변경 사항은 독자 구현이며 타 프로젝트 소스코드를 복사하지 않았습니다. 기존 업스트림 라이선스 및 출처 고지는 [LICENSE](../LICENSE)와 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)에 그대로 유지됩니다.
