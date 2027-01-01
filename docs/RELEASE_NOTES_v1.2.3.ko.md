# CUDAXceed v1.2.3 릴리즈 노트 — 저RAM 환경 부분 PLE 헤드 고정, TP+EP `PleTier` 단일 공유, TP+EP `KvTier::Ram` 분리(`VoltaXceed#73`) 및 커뮤니티 PR(`#40`, `#41`)

<p align="center">
  <a href="RELEASE_NOTES_v1.2.3.md">English</a> &nbsp;|&nbsp; <strong>한국어</strong> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.3.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.3.ja.md">日本語</a>
</p>

**CUDAXceed v1.2.3**은 저RAM 멀티-GPU 호스트(예: `4× V100-16GB` + `31 GiB` 호스트 RAM에서 `28.80 GB` 16-헤드 PLE 테이블을 포함한 120B `VX-P6-Uncensored-VTQ-3.4bpw` 구동) 환경을 위한 **`VoltaXceed #73`** 핵심 개선을 반영하고, 커뮤니티 PR **`CUDAXceed #40`**·**`#41`**을 통합하며 `tests/close_fixture.cpp`의 간헐적 Windows CI 플레이크를 영구 수정한 패치 릴리즈입니다.

---

## 1. 주요 변경 사항

### 1.1 부분 플랫 RAM PLE 헤드 고정 및 콤팩트 플랫 해시 CLOCK 캐시 (`VoltaXceed #73`)

- **공유 부분 PLE RAM 예산 플래너 (`src/tier/ple_budget.h`)**:
  - `vx serve`, `vx run`, `vx-spec` 전 진입점에 `--ple-ram-gb <GB|auto>` (`VX_PLE_RAM_GB`)와 `--ple-pin-heads <auto|trigram|bigram|none|h0,h1,...>` (`VX_PLE_PIN_HEADS`)를 추가했습니다(`src/serve/cli.cpp`, `src/serve/gpu_backend.cpp`, `src/cli/vx_main.cpp`, `src/cli/vx_gpu_cmd.cpp`, `src/spec/vx_spec_gpu.cpp`, `src/core/env_registry.h`, `docs/CLI_AND_ENV.md`).
  - 전체 PLE 테이블보다 작은 부분 호스트 RAM 예산을 **무오버헤드 플랫 고정 헤드 영역**(정렬된 `2 MiB` `O_DIRECT` 순차 일괄 적재, OS 페이지 캐시 오염 0)과 미고정 헤드용 **콤팩트 CLOCK 행 캐시**로 자동 분할합니다.
  - 기본 `auto` 정책은 cold miss가 가장 높고 시간적 재사용성이 낮은 **trigram 헤드를 우선 고정**해 랜덤 SSD 읽기를 원천 제거하고, 재사용성이 높은 bigram 헤드는 콤팩트 CLOCK 캐시로 처리하며 헤드 미만 잔여 예산은 전부 CLOCK 캐시로 환원해 RAM 낭비를 없앴습니다.
- **콤팩트 오픈 어드레싱 플랫 해시 테이블 (`src/tier/ple_tier.{h,cpp}`)**:
  - 90바이트 PLE 행 대비 노드 힙 오버헤드가 크던 `std::unordered_map<int64_t, uint32_t>`를 연속 2의 거듭제곱 선형 탐사 플랫 해시(`ht_key_` + `ht_val_`, Knuth Algorithm R 무-툼스톤 역이동 삭제)로 교체하고, 행 데이터·메타데이터·해시 버킷 전체를 합산하는 `ple_clock_slots_for_budget()` 예산 정산을 적용했습니다.
  - 고정 헤드 행에 대해 100% 락프리 `gather()`/`prefetch()` 패스트 패스(`io_report()`에 `pinned_hits` 별도 표기)를 추가하고, 기본 `--ple-qd`를 `16`에서 `32`로 상향했으며, `--ple-ram-gb` 없이 `--ple-pin-heads none --ple-cache-gb`를 지정할 때 명시적 캐시 상한을 엄격히 보존하도록 수정했습니다.
- **TP+EP 전 랭크 단일 `PleTier` 공유 (`src/gpu/engine.{h,api.cuh,impl.cuh}`, `src/multi/multi_engine.{h,cpp}`, `src/tier/engine_track.cuh`, `src/spec/engine_track.cuh`)**:
  - `Engine::Impl::ple_reader`를 `std::shared_ptr<tier::PleTier>`로 전환해 rank 0의 단일 고정+CLOCK `PleTier`를 TP+EP 피어 랭크가 그대로 공유(`PLE mode=shared(rank0)`)하도록 하여 호스트 RAM 및 SSD IOPS의 `K×` 중복 소비를 제거하고 `SpecEngine::ple_prefetch_all()`도 `PleTier*` 기준으로 중복 호출을 제거했습니다.

### 1.2 TP+EP + `KvTier::Ram` 전문가 VRAM 예산 분리 (`VoltaXceed #73`)

- **랭크당 전문가 VRAM 100% 상주 보존 (`src/multi/split_plan.{h,cpp}`, `src/multi/multi_engine.{h,cpp}`, `src/plan/ledger.cpp`, `src/gpu/engine_impl.cuh`, `src/serve/gpu_backend.cpp`)**:
  - 전체 랭크 합산 핀드 매핑 `KvTier::Ram` 상한을 지정하는 `--kv-ram-gb <GB|auto|0>` (`VX_KV_RAM_GB`, `0`은 비활성)를 추가했습니다.
  - `plan_tp_ep_range()`에서 `KvTier::Ram`과 랭크당 `expert_vram`을 분리해 `--parallel tp_ep`에서 `Auto`(실제 호스트) 또는 명시적 `--kv-ram=1` / `--kv-ram-gb` 사용 시 `--slots >= 3`·`28K–32K` 컨텍스트에서도 전문가 VRAM을 깎지 않고 전 `K`개 랭크에 동일한 락스텝 `(kv_vram_pages, kv_ram_pages)`를 배정하도록 개선했습니다.
  - 직접 로드(`!prepare_pipeline`) TP+EP의 미생성 피어 랭크에 대해서만 `kv_ram_peer_reserve_bytes`를 선차감(Hybrid 준비 경로의 이중 차감 방지)하고, 비대칭 `--gpu-share` 전문가 배분 전에 공통 락스텝 KV VRAM 페이지를 먼저 예약했으며, 단일 GPU 고정 `--ctx` `KvTier::Ram` 부족 시 시작 단계 fail-closed(`kv_ram_overflow_shortfall()`), 명시적 `--ple-pin-heads` 목록의 가용 RAM 검증 및 `stage-plan` `[0, 1e6]` GB 범위 검증, `tp_dense_supported()` `kv_div`와 정합된 `evaluate_startup_budget()` `placement.kv_ram` 합산, `ledger.cpp::evaluate()` `c.kv_ram > 0` 지원, `gpu_backend.cpp::resolve_kv_budget()` 비분할 `kv_pool_pages` 덮어쓰기 차단을 적용했습니다.

### 1.3 메타데이터 허위 경고 제거, 커뮤니티 PR 통합 및 CI 플레이크 수정

- **QSA/GDN 메타데이터 오경고 제거 (`src/model/qwen4exp.cpp`)**:
  - `has_nonzero_cr` 검사를 추가해 `compress_ratios` 배열이 비어 있거나 전부 0인 GGUF(`VX-P6-Uncensored-VTQ-3.4bpw`, `VX-P6-Uncensored-NL4` 등)에서 반복 출력되던 허위 `note: layer N: metadata says GDN, tensors say QSA` 경고를 제거했습니다(실제 0이 아닌 불일치는 계속 경고).
- **커뮤니티 PR 통합 (`wjsghk7664/CUDAXceed`)**:
  - **PR `#40` (`@USSUERNAME`)**: 독립 `hy4` 프리필 벤치마크에서 `--chunk` 반영 (`993efac`).
  - **PR `#41` (`@USSUERNAME`)**: Volta QP HC3 프리픽스 캐시를 VTQ Direct 모드별로 분리 (`4033849`).
- **결정론적 CI 수정 (`tests/close_fixture.cpp`)**:
  - `TypedFaultBackend`에 `ac_no_share.temperature = 0.0f`를 설정해 기본 `temperature=1.0` 환경에서 토큰 1에 확률적으로 EOS가 샘플링되어 `decode()`가 건너뛰어지던 간헐적 `check 1002` 실패를 영구 제거했습니다.

---

## 2. 실물 Tesla V100-SXM2-16GB (`sm_70`) 검증 결과

아래 모든 실측은 **`1× Tesla V100-SXM2-16GB`**(`sm_70`, GPU 0, Linux GCC 13 + CUDA 12.9, `-DVX_WERROR=ON`) 환경에서 **`VX-P6-Uncensored-VTQ-3.4bpw`**(`83.845 GB`, 라우팅 전문가 `49.703 GB`, `/dev/sdc4` SSD `O_DIRECT` 상 28.80 GB 16-헤드 PLE 테이블)로 수행했습니다.

### 2.1 통제 6종 PLE 부분 상주 A/B (`sparkDash` `structured` + `code` + `prose`, 프롬프트당 `256`토큰 생성)

조건: `vx run --device 0 --gen 256 --kv f16 --max-context 1024 --max-requests 4 --expert-vram-gb 8.0 --vram-margin-gb 2.0 --load-threads 8` (`909` 윈도우, `14,608` PLE 행 조회, 전 설정 허위 QSA 경고 `0`건):

| 설정 | PLE RAM (`total_ram`) | 고정 헤드 (`0 SSD`) | CLOCK 캐시 | SSD QD | 총 PLE 히트율 | SSD 직접 읽기 (바이트) | 윈도우당 PLE gather | 프로세스 RSS (`anon` + `file`) | 디코드 (`tok/s`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A. 기준선** (`--ple-cache-gb 2.0 --ple-pin-heads none --ple-qd 16`) | `2.00 GB` | `0/16` | `1,438 MB` (`16.0M`행) | `16` | `31.5%` | `11,440` (`47.90 MB`) | `725.4 µs` (`690.2 µs/read`) | `53.04 GB` (`52.89 + 0.14`) | `13.04` |
| **B. QD=32** (`--ple-cache-gb 2.0 --ple-pin-heads none --ple-qd 32`) | `2.00 GB` | `0/16` | `1,438 MB` (`16.0M`행) | `32` | `36.1%` | `10,744` (`44.97 MB`) | `500.3 µs` (`-31.0%`) | `53.04 GB` (`52.89 + 0.14`) | `17.80` |
| **E. 14 GB 순수 CLOCK** (`--ple-ram-gb 14 --ple-pin-heads none --ple-qd 32`) | `14.00 GB` | `0/16` | `9,701 MB` (`107.8M`행) | `32` | `31.7%` | `11,383` (`47.69 MB`) | `477.3 µs` (`-34.2%`) | `65.04 GB` (`64.89 + 0.14`) | `24.78` |
| **D. 14 GB Bigram 우선** (`--ple-ram-gb 14 --ple-pin-heads bigram --ple-qd 32`) | `14.00 GB` | `6/16` (`10.80 GB`) | `2,155 MB` (`23.9M`행) | `32` | `52.3%` (고정 `37.5%` + CLOCK `14.8%`) | `7,903` (`-30.9%`, `33.11 MB`) | `403.0 µs` (`-44.4%`) | `65.04 GB` (`64.89 + 0.14`) | `25.33` |
| **C. 14 GB Trigram 우선 (`auto` 기본)** (`--ple-ram-gb 14 --ple-pin-heads trigram --ple-qd 32`) | **`14.00 GB`** | **`6/16` (`10.80 GB`)** | **`2,155 MB` (`23.9M`행)** | **`32`** | **`62.0%`** (고정 `37.5%` + CLOCK `24.5%`) | **`6,352`** (`-44.5%`, `26.57 MB`) | **`268.1 µs`** (**`-63.0%` / `2.71×`**) | **`65.04 GB`** (`64.89 + 0.14`) | **`25.53`** |
| **F. 전체 매핑 참조** (`--ple-map`) | `28.80 GB` (OS 페이지 캐시) | 매핑 | `0 MB` | — | 페이지 캐시 | — | 매핑 | `79.83 GB` (`50.89 + 28.93`) | `23.74` |

- 동일한 `14.00 GB` PLE RAM 예산(`RSS 65.04 GB`, `2.00 GB` 대비 정확히 `+12.00 GB`)에서 **Trigram 우선 고정(`C`, `auto` 기본값)**은 기준선 `A` 대비 PLE gather 지연을 **`63.0%` (`2.71×`)**, 동일 용량 순수 CLOCK 캐시 `E` 대비 **`43.8%` (`1.78×`)** 단축하고, SSD 직접 읽기를 **`44.5%`** 감축하며, `--ple-map`(`F`) 대비 **`14.79 GB` RSS**를 절감했습니다.

### 2.2 실기 Bit-Exact 재현성, `vx serve` HTTP 및 `vx inspect` 검증

- **100% Bit-Exact Greedy 일치 (`--mode reproducible`)**: `sparkDash` `code_c1.json`(`--device 0 --mode reproducible --gen 16`, `83` 윈도우 / `1,392` PLE 행)에서 `--ple-map`, `--ple-ram-gb 14 --ple-pin-heads trigram`, `--ple-ram-gb 14 --ple-pin-heads bigram`, `--ple-cache-gb 2.0 --ple-pin-heads none` 4종 출력이 **100% 비트 동일**함을 검증했습니다.
- **실기 `vx serve` HTTP 서빙 (1× V100 GPU 0)**: `vx serve --device 0 --storage ssd --no-drafter --slots 3 --ctx 28672 --kv f16 --kv-ram-gb 8 --expert-vram-gb 8.0 --vram-margin-gb 2.0 --ple-direct 1 --ple-ram-gb 14 --ple-pin-heads trigram` 실행 시 `[KV-RAM]`(`12` VRAM 페이지 `18.0 MB` + `756` 핀드 매핑 RAM 페이지 `1,134.0 MB`), `PLE mode=partial-ram`(`6/16` 고정 `10.80 GB` + `2,155 MB` CLOCK = `14.00 GB`, `self-check 64/64`), 허위 QSA 경고 `0`건 및 `HTTP 200`(`17.72 tok/s`) 정상 응답을 확인했습니다.
- **`vx inspect`**: `VX-P6-Uncensored-VTQ-3.4bpw`(`1,224` 텐서, unknown `0`, missing `0`, 허위 QSA 경고 `0`건) 및 `VX-P6-Uncensored-NL4`(허위 QSA 경고 `0`건) 확인.
- **4× V100 TP+EP 검증 범위 안내**: 4× V100-16GB + `31 GiB` 호스트 RAM 환경의 TP+EP 락스텝 `KvTier::Ram` 분리(`ForceOff`, `Auto`, `--kv-ram-gb 12`, `--kv-ram-gb 0.1`)와 rank 0 `PleTier` 공유 로직은 `tests/realworld_hardening_fixture.cpp` 스위트 #12 자동 회귀 테스트로 검증했으며, 본 릴리즈 점검 시점에는 `epyc-server` GPUs 1–5에 타 병행 작업이 점유 중이어서 4-GPU 실기 서빙 측정은 미실행 상태입니다.

---

## 3. 빌드 및 회귀 검증 매트릭스

| 검증 대상 | 하드웨어 / 툴체인 | 검증 결과 |
| :--- | :--- | :--- |
| **Linux GCC 13 Host (`-DVX_CUDA=OFF -DVX_WERROR=ON`)** | `epyc-server` GCC 13 | 경고 `0`, **CTest `41/41` PASS**, `vx-realworld-hardening-fixture` 스위트 #12(**`197/197`** 검증) PASS, `test_export_fork.py` **`12/12` 포크 PASS** |
| **Windows MSVC 19.44 Host (`-DVX_CUDA=OFF -DVX_WERROR=ON`)** | Windows x64 MSVC 19.44 `/W4 /WX` | 경고 `0`, `vx-realworld-hardening-fixture`(**`197/197`** 검증, Windows `NO_BUFFERING`/IOCP `PleTier` 고정 + CLOCK 스트레스), `vx-plan-fixture`, `vx-close-fixture` (`1,803/1,803`) PASS |
| **Volta CUDA 12.9 (`-DVX_CUDA=ON -DVX_WERROR=ON -DCMAKE_CUDA_ARCHITECTURES=70`)** | `epyc-server` CUDA 12.9 + 1× V100-SXM2-16GB | 클린 빌드(경고 `0`), `vx-realworld-hardening-fixture` (`197/197`), 실물 `VX-P6` 6종 PLE A/B + 4종 `--mode reproducible` bit-exact + 실기 `vx serve` HTTP PASS |
| **3라운드 제한 Codex 리뷰 게이트** | `gpt-6.3-astra` (`read-only`, R1 `max` + R2 `resume` + R3 클린 세션) | R1 7건(`P0=1, P1=6`), R2 잔여 2건, R3 클린 세션 경계 결함 5건 전량 수정 및 스위트 #12 영구 회귀 테스트 반영(`197/197`) |
| **12-포크 버전 동기화** | `scripts/export_fork.py` + `tests/test_export_fork.py` | `CMakeLists.txt`, `src/core/version.h`, `scripts/{vx_pull,export_fork}.py`, `docker-ghcr.yml`, 12개 `fork/profiles/*.cmake` 전체 `1.2.3` 일치 |
