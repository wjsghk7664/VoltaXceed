# CUDAXceed 멀티-아키텍처 팩 및 허브-앤-스포크 포크 가이드

<p align="center">
  <a href="ARCH_FORK_GUIDE.md">English</a> &nbsp;|&nbsp; <strong>한국어</strong> &nbsp;|&nbsp; <a href="ARCH_FORK_GUIDE.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="ARCH_FORK_GUIDE.ja.md">日本語</a>
</p>

**CUDAXceed v1.0.0**은 모든 NVIDIA GPU 세대(`sm_61` Pascal 포터블 호환 + 네이티브 특화 `Volta sm_70`, `Turing sm_75`, `Ampere sm_80/86`, `Ada sm_89`, `Blackwell sm_100a/120a/121a`)와 모든 LLM/VLM 모델 패밀리(MoE/하이브리드 + 범용 Dense/VLM)를 하나의 업스트림 단일 진실 공급원(SSOT) 코드베이스로 통합합니다.

총 **10개**의 아키텍처 특화 파생 포크가 충돌 없이 경량 상태로 유지됩니다:
- **5개 통합 MoE + Dense 포크**: `VoltaXceed`, `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed`
- **5개 경량 독립 Dense/VLM 포크**: `VoltaXceed-Dense` (`vxd`), `TuringXceed-Dense` (`txd`), `AmpereXceed-Dense` (`axd`), `AdaXceed-Dense` (`adx`), `BlackwellXceed-Dense` (`bxd`)

---

## 1. 2축 빌드 토폴로지 (`CX_ARCH_PACKS` × `CX_MODEL_SCOPE`)

[`cmake/arch_pack.cmake`](../cmake/arch_pack.cmake)는 `CMakeLists.txt`나 코어 `vx::` 네임스페이스를 수정하지 않고 두 직교 축으로 모든 빌드를 파라미터화합니다:

1. **하드웨어 축 (`CX_ARCH_PACKS`)**:
   - **`all`** *(업스트림 기본값)*: 활성 `VX_CUDA_ARCH` / `nvcc` 버전이 지원하는 모든 설치된 팩(`volta`, `turing`, `ampere`, `ada`, `blackwell`, `portable`)을 함께 컴파일합니다:
     - **CUDA 12.8 / 12.9**: Volta `sm_70`과 Turing `sm_75`를 포함한 `sm_61..sm_121a`를 함께 컴파일합니다.
     - **CUDA 13.0+**: `nvcc --list-gpu-code`에 `sm_70`이 없으면 CMake가 `src/arch/volta/*.cu`를 자동 건너뛰고 `sm_75..sm_121a`를 깔끔하게 컴파일합니다.
   - **명시적 목록** (예: `"volta;portable"`, `"turing;portable"`, `"ampere;portable"`, `"ada;ampere;portable"`, `"blackwell;ampere;portable"`): 요청한 팩과 필수 `portable` 폴백만 컴파일합니다.

2. **모델 범위 축 (`CX_MODEL_SCOPE`)**:
   - **`all`** *(업스트림 및 `*Xceed` 기본값)*: MoE/하이브리드(`qwen4exp`, `mistral5`, `gemma4`, `ds41`, `hy4`) + 범용 Dense/VLM(`src/dense/`)을 모두 빌드합니다.
   - **`dense`** *(`*Xceed-Dense` 경량 포크 기본값)*:
     - 빌드 그래프에서 모든 MoE 번역 단위와 MoE 호스트/CUDA 라이브러리를 제외합니다.
     - 소형 `vx` 바이너리와 함께 포크별 호환 별칭(`CX_COMPAT_BIN_ALIAS`를 통한 `vxd`, `txd`, `axd`, `adx`, `bxd`)을 생성합니다.
   - **`moe`**: 범용 Dense(`src/dense/`)를 제외하고 MoE/하이브리드 패밀리만 빌드합니다.

---

## 2. 디렉터리 구조 및 런타임 멀티-팩 디스패치

여러 아키텍처 팩이 **동일한 바이너리**에 함께 링크되며 런타임에 감지된 GPU별 `compute_capability`에 따라 독립 디스패치됩니다(전역 정적 CUDA 캐시 제로, `vx-no-global-cuda-static`으로 CI 강제):

```text
CUDAXceed (업스트림 허브 · 표준 바이너리: vx)
 ├── cmake/arch_pack.cmake             — 멀티-팩 & CX_MODEL_SCOPE 리졸버 + fork/profile.cmake 로더
 ├── scripts/export_fork.py            — 결정론적 10-타깃 SSOT 내보내기 도구 (5 MoE + 5 경량 Dense)
 ├── fork/
 │    ├── profile.cmake                — (선택, 파생 MoE 포크에만 커밋; 업스트림에는 없음)
 │    └── profiles/                    — 10종 레퍼런스 프로필 (-DCX_FORK_PROFILE=<이름>)
 │         ├── voltaxceed.cmake
 │         ├── turingxceed.cmake
 │         ├── amperexceed.cmake
 │         ├── adaxceed.cmake
 │         ├── blackwellxceed.cmake
 │         ├── voltaxceed-dense.cmake
 │         ├── turingxceed-dense.cmake
 │         ├── amperexceed-dense.cmake
 │         ├── adaxceed-dense.cmake
 │         └── blackwellxceed-dense.cmake
 ├── src/arch/
 │    ├── execution_tier.h             — 표준 아키텍처 x 모델 지원 매트릭스 (vx arch-matrix)
 │    ├── arch_hooks.h                 — 멀티-팩 레지스트리 및 런타임 SM 디스패치 규약
 │    ├── arch_registry_dispatch.cpp   — 우선순위별 활성 팩 집계 -> portable 폴백
 │    ├── volta/                       — sm_70 HMMA.884, VTQ 1.0 (64..69), 비대칭 TP+EP (TU별 70-real)
 │    ├── turing/                      — sm_75 TuringQ TQ4 IMMA.8832 (비트-슬라이스 W4A8/W4A4), IMMA.8816, HMMA.1688 (64 KiB SMEM)
 │    ├── ampere/                      — sm_80/86 m16n8k16 & m16n8k32 IMMA, cp.async, FITQ-128 / FITQ 1.0
 │    ├── ada/                         — sm_89 Ada-Dual-8: AdaPair-S8 IMMA, 풀레이트 FP8 E4M3/128, 적응형 L2
 │    ├── blackwell/                   — sm_100a/120a/121a 5세대 NVFP4 (kind::mxf4nvf4), W4A4 / MXFP4 / MXFP8
 │    └── portable/                    — sm_61..sm_121a 전 세대 포터블 호환 보장 CUDA 폴백 팩
 ├── src/dense/                        — 범용 Dense/VLM 엔진 (5개 *-Dense 엔진 통합, vx::dense_fitq1)
 ├── src/ds41/                         — 크로스-OS / 크로스-SM DeepSeek-V4.1 CED MoE + Engram + DSpark 엔진
 └── src/hy4/                          — 크로스-SM Hy4.1-flash 하이브리드 Gated-MLA (DSA+SWA) + LatentMoE + Engram + DFly2.1
```

---

## 3. 결정론적 10-포크 SSOT 내보내기 (`scripts/export_fork.py`)

`scripts/export_fork.py`는 각 포크의 `.git/`, `README*.md`(4개국어), `CHANGELOG.md`, `docs/`, `assets/`를 보존하면서 `CUDAXceed`로부터 10개 특화 저장소를 결정론적으로 동기화합니다:

```bash
# 10개 포크 전체(5 MoE + 5 경량 Dense)를 기존 팬아웃 디렉터리로 동기화
python scripts/export_fork.py --target all --dest-root /path/to/fanout --sync-existing

# 단일 포크 내보내기 (예: TuringXceed 또는 경량 TuringXceed-Dense)
python scripts/export_fork.py --target turingxceed --dest /path/to/fanout/TuringXceed --sync-existing
python scripts/export_fork.py --target turingxceed-dense --dest /path/to/fanout/TuringXceed-Dense --sync-existing
```

- **통합 MoE + Dense 포크** (`voltaxceed`, `turingxceed`, `amperexceed`, `adaxceed`, `blackwellxceed`): 관리 대상 소스·빌드·테스트·스크립트·프로필 트리를 1:1 동기화하고 `fork/profile.cmake` 활성화, `LICENSE` + `THIRD_PARTY_NOTICES.md` 동기화, 포크 슬러그가 반영된 `.github/workflows/ci.yml` 렌더링을 수행합니다.
- **경량 독립 Dense/VLM 포크** (`voltaxceed-dense`, `turingxceed-dense`, `amperexceed-dense`, `adaxceed-dense`, `blackwellxceed-dense`): `src/dense/*` -> `src/*`와 정확한 공용 코어 클로저(~172–177파일, MoE 데드웨이트 0), 독립 `CMakeLists.txt` v1.0.0(`vxd`/`txd`/`axd`/`adx`/`bxd` + `vx` 별칭), `LICENSE` + `THIRD_PARTY_NOTICES.md`, 제로-스필 `ptxas` 감사 게이트, 통합 GitHub Actions CI를 생성합니다.

---

## 4. 무충돌 포크 ↔ 업스트림 머지 워크플로

1. **특화 포크에서의 개발** (예: `VoltaXceed`, `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` 또는 `*-Dense`):
   - 아키텍처 특화 커널 작업은 `src/arch/<pack>/` 내부(Dense/VLM 기능은 `src/dense/`)에서 수행합니다.
   - SM 전용 인라인 PTX는 `#if __CUDA_ARCH__ == ...`(또는 피처 매크로)로 가드하여 멀티-아키텍처 팻 바이너리가 모든 SM에서 오류 없이 어셈블되도록 합니다.

2. **`CUDAXceed` 업스트림 합류 전 필수 검증 게이트**:
   - **호스트 빌드 및 전체 단위 테스트 (`30/30 PASS`, 10개 타깃 전체를 검증하는 `vx-export-fork-selftest` 포함)**:

     ```bash
     cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release \
       -DVX_CUDA=OFF -DVX_WERROR=ON
     cmake --build build-host -j && ctest --test-dir build-host --output-on-failure
     ```

   - **멀티-아키텍처 CUDA 빌드 (`-DVX_WERROR=ON`, Linux 6-arch `70;75;80;86;89;120a` + Windows MSVC `/W4 /WX`)**: 핫 커널 레지스터 스필 0(`audit_ptxas_spills.py`), 정적 SMEM `<= 64 KiB` 상한 준수, `vx gpu-kcheck --synthetic` (`0 failures`), `vx dense kcheck` (`0 failures`).
   - **정격 TDP 실물 벤치마크**:
     - 표준 `sparkDash` (EN) + `sparkDash-KO` 실행(`vx-prefill` 4K/16K/32K + Best-of-3 디코드/투기 `T=0.0` & `T=0.7`).
     - 처리량과 함께 `E[τ]`, 무손실 검증(`--no-relax`), 물리 루프라인 헤드룸(`<2%` 수렴, `CUPTI dropped=0`)을 보고합니다.

3. **지원 매트릭스 승격**:
   - 검증 완료 후 [`src/arch/execution_tier.h`](../src/arch/execution_tier.h)와 4개국어 README(`README.md`, `README.ko.md`, `README.zh-CN.md`, `README.ja.md`)를 업데이트합니다.
   - `(ModelFamily, Architecture)` 셀을 `PortableCompat` (`✅`)에서 `NativeSpecialized` (`⭐`)로 승격하고 `CUDAXceed`에 머지합니다.

---

## 5. 아키텍처별 엔지니어링 노트

- **Volta (`sm_70` — Tesla V100 16/32 GB, Titan V)**:
  - 오프라인 `sm_70` SASS 컴파일을 위해 CUDA 12.8–12.9가 필요합니다.
  - `cp.async`와 `ldmatrix` 없이 1세대 `mma.sync.aligned.m8n8k4` FP16 Tensor Core(`HMMA.884`)와 `VTQ 1.0` (`64..69`) Quadpair 레이아웃을 사용합니다.
- **Turing (`sm_75` — Quadro RTX 6000/8000, Titan RTX, RTX 2080 Ti, Tesla T4)**:
  - `cp.async` 없이 Turing의 SM당 최대 `64 KiB` 공유 메모리 한계를 엄격히 준수합니다(`64 KiB` 초과 정적 SMEM 커널 0개).
  - Turing 전용 서브-바이트 Tensor Core ISA를 활용합니다: `mma.sync.aligned.m8n8k32.row.col.s32.s4.{s4,u4}.s32` (`IMMA.8832`) 기반 **TuringQ (`TQ4`)** 비트-슬라이스 `W4A8`/`W4A4`와 `IMMA.8816` (`INT8`), `HMMA.1688` (`FP16`) (스필 `0 B`).
- **Ampere (`sm_80` GA100 A100 / CMP 170HX 및 `sm_86` RTX 30 시리즈 / A40 / A6000)**:
  - 감지된 SM 수(`70` / `82` / `108` / `120–128` SMs)에 따라 퍼시스턴트/Split-K 웨이브를 동적으로 산정합니다.
  - `mma.m16n8k16` FP16/BF16, `mma.m16n8k32` INT8(무부호 FITQ 링용 `u8×s8`), `m16n8k64` INT4 TC 프리필, `STAGES=2|3` `cp.async.cg.16B`(`sm_86` `<= 100 KB`, `sm_80` 최대 `164 KB` SMEM)을 활용합니다.
- **Ada Lovelace (`sm_89` — RTX 4060–4090, L40S, RTX 6000 Ada)**:
  - 카드명 하드코딩 제로: SM 수, L2 캐시(`24–96 MB`), 최대 영속 L2 예산, WDDM/TCC 모드, 실시간 `FP8 f32/f16` MMA 사이클 비율(`>= 1.35` -> `F16Block128` 2× 풀레이트 GeForce 경로; `< 1.35` -> `F32Direct` 데이터센터 경로)을 동적으로 측정합니다.
  - `AdaPair-S8` Direct-IMMA(`VTQ` 디코드/소배치)와 3-스테이지 `cp.async` `FP8 E4M3/128` QMMA(`NVFP4` / `MXFP8` / 장문 `VTQ` 프리필) 및 `PRMT + cvt.rn.f16x2.e4m3x2` 하드웨어 E2M1 역양자화를 결합합니다.
- **Blackwell (`sm_100a` B200, `sm_120a` RTX 50 시리즈 / PRO 6000, `sm_121a` DGX Spark ARM64 UMA)**:
  - 5세대 FP4/FP8 Tensor Core PTX(`mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4` / `kind::mxf8f6f4`)를 `__CUDA_ARCH__ >= 1200`(또는 `a` 매크로 동반 `1000`) 하에 가드합니다.
  - 네이티브 `NVFP4`, `MXFP4`, `MXFP8`, `W4A4` 및 ARM64 UMA(`sm_121a`, CUDA 12.9+)를 지원합니다.
- **향후 양자화 로드맵 (`v1.1`)**:
  - 전용 **`FITQ 2.0`** 양자화 포맷 지원은 차기 **`v1.1`** 패치/마이너 릴리즈에서 `CUDAXceed` 및 10개 포크 전체에 도입될 예정입니다.
