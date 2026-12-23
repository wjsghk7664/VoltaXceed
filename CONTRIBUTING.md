# Contributing to VoltaXceed

[English](#english) · [한국어](#한국어)

---

<a id="english"></a>

## English

Welcome! **VoltaXceed** is a dedicated 3-tier (`VRAM <-> RAM <-> SSD`) inference engine for **NVIDIA Volta (`sm_70`)** on **Linux `x86_64` + CUDA 12.8/12.9**.

- **Target GPUs**: Tesla V100-SXM2 16/32 GB, Tesla V100-PCIe 16/32 GB, and Titan V 12 GB.
- **Supported Models**:
  - **`qwen4exp`-family MoE**: **Qwen3.8-Flash-Next** and **Qwen4-35B-A3B**.
  - **Mistral 5 (`mistral5`) hybrid MoE**: **NemoChonk-Nano-95B-A7B-Preview** (dedicated 6-TU engine in `src/mistral5/`).
- **Quantization Coverage (all 44 formats)**:
  - `1.5–3 bpw` (`IQ1_S`/`VTQ_T2`/`FITQ_T2`/`NL3`) through `4–6 bpw` (`VTQ_T4..T5`/`FITQ_T4..T5`/`IQ4_XS`/`NL4`/`Q5_K`/`Q6_K`), `Q8_0`, and full 16-bit `BF16`/`F16`.

**Key References**:

- 📖 **Architecture & Source Map**: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — complete engine pipeline and source map.
- 📊 **Hardware Profiles**: [profiles/volta/README.md](profiles/volta/README.md) — verified Volta hardware roofline profiles.
- 🧩 **Arch Fork Guide**: [docs/ARCH_FORK_GUIDE.md](docs/ARCH_FORK_GUIDE.md) — `src/arch/volta/` optimization pack layout and verification rules.

---

### 1. Quick Verification on Your Volta (`sm_70`) Machine

Run these four verification steps before submitting changes or when testing a new Volta topology:

- Covered topologies: `1×/2×/3×/4×/5×/8× V100`, NVLink 2.0, Pure-PCIe, strict IOMMU, or Titan V.

#### Step 1: Build Native Volta (`sm_70`) Binary (`CUDA 12.8 / 12.9`)

```bash
cmake -B build-volta -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_WERROR=ON
cmake --build build-volta -j
```

- `cmake/fork_default.cmake` automatically sets `-DCX_ARCH_PACK=volta` and `-DCX_CUDA_ARCH=70-real`.
- On distros with default GCC 15+, pass `-DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_CUDA_HOST_COMPILER=g++-14`.

#### Step 2: Run the CTest Unit & Contract Suite (`11/11`)

```bash
ctest --test-dir build-volta --output-on-failure
```

All 11 core tests must pass with `0` failures:

- **Runtime & Serve**: `vx-close-fixture`, `vx-serve-protocol-fixture`, `vx-plan-fixture`, `vx-gold-verify-input-fixture`.
- **Policy, Lease & Quant**: `vx-loss-policy-fixture`, `vx-p1-lease-bulk-fixture`, `vx-quant-30fmt-fixture`.
- **Spec, Bench & Offline Fetch**: `vx-spec-selftest`, `vx-bench-mock`, `vx-mtp-fetch-offline`, `vx-pull-offline`.

#### Step 3: Run Hardware Probe & Policy Simulator

```bash
./build-volta/vx probe
./build-volta/vx sim
```

- `vx probe` verifies your V100/Titan V VRAM, boosted HBM2 bandwidth, PCIe/NVLink 2.0/PLX links, NUMA topology, IRQ-filtered AVX2 cores, and RAM bandwidth curve.
- `vx sim` verifies all multi-GPU split-planner and budget/policy invariants with `0` violations.

#### Step 4: Verify Volta (`sm_70`) Kernel Accuracy & Microbenchmarks (`vx gpu-kcheck`)

```bash
# qwen4exp:
./build-volta/vx gpu-kcheck <qwen4exp-model.gguf> --device 0 --rows 64 --timing
# mistral5 (3-gate bit-exact parity requires --mode exact or --mode reproducible):
./build-volta/vx gpu-kcheck <mistral5-model.gguf> --device 0 --mode exact
```

- **Kernel Accuracy (vs. CPU FP32/FP64)**: Verifies GPU dequantization, `dense2`/`DN4`/`hc3` experts, and `mma.m8n8k4` Tensor Core GEMV.
- **State & KV Coverage**: Verifies all 7 KV modes (`f16`/`k32`/`f32`/`k16v8`/`i8`/`k8v4`/`q4`), GDN state updates, and router synchronization.
- **Mistral 5 Parity**: `mistral5` runs the 3-gate bit-exact decode/prefill/batch parity suite under `--mode exact` or `--mode reproducible`.
- **Multi-GPU Topologies**: Pass `--stages 0,1,...` for multi-GPU topologies.

---

### 2. Where Volta (`sm_70`) Tuning Lives

- **Volta Architecture Pack (`src/arch/volta/`)**:
  - `hc_tc_volta.cuh` & `l1x_tc2_volta.cuh`: Native `mma.sync.aligned.m8n8k4` FP16 Tensor Core kernels:
    - Hyper-Connections (`Q8S`), F16 Router, `Q8_0` GEMV, and L1X zero-activation-SMEM `Q6_K`/`Q4_K`/`Q5_K` GEMV.
  - `arch_tc2_table.cuh`: Static Volta `sm_70` TC2 winner table (unsharded & TP-4 sharded).
  - `arch_pf_gemm_hook.cuh`: Volta `T64` shared-unpack & dynamic-`NB` MoE prefill Tensor Core kernels:
    - Formats: `IQ2..IQ4`, `Q2_0`/`Q5_0`/`Q6_K`/`Q8_0`, `MXFP4`/`NVFP4`, `BF16`/`F16`, and `NL3`/`NL4`.
- **Core Quantized Expert & Offload Kernels**:
  - `src/kern/vtq_direct.cuh` & `src/kern/vtq_kernels.cuh`: Volta `8×128` Quadpair Direct-`HMMA.884` register-codebook decode/prefill MoE kernels for `VTQ_T2..T5`.
  - `src/kern/dense_expert.cuh`: `DN4` v4 down kernels (incl. `IQ4_NL`, `Q5_0/1`, `Q8_0`, `BF16`, `F16`) and `launch_gu2` across 44 formats.
  - `src/kern/hc3_expert.cuh`: `__dp4a` grouped INT8-activation experts (incl. `FITQ_T2..T5`).
  - `src/offload/cpu_kernels.cpp`: Host NUMA-local AVX2 SIMD MoE offload kernels:
    - Formats: `VTQ_T2..T5`, `FITQ_T2..T5`, `IQ2..IQ4`, `NL3`, `NL4`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `BF16`, `F16`.
- **Multi-GPU Planner (`src/multi/split_plan.cpp`)**:
  - Zero-flag `--stages auto` across `1×..8× V100`.
  - Supports `TP+EP` (NVLink 2.0 & Pure-PCIe Host-L3), headroom-aware `PP`, and `Hybrid` (`PP + NVLink TP+EP`) on mixed 5+ GPU rigs.

---

### 3. Precision & Kernel Verification Rules (`src/kern/registry.cpp`)

Every kernel path is registered with explicit precision provenance (`Precision::Exact`, `Precision::Lossy`, or `Precision::Unverified`):

- **`Precision::Exact`**:
  - Requires mean teacher-forced $\text{KL} \le 0.001$ vs. CPU FP32 reference across multi-domain prompts (`vx run --kl-ref ... --check-invariance`).
  - Requires bitwise batch invariance across $R = 1, 2, 4, 8$.
- **`Precision::Lossy`**:
  - Must pass quality gates and be gated behind `--mode default` or explicit `--opt-in <feature>`.

---

### 4. Pull Request Checklist (Zero-Regression Policy)

- [ ] **Zero Warnings (`-DVX_WERROR=ON`)**: Clean build on Linux `x86_64` + CUDA 12.8/12.9 (`GCC 13–14` or `Clang 17–19`) targeting `sm_70`.
- [ ] **CTest `11/11` Pass**: `ctest --test-dir build-volta --output-on-failure` passes with `0` failures.
- [ ] **Simulator & Kernel Check**: `./build-volta/vx sim` (`0` violations) and `./build-volta/vx gpu-kcheck <model.gguf>` (`0` failures) pass on physical Volta hardware.
- [ ] **Before / After Benchmarks**: Attach `./build-volta/vx probe` output and interleaved `ABAB` timings with ECC/Xid cleanliness confirmation.
- [ ] **Clean Repository Hygiene**: Never commit local model weights, `.vxd` files, build directories, or private host paths/tokens.

---
---

<a id="한국어"></a>

## 한국어

환영합니다! **VoltaXceed**는 **Linux `x86_64` + CUDA 12.8/12.9** 환경의 **NVIDIA Volta(`sm_70`)** 전용 3계층(`VRAM <-> RAM <-> SSD`) 추론 엔진입니다.

- **대상 GPU**: Tesla V100-SXM2 16/32 GB, Tesla V100-PCIe 16/32 GB, Titan V 12 GB.
- **지원 모델**:
  - **`qwen4exp` 계열 MoE**: **Qwen3.8-Flash-Next** · **Qwen4-35B-A3B**.
  - **Mistral 5 (`mistral5`) 하이브리드 MoE**: **NemoChonk-Nano-95B-A7B-Preview** (전용 6-TU `src/mistral5/`).
- **정밀도 포맷 지원 (총 44종)**:
  - `VTQ 1.0`(`VTQ_T2..T5`), `FITQ-128`(`FITQ_T2..T5`), `1.5–3 bpw`(`IQ1_S`/`NL3`)부터 `4–6 bpw`(`IQ4_XS`/`NL4`/`Q5_K`/`Q6_K`), `Q8_0`, 원본 16비트 `BF16`/`F16`.

**주요 참고 문서**:

- 📖 **아키텍처 및 소스 지도**: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — 전체 파이프라인과 소스 지도.
- 📊 **하드웨어 프로파일**: [profiles/volta/README.md](profiles/volta/README.md) — 실측 Volta 루프라인 프로파일.
- 🧩 **아키텍처 포크 가이드**: [docs/ARCH_FORK_GUIDE.md](docs/ARCH_FORK_GUIDE.md) — Volta `src/arch/volta/` 최적화 팩 구조와 검증 규칙.

---

### 1. Volta (`sm_70`) 장비 빠른 검증 4단계

#### 1단계: Volta (`sm_70`) 전용 네이티브 빌드 (`CUDA 12.8 / 12.9`)

```bash
cmake -B build-volta -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_WERROR=ON
cmake --build build-volta -j
```

- `cmake/fork_default.cmake`가 자동으로 `-DCX_ARCH_PACK=volta`, `-DCX_CUDA_ARCH=70-real`을 적용합니다.
- 기본 `g++`가 GCC 15+인 배포판에서는 `-DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_CUDA_HOST_COMPILER=g++-14`를 함께 지정하세요.

#### 2단계: CTest 단위·계약 테스트 (`11/11`)

```bash
ctest --test-dir build-volta --output-on-failure
```

11개 핵심 테스트가 모두 실패 0건으로 통과해야 합니다:

- **런타임·서빙**: `vx-close-fixture`, `vx-serve-protocol-fixture`, `vx-plan-fixture`, `vx-gold-verify-input-fixture`.
- **정책·임대·양자화**: `vx-loss-policy-fixture`, `vx-p1-lease-bulk-fixture`, `vx-quant-30fmt-fixture`.
- **투기·벤치·오프라인 페치**: `vx-spec-selftest`, `vx-bench-mock`, `vx-mtp-fetch-offline`, `vx-pull-offline`.

#### 3단계: 하드웨어 프로브 및 정책 시뮬레이터

```bash
./build-volta/vx probe
./build-volta/vx sim
```

- `vx probe`는 V100/Titan V VRAM, 부스트 HBM2 대역폭, PCIe/NVLink 2.0/PLX 링크, NUMA 토폴로지, IRQ 제외 AVX2 코어, RAM 대역폭 곡선을 검증합니다.
- `vx sim`은 다중 GPU 분할 계획기 및 예산·정책 불변성을 위반 0건으로 검증합니다.

#### 4단계: Volta (`sm_70`) 커널 정확도·마이크로벤치 (`vx gpu-kcheck`)

```bash
# qwen4exp:
./build-volta/vx gpu-kcheck <qwen4exp-model.gguf> --device 0 --rows 64 --timing
# mistral5 (3-게이트 비트일치 검증은 --mode exact 또는 --mode reproducible 필수):
./build-volta/vx gpu-kcheck <mistral5-model.gguf> --device 0 --mode exact
```

- **커널 정확도 (CPU FP32/FP64 대조)**: GPU 역양자화, `dense2`/`DN4`/`hc3` 전문가, `mma.m8n8k4` 텐서 코어 GEMV를 검증합니다.
- **상태·KV 모드**: 7종 KV 모드(`f16`/`k32`/`f32`/`k16v8`/`i8`/`k8v4`/`q4`), GDN 상태 갱신, 라우터 동기화를 검증합니다.
- **Mistral 5 비트일치**: `mistral5` 3-게이트 비트일치 검증은 `--mode exact` 또는 `--mode reproducible`에서 실행됩니다.
- **다중 GPU**: 다중 GPU 환경에서는 `--stages 0,1,...`를 지정합니다.

---

### 2. Volta (`sm_70`) 최적화 코드 위치

- **Volta 아키텍처 팩 (`src/arch/volta/`)**:
  - `hc_tc_volta.cuh`, `l1x_tc2_volta.cuh`: `mma.m8n8k4` 텐서 코어 HC/라우터/L1X GEMV.
  - `arch_tc2_table.cuh`: 정적 TC2 승자표.
  - `arch_pf_gemm_hook.cuh`: Volta `T64`/동적 `NB` MoE 프리필 커널.
- **핵심 전문가·오프로드 커널**:
  - `src/kern/dense_expert.cuh`: `DN4` v4 다운 커널 (`IQ4_NL`, `Q5_0/1`, `Q8_0`, `BF16`, `F16` 포함).
  - `src/kern/hc3_expert.cuh`: `__dp4a` 그룹화 전문가.
  - `src/offload/cpu_kernels.cpp`: Linux AVX2 SIMD 직접 디코더 (`IQ2..IQ4`, `NL3`, `NL4`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `BF16`, `F16`).
- **다중 GPU 계획기 (`src/multi/split_plan.cpp`)**:
  - `1×..8× V100` 무플래그 `--stages auto` (`NVLink 2.0`/`Pure-PCIe Host-L3` `TP+EP`, 비대칭 `PP`, 5장+ 혼합 `Auto-Hybrid`).

---

### 3. 정밀도 및 커널 검증 규칙 (`src/kern/registry.cpp`)

모든 커널 경로는 명시적 정밀도 출처(`Precision::Exact`, `Precision::Lossy`, `Precision::Unverified`)와 함께 등록됩니다:

- **`Precision::Exact`**:
  - 다중 도메인 프롬프트에서 CPU FP32 참조 대비 교사 강제 평균 $\text{KL} \le 0.001$ (`vx run --kl-ref ... --check-invariance`).
  - $R = 1, 2, 4, 8$ 비트 단위 배치 불변성 요구.
- **`Precision::Lossy`**:
  - 품질 관문을 통과해야 하며 `--mode default` 또는 명시적 `--opt-in <feature>` 뒤에서만 활성화됩니다.

---

### 4. PR 제출 체크리스트 (무회귀 원칙)

- [ ] **경고 0건 (`-DVX_WERROR=ON`)**: Linux `x86_64` + CUDA 12.8/12.9 (`GCC 13–14` / `Clang 17–19`) `sm_70` 빌드 경고 0건.
- [ ] **CTest `11/11` 통과** 및 **`vx sim` 위반 0건** / **`vx gpu-kcheck` 실패 0건**.
- [ ] **전후 실측 첨부**: `vx probe` 결과, 교차 `ABAB` 성능 비교 및 `ECC/Xid 0` 확인 결과 첨부.
- [ ] **저장소 위생**: 모델 가중치, `.vxd`, 빌드 디렉터리, 개인 경로·토큰 커밋 금지.
