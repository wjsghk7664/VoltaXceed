# AdaXceed Phase 3 — Consumer-Priority MoE Foundation (`sm_89`)

> **English** | **[한국어](MOE_FOUNDATION.ko.md)**

This document defines the **Phase 3 MoE Foundation** implemented in **`AdaXceed` (`sm_89`)** for the **3 consumer-priority MoE models**, strictly following **zero GPU-model-name hardcoding** and **zero duplicate quantization**.

---

## 1. Consumer-Priority MoE Target Scope (3 Models Only)

| Priority | Model Family | Engine Module | Existing Non-Duplicate Format & Drafter | Target Consumer Ada Tiers |
| :---: | :--- | :--- | :--- | :--- |
| **P1** | **`Qwen4-35B-A3B`** | `qwen4exp` (`src/multi/`, `src/prefill/tpep_pf_ops.cu`) | `FITQ-128` (`qwen4-2.2/3.4/4.2/5.1bpw`) + `DFlash2` / `DMTP B=16` | **8 GB** (`2.2bpw` VR) · **12–16 GB** (`3.4/4.2bpw` VR) · **24 GB RTX 4090** (Full-VRAM `4.2bpw`) · **2× 24 GB** (`TP-2 5.1bpw`) |
| **P2** | **`Qwen3.8-Flash-Next 125.7B`** | `qwen4exp` (`src/multi/`, `src/prefill/tpep_pf_ops.cu`) | `FITQ-128` (`flash-3.4/4.2/5.1bpw`) + `DFlash2` / `DMTP B=16` | **16–24 GB + 64 GB RAM** (`3.4bpw` VR Hybrid + AVX2) · **48 GB / 2× 48 GB** (Full-VRAM / `TP-2`) |
| **P3** | **`Mistral 5 Nano 95B`** *(NemoChonk-Nano-95B)* | `mistral5` (`src/mistral5/mistral5_engine.cu`, `mistral5_fitq1.cu`) | Official `FITQ 1.0` (`.fitq`, `4.0bpw`, `43.5 GB`) + `Native MTP` | **12–24 GB + 64 GB RAM** (`S3 VR Hybrid + AVX2`) · **2× 24 GB / 1× 48 GB** (`Full-VRAM / TP+EP`) |

---

## 2. Implemented Foundation Components (Phase 3a — Zero Cloud Cost)

1. **Telemetry-Driven Ada MoE Policy Header (`src/arch/ada/ada_moe_policy.h`)**:
   - `plan_moe_l2_persist_budget()`: Computes thrash-free L2 persistence windows for MoE prefill and decode activation buffers across `24 MB..96 MB` Ada L2 caches (`50%` Windows WDDM / `70%` Linux-TCC; rejects oversized working sets).
   - `plan_m5_moe_splits()`: Dynamically computes grouped MoE `128×128` / `128×64` IMMA split factors (`1..4`) from live `sm_count` (replacing fixed Ampere SM assumptions so `24/34/66/80/128/142`-SM Ada GPUs all achieve high wave occupancy).
   - `plan_qwen4_moe_persistent_ctas()`: Dynamically sizes persistent grouped FITQ-128 IMMA CTA grids from live `sm_count` and `optin_smem_bytes`.
   - `plan_moe_fp8_prefill_eligibility()`: Readiness gate for Phase 3b Ada `FP8 E4M3/128` MoE prefill (`F16Block128` 2× GeForce full rate vs `F32Direct` L40S/RTX 6000 Ada, adaptive minimum active tokens per expert, L2-resident strip height).
   - `plan_moe_consumer_recipe()`: Pure VRAM/RAM/WDDM-driven zero-duplication recipe planner mapping all 3 target models directly onto existing HuggingFace checkpoints.
2. **Engine Wiring (`src/mistral5/mistral5_fitq1.cu`, `src/prefill/tpep_pf_ops.cu`)**:
   - Wired `AdaL2PersistGuard` and telemetry-driven `plan_m5_moe_splits()` into `Mistral 5` `launch_m5_fitq1_plain8_linear`, `launch_m5_fitq1_moe_up`, and `launch_m5_fitq1_moe_down`.
   - Unified single-query `ada_tel` + `plan_qwen4_moe_persistent_ctas()` + `AdaL2PersistGuard` in `tpep_pf_ops.cu` grouped FITQ-128 IMMA prefill.
3. **MoE Planner Oracle Simulator (`vx sim` in `src/cli/vx_main.cpp`)**:
   - Added 7 representative consumer & workstation Ada (`sm_89`) topologies (`RTX 4070 Super 12GB`, `RTX 4060 Ti 16GB`, `RTX 4070 Ti Super 16GB`, `RTX 4080 Super 16GB`, `RTX 4090 24GB`, `2× RTX 4090 48GB`, `RTX 6000 Ada / L40S 48GB`) continuously verified against the brute-force planner oracle.
4. **Deterministic Host Unit Tests (`tests/ada_policy_fixture.cpp` Suite 6)**:
   - Covers L2 persistence bounds, SM-count split scaling, persistent CTA occupancy, Phase 3b FP8 prefill readiness, zero-duplication consumer recipes across `8/12/16/24/48 GB`, and `NativeSpecialized` routing for `Qwen4Exp` & `Mistral5` on `sm_89`.

---

## 3. Next Phase (Phase 3b — Physical `sm_89` MoE Benchmarking & Kernel Tuning)

When ready to proceed with live `sm_89` silicon testing (e.g., 1× RTX 4090 + 1× RTX 4060 Ti 16GB):
1. **P1 (`Qwen4-35B-A3B`)**: Baseline `FITQ-128` (`4.2bpw` / `3.4bpw`) + `DFlash2`/`DMTP B=16` on `sparkDash (EN + KO)` + `vx-prefill` (`4K/16K/32K`), then evaluate `Ada-Dual-8` `FP8 E4M3/128` expert prefill for dense chunks.
2. **P2 (`Qwen3.8-Flash-Next 125.7B`)**: Verify `3.4bpw` VR Hybrid + AVX2 offload latency and `AdaL2PersistGuard` hit rates on consumer Ada.
3. **P3 (`Mistral 5 Nano 95B`)**: Verify `FITQ 1.0` (`.fitq`) S3 VR Hybrid + `128×128`/`128×64` telemetry splits + `Native MTP` on consumer Ada, then consolidate all Phase 1–3 commits for upstream `CUDAXceed` merge.
