# Changelog

All notable changes to **VoltaXceed** (dedicated NVIDIA Volta `sm_70` inference engine) are documented in this file.

Supported MoE architectures and models:

- **`qwen4exp`**: **Qwen3.8-Flash-Next**, **Qwen4-35B-A3B**
- **`mistral5`**: **NemoChonk-Nano-95B-A7B-Preview**, **NemoChonk-Flash-422B-A24B-Preview**
- **`deepseek_v41`**: **DeepSeek-V4.1-Flash**

---

## [0.4.5] - 2026-12-24

### Mistral 5 General Topology-Adaptive Multi-Stage Hybrid `TP × PP` & 2-Node `40GbE RoCEv2 PP` + Native `mistral5_mtp` (`100%` All-VRAM, Per-Stage CUDA Graphs)

#### English

- **Native `mistral5_mtp` Speculative Decoding, Per-Stage CUDA Graphs & Topology-Adaptive `Remote-Head → Local-NV4-Tail` (`--pp-peer`, `vx m5-pp-worker`)**
  - **Files**: `src/mistral5/{mistral5_remote_aux.h,mistral5_pp_plan.h,mistral5_pp_remote.h,mistral5_pp_client.cpp,mistral5_pp_worker.cu,mistral5_engine.{h,cu},mistral5_engine_impl.cuh,mistral5_engine_{load,decode,spec,collectives}.cu,mistral5_backend.cpp}`, `tests/plan_fixture.cpp`.
  - **Per-Stage Decode/Verify CUDA Graphs & Native `mistral5_mtp` Integration**: Enabled per-stage CUDA Graphs (`graph=pp-stage+mtp`) across both local and remote PP stages, full `mistral5_mtp` speculative warmup/draft/verify/commit over RoCEv2 RDMA (`PpMtpWarmup`, `PpMtpDraftChain`, `PpMtpDraftSampled`, `PpMtpDraftStep`, `PpVerify`, `PpCommit`, `PpFetchLogits`), and Q4S private drafter `lm_head` (`q4h=1`).
  - **Topology-Adaptive Pipeline Direction (`Remote-Head → Local-NV4-Tail`, `VX_M5_PP_REMOTE_HEAD=auto|1|0`)**: Automatically places the terminal stage (`lm_head` `V/4` + 1-Graph fused `mistral5_mtp` `d=3..6` + `Q4S`) on the higher-bandwidth node (`epyc-server` `4× NVLink4` vs `epyc2` `1× V100-32G`) and evaluates natural vs reversed remote stage orders by decode latency (`[S0(N1:TP2host,L0-15) → S1(N1:TP1-32G,L16-25) || S2(N0:TP2p2p,L26-34) → S3(N0:TP4nv,L35-51)]`), piggybacking previous-round head commits onto `PpHeadVerifyReq` (`0`-RTT commit).
  - **Exact MTP Replicated-Byte & Final-Stage Scratch Budgeting**: Split MTP sharded vs replicated bytes in `M5PpPlanParams` (`mtp_replicated_bytes`) and calibrated final-stage Q4S/WY scratch padding (`PASS 76F`), eliminating both `S3` spill cascades (`q4h=0`/`g=0`) and `--draft 0` `d_wy_ws` OOMs.
- **Verification Gates & Live Pure-Stock Benchmarks (`ECC DBE = 0`, Zero Env Overrides, Best-of-3)**:
  - **Gates**: `vx gpu-kcheck --synthetic --device 0` **`0` failure(s)**; `17/17` Linux `CTest` PASS (including `PASS 76A–76F`); Windows MSVC 19.44 `/W4 /WX` clean (`0` warnings, `0` errors) + 4 host fixtures PASS.
  - **1-Node `Nano-95B 4.2bpw` PP+MTP Parity (`epyc-server`, `100%` All-VRAM)**: Pure `PP-4` (`--mode exact`) **`128/128` bit-exact** vs RAW; Hybrid `6× [TP2→NV4]` `code` **`207.79 tok/s`** (`E[τ]=2.48`, `128/128` exact), `struct` **`230.07 tok/s`** (`E[τ]=2.78`, `128/128` exact), `T=0.7` `code` **`257.08 tok/s`** (`E[τ]=3.49`).
  - **2-Server `9× V100` `Flash-422B VTQ-NM` (`--pp-peer`, Zero Env Overrides, `100.0%` All-VRAM, `graph=pp-stage+mtp`, `q4h=1`, Lossless `--no-relax --no-think --no-reuse`)**:
    - **Lossless Parity**: Default `T=0.0` `EN Struct` **`256/256` bit-exact** (`RAW 54.21 → MTP 137.90 tok/s`, **`2.54×`**); `--mode exact` `EN Code` **`64/64` bit-exact**.
    - **`T = 0.0` (`10`-dom avg `88.79 tok/s`, `E[τ]=3.52`)**: `EN Struct` **`137.90`** (`6.51`), `KO Guided` **`114.92`** (`4.24`), `KO Struct` **`105.70`** (`4.44`), `EN Guided` **`98.59`** (`4.04`), `KO Code` **`90.06`** (`3.21`), `EN Code` **`73.88`** (`2.87`), `KO JSON` **`72.49`** (`2.66`), `EN JSON` **`70.13`** (`2.66`), `KO Prose` **`62.76`** (`2.36`), `EN Prose` **`61.47`** (`2.19`).
    - **`T = 0.7` (`10`-dom avg `88.45 tok/s`, `E[τ]=3.53`)**: `EN Struct` **`136.03`** (`6.51`), `KO Struct` **`104.51`** (`4.22`), `KO Guided` **`103.81`** (`4.17`), `KO Code` **`98.29`** (`3.48`), `EN Guided` **`95.15`** (`3.98`), `KO JSON` **`76.93`** (`2.84`), `EN Code` **`75.73`** (`2.90`), `EN JSON` **`70.31`** (`2.62`), `EN Prose` **`65.84`** (`2.42`), `KO Prose` **`57.86`** (`2.21`).
    - **Multi-Slot `C=1/4/8` (`--slots 8 --ctx 4096`, `T=0.0`)**: `structured_c16` **`132.50` / `161.09` (`164.20`) / `196.26` (`214.09` overlap-dec)**; `code_c16` **`60.57` / `105.92` (`116.59`) / `141.58` (`160.92`)**; `prose_c16` **`45.47` / `120.91` (`110.17`) / `156.40` (`163.96` tok/s)**.
    - **Pure Prefill (`4K / 16K / 32K`, `--ctx 32768 --slots 2`, `100.0%` All-VRAM)**: Auto `Remote-Head` **`2,627.1 / 3,252.0 / 3,315.8 tok/s`** (`--decode-check 8` `KL=2.868e-04`, `0` failures); Opt-In `Local-Head` (`VX_M5_PP_REMOTE_HEAD=0`) **`2,872.1 / 3,768.9 / 3,892.7 tok/s`** (`KL=5.491e-05`, `0` failures).

#### 한국어

- **네이티브 `mistral5_mtp` 투기 디코딩 · 스테이지별 CUDA Graph · 토폴로지 적응형 `Remote-Head → Local-NV4-Tail` (`--pp-peer`, `vx m5-pp-worker`)**
  - 로컬·원격 모든 PP 스테이지에 스테이지별 디코드/검증 CUDA Graph(`graph=pp-stage+mtp`), RoCEv2 RDMA 기반 `mistral5_mtp` 투기 웜업·드래프트·검증·커밋 전체 프로토콜, 전용 Q4S 드래프터 `lm_head`(`q4h=1`)를 연동했습니다.
  - 종단 스테이지 대역폭이 더 높은 노드(`epyc-server` `4× NVLink4` vs `epyc2` `1× V100-32G`)에 `lm_head`(`V/4`)와 1-Graph 융합 MTP(`d=3..6`)를 자동 배치하고 디코드 지연 기준으로 원격 스테이지 순서(`[TP2host(L0-15) → TP1-32G(L16-25) || TP2p2p(L26-34) → TP4nv(L35-51)]`)를 자동 선택하며, 이전 라운드 커밋을 `PpHeadVerifyReq`에 피기백(`0`-RTT)합니다(`VX_M5_PP_REMOTE_HEAD=auto|1|0`).
  - `M5PpPlanParams`에 MTP 복제 바이트(`mtp_replicated_bytes`)와 종단 스테이지 Q4S/WY 스크래치 여유를 정확히 반영(`PASS 76F`)해 `S3` 스필 연쇄(`q4h=0`/`g=0`) 및 `--draft 0` `d_wy_ws` OOM을 원천 차단했습니다.
- **검증 게이트 & 순정 실측 (`ECC DBE = 0`, 환경변수 0개, Best-of-3)**:
  - **게이트**: `vx gpu-kcheck --synthetic --device 0` 실패 `0`건, Linux `CTest` `17/17` PASS(`PASS 76A–76F`), Windows MSVC 19.44 `/W4 /WX` 경고/오류 `0`건 + 호스트 픽스처 4종 PASS.
  - **단일 서버 `Nano-95B 4.2bpw` PP+MTP 무손실 대조**: 순수 `PP-4`(`--mode exact`) RAW 대비 `128/128` 비트-정확, 하이브리드 `6× [TP2→NV4]` `code` **`207.79`**(`E[τ]=2.48`), `struct` **`230.07`**(`2.78`, `128/128` 일치), `T=0.7` `code` **`257.08 tok/s`**(`3.49`).
  - **2-서버 `9× V100` `Flash-422B VTQ-NM` (`--pp-peer`, 환경변수 0개, `100.0%` All-VRAM, `graph=pp-stage+mtp`, `q4h=1`, 무손실 `--no-relax --no-think --no-reuse`)**:
    - **무손실 대조**: 기본 `T=0.0` `EN Struct` **`256/256` 비트-정확**(`RAW 54.21 → MTP 137.90 tok/s`, **`2.54×`**), `--mode exact` `EN Code` **`64/64` 비트-정확**.
    - **`T = 0.0` (`10`도메인 평균 `88.79 tok/s`, `E[τ]=3.52`)**: `EN Struct` **`137.90`** (`6.51`), `KO Guided` **`114.92`** (`4.24`), `KO Struct` **`105.70`** (`4.44`), `EN Guided` **`98.59`** (`4.04`), `KO Code` **`90.06`** (`3.21`), `EN Code` **`73.88`** (`2.87`), `KO JSON` **`72.49`** (`2.66`), `EN JSON` **`70.13`** (`2.66`), `KO Prose` **`62.76`** (`2.36`), `EN Prose` **`61.47`** (`2.19`).
    - **`T = 0.7` (`10`도메인 평균 `88.45 tok/s`, `E[τ]=3.53`)**: `EN Struct` **`136.03`** (`6.51`), `KO Struct` **`104.51`** (`4.22`), `KO Guided` **`103.81`** (`4.17`), `KO Code` **`98.29`** (`3.48`), `EN Guided` **`95.15`** (`3.98`), `KO JSON` **`76.93`** (`2.84`), `EN Code` **`75.73`** (`2.90`), `EN JSON` **`70.31`** (`2.62`), `EN Prose` **`65.84`** (`2.42`), `KO Prose` **`57.86`** (`2.21`).
    - **멀티슬롯 `C=1/4/8` (`--slots 8 --ctx 4096`, `T=0.0`)**: `structured_c16` **`132.50` / `161.09` (`164.20`) / `196.26` (`214.09` overlap-dec)**, `code_c16` **`60.57` / `105.92` (`116.59`) / `141.58` (`160.92`)**, `prose_c16` **`45.47` / `120.91` (`110.17`) / `156.40` (`163.96` tok/s)**.
    - **순수 프리필(`4K / 16K / 32K`, `--ctx 32768 --slots 2`, `100.0%` All-VRAM)**: 기본 `Remote-Head` **`2,627.1 / 3,252.0 / 3,315.8 tok/s`**(`--decode-check 8` `KL=2.868e-04`, 실패 `0`건); 선택형 `Local-Head`(`VX_M5_PP_REMOTE_HEAD=0`) **`2,872.1 / 3,768.9 / 3,892.7 tok/s`**(`KL=5.491e-05`, 실패 `0`건).

#### 简体中文

- **原生 `mistral5_mtp` 投机解码 · 分阶段 CUDA Graph · 拓扑自适应 `Remote-Head → Local-NV4-Tail`（`--pp-peer`、`vx m5-pp-worker`）**
  - 在本地与远程所有 PP 阶段启用分阶段解码/验证 CUDA Graph（`graph=pp-stage+mtp`）、基于 RoCEv2 RDMA 的完整 `mistral5_mtp` 预热/草稿/验证/提交协议以及独立 Q4S 草稿 `lm_head`（`q4h=1`）。
  - 自动将终端阶段（`lm_head` `V/4` + 单图融合 MTP `d=3..6`）部署在更高带宽节点（`epyc-server` `4× NVLink4` 对比 `epyc2` `1× V100-32G`），按解码延迟自动择优远程阶段顺序（`[TP2host(L0-15) → TP1-32G(L16-25) || TP2p2p(L26-34) → TP4nv(L35-51)]`），并将上一轮提交捎带至 `PpHeadVerifyReq` 实现 `0`-RTT 提交（`VX_M5_PP_REMOTE_HEAD=auto|1|0`）。
  - 在 `M5PpPlanParams` 中精确区分 MTP 复制字节（`mtp_replicated_bytes`）与终端阶段 Q4S/WY 临时缓冲余量（`PASS 76F`），彻底消除 `S3` 溢出连锁（`q4h=0`/`g=0`）与 `--draft 0` `d_wy_ws` OOM。
- **验证门禁与出厂频率实测（`ECC DBE = 0`、零环境变量、Best-of-3）**：
  - **门禁**：`vx gpu-kcheck --synthetic --device 0` `0` 失败；Linux `CTest` `17/17` 通过（含 `PASS 76A–76F`）；Windows MSVC 19.44 `/W4 /WX` 零警告零错误 + 4 项主机测试全通过。
  - **单机 `Nano-95B 4.2bpw` PP+MTP 一致性**：纯 `PP-4`（`--mode exact`）与 RAW **`128/128` 位精确一致**；混合 `6× [TP2→NV4]` `code` **`207.79`**（`E[τ]=2.48`）、`struct` **`230.07`**（`2.78`，`128/128` 一致）、`T=0.7` `code` **`257.08 tok/s`**（`3.49`）。
  - **双机 `9× V100` `Flash-422B VTQ-NM`（`--pp-peer`、零环境变量、`100.0%` All-VRAM、`graph=pp-stage+mtp`、`q4h=1`、严格无损 `--no-relax --no-think --no-reuse`）**：
    - **无损一致性**：默认 `T=0.0` `EN Struct` **`256/256` 位精确一致**（`RAW 54.21 → MTP 137.90 tok/s`，**`2.54×`**）；`--mode exact` `EN Code` **`64/64` 位精确一致**。
    - **`T = 0.0`（`10` 领域均值 `88.79 tok/s`，`E[τ]=3.52`）**：`EN Struct` **`137.90`**（`6.51`）、`KO Guided` **`114.92`**（`4.24`）、`KO Struct` **`105.70`**（`4.44`）、`EN Guided` **`98.59`**（`4.04`）、`KO Code` **`90.06`**（`3.21`）、`EN Code` **`73.88`**（`2.87`）、`KO JSON` **`72.49`**（`2.66`）、`EN JSON` **`70.13`**（`2.66`）、`KO Prose` **`62.76`**（`2.36`）、`EN Prose` **`61.47`**（`2.19`）。
    - **`T = 0.7`（`10` 领域均值 `88.45 tok/s`，`E[τ]=3.53`）**：`EN Struct` **`136.03`**（`6.51`）、`KO Struct` **`104.51`**（`4.22`）、`KO Guided` **`103.81`**（`4.17`）、`KO Code` **`98.29`**（`3.48`）、`EN Guided` **`95.15`**（`3.98`）、`KO JSON` **`76.93`**（`2.84`）、`EN Code` **`75.73`**（`2.90`）、`EN JSON` **`70.31`**（`2.62`）、`EN Prose` **`65.84`**（`2.42`）、`KO Prose` **`57.86`**（`2.21`）。
    - **多并发 `C=1/4/8`（`--slots 8 --ctx 4096`，`T=0.0`）**：`structured_c16` **`132.50` / `161.09`（`164.20`）/ `196.26`（`214.09` overlap-dec）**、`code_c16` **`60.57` / `105.92`（`116.59`）/ `141.58`（`160.92`）**、`prose_c16` **`45.47` / `120.91`（`110.17`）/ `156.40`（`163.96` tok/s）**。
    - **纯预填充（`4K / 16K / 32K`，`--ctx 32768 --slots 2`，`100.0%` All-VRAM）**：默认 `Remote-Head` **`2,627.1 / 3,252.0 / 3,315.8 tok/s`**（`--decode-check 8` `KL=2.868e-04`，`0` 失败）；可选 `Local-Head`（`VX_M5_PP_REMOTE_HEAD=0`）**`2,872.1 / 3,768.9 / 3,892.7 tok/s`**（`KL=5.491e-05`，`0` 失败）。

#### 日本語

- **ネイティブ `mistral5_mtp` 投機デコード・ステージ別 CUDA Graph・トポロジ適応型 `Remote-Head → Local-NV4-Tail`（`--pp-peer`、`vx m5-pp-worker`）**
  - ローカル・リモート双方の全 PP ステージにステージ別デコード／検証 CUDA Graph（`graph=pp-stage+mtp`）、RoCEv2 RDMA 経由の `mistral5_mtp` ウォームアップ／ドラフト／検証／コミット全プロトコル、専用 Q4S ドラフター `lm_head`（`q4h=1`）を統合しました。
  - 終端ステージ帯域が高いノード（`epyc-server` `4× NVLink4` 対 `epyc2` `1× V100-32G`）へ `lm_head`（`V/4`）と 1-Graph 融合 MTP（`d=3..6`）を自動配置し、デコード遅延最小化によりリモートステージ順（`[TP2host(L0-15) → TP1-32G(L16-25) || TP2p2p(L26-34) → TP4nv(L35-51)]`）を自動選定、前ラウンドのコミットを `PpHeadVerifyReq` にピギーバック（`0`-RTT）します（`VX_M5_PP_REMOTE_HEAD=auto|1|0`）。
  - `M5PpPlanParams` に MTP 複製バイト数（`mtp_replicated_bytes`）と終端ステージ Q4S/WY スクラッチ余裕を正確に計上（`PASS 76F`）し、`S3` スピル連鎖（`q4h=0`/`g=0`）および `--draft 0` 時の `d_wy_ws` OOM を解消しました。
- **検証ゲート & 定格実測（`ECC DBE = 0`、環境変数 0、Best-of-3）**:
  - **ゲート**: `vx gpu-kcheck --synthetic --device 0` 失敗 `0` 件、Linux `CTest` `17/17` PASS（`PASS 76A–76F` 含む）、Windows MSVC 19.44 `/W4 /WX` 警告・エラー `0` 件 + ホストフィクスチャ 4 種 PASS。
  - **単一ノード `Nano-95B 4.2bpw` PP+MTP 一致検証**: 純粋 `PP-4`（`--mode exact`）RAW 比 **`128/128` ビット一致**、ハイブリッド `6× [TP2→NV4]` `code` **`207.79`**（`E[τ]=2.48`）、`struct` **`230.07`**（`2.78`、`128/128` 一致）、`T=0.7` `code` **`257.08 tok/s`**（`3.49`）。
  - **2 ノード `9× V100` `Flash-422B VTQ-NM`（`--pp-peer`、環境変数 0、`100.0%` All-VRAM、`graph=pp-stage+mtp`、`q4h=1`、厳格ロスレス `--no-relax --no-think --no-reuse`）**:
    - **ロスレス一致**: デフォルト `T=0.0` `EN Struct` **`256/256` ビット一致**（`RAW 54.21 → MTP 137.90 tok/s`、**`2.54×`**）、`--mode exact` `EN Code` **`64/64` ビット一致**。
    - **`T = 0.0`（`10` ドメイン平均 `88.79 tok/s`、`E[τ]=3.52`）**: `EN Struct` **`137.90`**（`6.51`）、`KO Guided` **`114.92`**（`4.24`）、`KO Struct` **`105.70`**（`4.44`）、`EN Guided` **`98.59`**（`4.04`）、`KO Code` **`90.06`**（`3.21`）、`EN Code` **`73.88`**（`2.87`）、`KO JSON` **`72.49`**（`2.66`）、`EN JSON` **`70.13`**（`2.66`）、`KO Prose` **`62.76`**（`2.36`）、`EN Prose` **`61.47`**（`2.19`）。
    - **`T = 0.7`（`10` ドメイン平均 `88.45 tok/s`、`E[τ]=3.53`）**: `EN Struct` **`136.03`**（`6.51`）、`KO Struct` **`104.51`**（`4.22`）、`KO Guided` **`103.81`**（`4.17`）、`KO Code` **`98.29`**（`3.48`）、`EN Guided` **`95.15`**（`3.98`）、`KO JSON` **`76.93`**（`2.84`）、`EN Code` **`75.73`**（`2.90`）、`EN JSON` **`70.31`**（`2.62`）、`EN Prose` **`65.84`**（`2.42`）、`KO Prose` **`57.86`**（`2.21`）。
    - **マルチスロット `C=1/4/8`（`--slots 8 --ctx 4096`、`T=0.0`）**: `structured_c16` **`132.50` / `161.09`（`164.20`）/ `196.26`（`214.09` overlap-dec）**、`code_c16` **`60.57` / `105.92`（`116.59`）/ `141.58`（`160.92`）**、`prose_c16` **`45.47` / `120.91`（`110.17`）/ `156.40`（`163.96` tok/s）**。
    - **純粋プリフィル（`4K / 16K / 32K`、`--ctx 32768 --slots 2`、`100.0%` All-VRAM）**: デフォルト `Remote-Head` **`2,627.1 / 3,252.0 / 3,315.8 tok/s`**（`--decode-check 8` `KL=2.868e-04`、失敗 `0` 件）；任意 `Local-Head`（`VX_M5_PP_REMOTE_HEAD=0`）**`2,872.1 / 3,768.9 / 3,892.7 tok/s`**（`KL=5.491e-05`、失敗 `0` 件）。

### Mistral 5 General Topology-Adaptive Multi-Stage Hybrid `TP × PP` & 2-Node `40GbE RoCEv2 PP` (`3,892.7 tok/s` `32K` Prefill on `9× V100`)

- **General Topology-Adaptive Multi-Stage Hybrid `TP × PP` & 2-Node `RoCEv2 PP` Engine (`vx m5-pp-worker`, `--pp-peer`)**
  - **Files**: `src/mistral5/{mistral5_pp_plan.h,mistral5_pp_client.{h,cpp},mistral5_pp_worker.{h,cu},mistral5_vtq.cuh,mistral5_kernels.{cuh,cu},mistral5_wave6_helpers.h,mistral5_engine_impl.cuh,mistral5_engine_{load,decode,moe,collectives}.cu}`, `src/cli/vx_main.cpp`, `src/serve/cli.cpp`, `src/core/env_registry.h`, `tests/plan_fixture.cpp`.
  - **Topology-Adaptive Stage Grouping & Bottleneck-Optimal DP Layer-Cut Planner**: Automatically detects NVLink cliques, PCIe P2P / strict-IOMMU boundaries, and heterogeneous VRAM tiers across 1-node pure `PP-N`, 1-node hybrid `TP × PP`, and 2-node `40GbE/RoCEv2` heterogeneous clusters (e.g., `[TP2-PCIe(0,5) | NVLink4(1,2,3,4) || TP2-host(0,1) | TP1-32G(2)]`). Exact DP solver evaluates safe margin tiers (`>= 64 MiB`) and adopts tighter margins when max-stage bottleneck drops `>= 1.5%`, auto-propagating Linux expert-loader margin so zero env vars are required.
  - **`FusedRelu2F16` VTQ-NM Prefill, Auto-Gated `RES_CUBLAS`, Split RX/TX PP Staging & Large-`ff` `KS=8`**: Added zero-spill FP16-output `FusedRelu2F16` (`EpilogueMode == 2`) to `m5_vtq_prefill_bm64_kernel` and FP16-input `HInF16` to `m5_vtq_nm_hmma_kernel` (`-514 MB/layer` HBM traffic, `-70 MiB/GPU` VRAM at `mb=512`), clamped FP32 S3 fallback via `max_cells_cap_f32`, split PP RX (`s_rank==0`) and TX (`s_rank==sw-1`) double-buffers (`+66..99 MiB/GPU`), auto-gated dense `w_dn_neuron_major` cuBLAS prefill when `R * K_top < E * 48`, and raised GPU-bucketed `K >= 6144` VTQ-NM prefill `ks` to `8` (eliminating 6-SM hot-expert stragglers).
  - **Public CLI & Registry**: Added `vx m5-pp-worker`, `--pp-peer <host:port>`, and 7 public `VX_M5_PP_*` variables (`148` total in `src/core/env_registry.h`), preserving `4+2+3R RemoteAux` (`--remote-aux`) and legacy `1+4 pp_hybrid` 100% intact.
- **Verification Gates & Live Pure-Stock Benchmarks (`ECC DBE = 0`, Zero Env Overrides, Best-of-3)**:
  - **Gates**: `ptxas` audit **`0` new violations** (`0 B` spill, `<= 128` regs); `vx gpu-kcheck --synthetic --device 0` **`0` failure(s)**; `17/17` Linux `CTest` PASS (including `PASS 76A–76D`); Windows MSVC 19.44 `/W4 /WX` clean (`0` warnings, `0` errors).
  - **Single-Node `Nano-95B 4.2bpw` Parity (`epyc-server`, `100%` All-VRAM)**: Pure `PP-4` (`VX_M5_PP=pure`, `4K` **`2,916.7 tok/s`**, `--decode-check 8` `KL = 1.76e-6`); Hybrid `6× [TP2|NV4]` (`VX_M5_PP=1`, `4K` **`3,685.8 tok/s`**, `--decode-check 8` `KL = 5.06e-5`).
  - **2-Server `9× V100` `Flash-422B VTQ-NM` (`--pp-peer`, Zero Env Overrides, Auto `L0-13 / L14-33 || L34-43 / L44-51`, `100.0%` All-VRAM at `--ctx 32768 --slots 2`)**:
    - **Pure Prefill (`4K / 16K / 32K`)**: **`2,872.1`** (`+9.8%` vs `RemoteAux 2,615.5`) / **`3,768.9`** (**`+45.5%`** vs `2,590.1`) / **`3,892.7 tok/s`** (**`+54.1%`** vs `2,525.3`; `cuts=14,34,43` `3,895.4 tok/s`), `next=2599 / 10188 / 3339` exact, `--decode-check 8` **PASS** (`KL = 5.491e-05`, `0` failures).
    - **Multi-Slot `RAW` Decode (`mtp=off`, `--ctx 4096 --slots 8 --reps 4 --max-tokens 128`)**: `structured_c16` `C=1` **`44.93`** / `C=4` **`91.82 / 99.90`** / `C=8` **`136.41 / 157.75 tok/s`**; `code_c16` `C=1` **`44.49`** / `C=4` **`88.35 / 98.45`** / `C=8` **`126.70 / 153.04 tok/s`**.

### Mistral 5 Silicon-Floor Campaign (Waves 1A–3B) — `7,313 tok/s` `Nano-95B` Prefill, `1,353 tok/s` `C=16` 1-Graph & `2,615 tok/s` `Flash-422B` Prefill

- **Prefill Floor (Waves 1A–1C & 3B) — Batched Ragged `StridedBatched` cuBLAS MoE, Sequence-Parallel MoE & Single-RPC RemoteAux**
  - **Files**: `src/mistral5/{mistral5_vtq.cuh,mistral5_kernels.{cuh,cu},mistral5_engine_{moe,decode,load,collectives}.cu,mistral5_remote_aux.cu,mistral5_remote_aux_proto.cpp}`.
  - **Sorted-Bucket & Ragged Banded `StridedBatched` cuBLAS MoE**: Added `launch_m5_moe_vtq_cublas_batched_up_down_f16` with per-expert ragged `M5VtqBatchDesc8::ff[8]` zero-pad support across both Quadpair and `VTQ_NM` (`min_nc=8`, mixed `vtype_up != vtype_dn` enabled), wired into single-server resident prefill, `epyc-server` `exec_vtq_batch` (`4 NVLink + 2 PCIeAux`), and `epyc2` `m5-aux-worker`.
  - **Sequence-Parallel MoE & Single-RPC RemoteAux Default**: Enabled Sequence-Parallel MoE Reduce-Scatter + `R/4` `routed_norm`/`routed_up` (`sp_pf`) across `ep_aux` and `RemoteAux` paths; switched `VX_M5_PREFILL_2SLICE` default to `OFF` (opt-in `=1`) so 2-server `RemoteAux` sends one full-chunk RoCEv2 RPC during Mixer lookahead, halving remote VTQ weight streaming. Replaced proportional-VRAM worker sharding in `plan_m5_worker_gpu_partition` with HBM-bandwidth-balanced water-filling.
- **Decode, MTP & `C=16` 1-Graph Batching Floor (Waves 2 & 2b)**
  - **Files**: `src/mistral5/{mistral5_kernels.{cuh,cu},mistral5_wave6_helpers.h,mistral5_collective_plan.h,mistral5_spec_plan.h,mistral5_engine_impl.cuh,mistral5_engine.{h,cu},mistral5_engine_{load,spec}.cu}`, `src/serve/mistral5_backend.cpp`, `tests/{plan_fixture,wave1b_policy_fixture,serve_protocol_fixture}.cpp`.
  - **Volta `HMMA.884` LM-Head & Multi-Tile `Q8S HMMA` (`R <= 32`)**: Added zero-spill `m5_lm_head_hmma_argmax_stage1_kernel<IS_Q4S, N_TILES, HAS_MASK, COMPUTE_ZSUM>` (`N_TILES ∈ {1,2,4}`, single weight pass, FP16 magic-nibble Q4S unpack, CTA grammar fast-skip; `lm` `-43%` at `C=4`) and extended `m5_gemm_q8s_hmma_kernel` + `launch_m5_linear_split4` + fused LL16/LL8-BF16 RowBar to `R <= 32` (`gdp_p` `-45%` at `C=4`, 100% CUDA-Graph safe).
  - **Flat-Row 32-Slot Verify Pool (`C=16` 1-Graph All-VRAM)**: Converted verify snapshot buffers (`conv_ver_pool`, `qkv_ver_pool`, `S_ver_pool`) and `m5_gdp_conv_commit_all_kernel` from fixed `ci * max_chain_len + t` to compact flat rows (`-176 MB/GPU` = `-704 MB` on `4× V100`), fitting `--slots 16` into `100.0%` All-VRAM with a single 32-row fused CUDA Graph (`kLl8MaxRows = 32`, `B <= 16`).
- **Verification Gates & Live Pure-Stock Benchmarks (`ECC DBE = 0`, Zero Env Overrides, Best-of-3)**:
  - **Gates**: `ptxas` audit **`575` symbols, `0` new violations** (`0 B` spill, `<= 128` regs); `vx gpu-kcheck --synthetic` **`0` failure(s)**; `17/17` Linux `CTest` PASS; Windows MSVC 19.44 `/W4 /WX` clean (`0` warnings, `0` errors).
  - **`Nano-95B 4.2bpw` (`4× V100-16GB NVLink 2.0`, `100%` All-VRAM, Lossless)**: Pure prefill `4K/16K/32K` **`6,464.4 / 6,425.0 / 6,303.1`** (`chunk=2048`, `+27.5%..+42.9%`) and **`7,313.7 / 6,615.8 / 6,837.0 tok/s`** (`chunk=4096`, `+44.3%..+55.0%`, `--decode-check 8` `KL=1.56e-6`); `C=1` `T=0.0` `EN Struct` **`417.94`** (`+62.6%`), `KO Struct` **`403.94`** (`+59.5%`), `KO Code` **`259.91`**; `C=16` 1-Graph **`1,162.05 / 1,353.09`** (`structured_c16`), **`882.06 / 996.91`** (`code_c16`), **`1,026.96 / 1,125.91 tok/s`** (`prose_c16`).
  - **`Nano-95B 4.2bpw` (`6× V100-16GB Hybrid 4+2`, `100%` All-VRAM, Lossless)**: Pure prefill `4K/16K/32K` **`5,850.7 / 5,505.6 / 5,315.9`** (`chunk=2048`) / **`5,950.9 / 5,653.9 / 5,331.0 tok/s`** (`chunk=4096`); `C=1` `T=0.0` `EN Struct` **`428.74`**, `KO Struct` **`413.86`**, `KO Code` **`264.31`**; `C=16` 1-Graph **`1,148.60 / 1,350.41`** (`structured`), **`922.90 / 1,033.20`** (`code`), **`1,024.14 / 1,139.01 tok/s`** (`prose`).
  - **`Flash-422B VTQ-NM` (`9× V100` `4+2+3R`, `100%` 2-Server All-VRAM, Lossless)**: Pure prefill (`chunk=2048`) **`2,615.5` / `2,590.1` / `2,525.3 tok/s`** (`+18.9% / +22.8% / +26.1%`, `--decode-check 8` `KL=4.98e-5`); `C=1` 10-domain avg **`147.69 tok/s`** (`T=0.0`, `EN Struct 220.39`, `KO Guided 196.71`) and **`138.29 tok/s`** (`T=0.7`, all 10 domains); `C=8` **`298.28 / 318.97`** (`structured`), **`245.90 / 262.57`** (`code`), **`285.03 / 294.83 tok/s`** (`prose`).

### Volta `sm_70` Hyper-Absorption (Waves 1–2), OOM Fault Recovery & Topology Advisor

- **Volta `sm_70` Decode/Prefill Hyper-Absorption & Core Hardening**
  - **Files**: `src/gpu/*`, `src/prefill/*`, `src/spec/*`, `src/serve/gpu_backend.cpp`, `src/core/env_registry.h`, `docs/CLI_AND_ENV.md`.
  - **Collectives & Context Parallelism**: Added symmetric `6×FP16+seq` `LL16` (`VX_TP_LL16_F16=1`), adaptive MoE `W2` direct-accumulate (`VX_TP_W2_ACCUM=auto`), opt-in `EpDirectPushLL16` (`VX_TP_DIRECT_PUSH=0`), PTX-formal scalar `u64` `LL8`, and topology-adaptive Decode Context Parallelism (`VX_DECODE_DCP=auto`) across fast P2P/NVLink `world ∈ {2,3,4}`.
  - **Adaptive Speculation, 2D KV Block Table & Vocab Discovery**: Enabled adaptive per-slot `DFlash2` draft window (`VX_ADAPTIVE_DRAFT_K=1`), micro-cohort batch partitioning (`VX_BATCH_COHORT_K=1`), 2D `[max_req][max_pages]` KV block table collapse (`VX_KV_BT_2D=1`), and 3-tier draft-vocab discovery (`draft_dir → model_dir → assets/`).
  - **Opt-In Wave 2 Prefill Accelerators**: Added `VX_PF_FA2_SPARSE`, `VX_PF_MOE_ZEROSYNC`, and `VX_PF_GDN_WY2_CH64` (default `0` on `sm_70` to preserve peak pure prefill; disabled in `exact`/`reproducible`).
  - **OOM Fault Isolation & Eager Fallback**: Prevented recoverable CUDA OOM during serving from permanently latching `backend_faulted_` and added eager-execution fallback when `DFlash2` CUDA Graph capture hits OOM (`e5db12a`).
  - **Public Env Registry & `vx plan` Topology Advisor**: Expanded `vx::kPublicEnvVars` to **141** public `VX_*` variables (100% cross-checked against `docs/CLI_AND_ENV.md`) and integrated the topology-aware parallelism advisor (`#51`: PCIe width/gen, NUMA `NODE` vs `SYS`, NVLink, TP-EP VRAM fit).

### Mistral 5 Flash (`NemoChonk-Flash-422B-A24B-Preview`) Waves 1A–6C-2.3 — Neuron-Major `VTQ_NM` + `NM_QP`, RoCEv2 RDMA & `146.59 tok/s` Lossless Decode

- **Neuron-Major `VTQ_NM` + Zero-Spill `NM_QP` Kernels & Hot/Cold Batched `NM_HMMA` Prefill**
  - **Files**: `src/mistral5/{mistral5_vtq.cuh,mistral5_kernels.{cuh,cu},mistral5_engine_{impl.cuh,load.cu,moe.cu,decode.cu,prefill.cu,spec.cu},mistral5_remote_aux.{h,cu},mistral5_wave6_helpers.h}`, `tools/repack_m5_vtq_nm.py`.
  - **Neuron-Major `VTQ_NM` & `0 B` Extra-VRAM `NM_QP` Swizzle**: Added ReLU² `~50%` zero-skip Neuron-Major `W_dn` with WHT-domain accumulation and offline MXFP4/VTQ repacker (`tools/repack_m5_vtq_nm.py`). Load-time in-place `NM_QP` SoA-per-row swizzle requires `0 B` additional VRAM.
  - **Zero-Spill Volta `sm_70` Kernels**: `ptxas` verified `49/49` kernels with `0 B` local spill (`MAX_REGS=80`, `MEMBAR_SYS=0`). Wave 6C-2.2/6C-2.3 added `device_counted` `ks` scaling (`gy <= 16`, `ks = 56` for `ff = 7168`) for CUDA-Graphed sparse decode and LPT-sorted hot/cold split batched `NM_HMMA` prefill (`s3_vtq_hot` launched first at `ks = 10..16`), plus Volta `HMMA.884` `Q8S` GEMM, 1-Graph `T=0` MTP Fast Path A2, adaptive MTP depth `3..6`, and suffix speculation.
  - **2-Server RoCEv2 RDMA & 3-Tier Rebalancing**: Added zero-copy Linux RoCEv2 `ibverbs` RDMA upgrade with 3-state reconnect (`VX_M5_RDMA=1`), NVLink-first RemoteAux rebalancing (`VX_M5_RA_BALANCE=1`), 52-layer segmented CUDA Graphs (`VX_M5_SEG_GRAPHS=1`), deferred microsecond profiler (`VX_M5_PROFILE=0`), strict-IOMMU worker P2P guard + Zero-P2P GPU FP16 D2H, and `VX_M5_VTQ_CUBLAS_MIN_NC=48`.
  - **Live Pure-Stock `9× Tesla V100` Verification (`4+2+3R`, `100.0%` 2-Server All-VRAM `132.90 GB`, `VTQ-NM-mixed-160g`, `RoCEv2 RDMA`, `ECC DBE = 0`, OOB env=0)**:
    - **Pure Prefill (`vx-prefill --bench 4`, Best-of-3 excl. warmup)**: **`2,200.1 tok/s`** (`4K`, `2.25×` vs initial `978.8`, `next=2599` `4/4` exact) / **`2,109.5 tok/s`** (`16K`, `next=10188` `4/4` exact) / **`2,002.4 tok/s`** (`32K`, `next=3339` `4/4` exact); `4K --decode-check 8` **PASS** (`argmax=2599`, `KL = 1.219e-04`, `0` failures).
    - **17-Domain Lossless Decode (`vx serve --no-relax --no-think --no-reuse`, `256t`, Best-of-3, `17/17 OK`, `0` errors)**:
      - `T = 0.0` (10-domain avg **`146.59 tok/s`**, `1.72×` vs initial `85.07`): `EN Struct` **`216.14`** (`E[τ]=6.35`), `KO Guided JSON` **`192.94`** (`4.47`), `KO Struct` **`174.34`** (`4.49`), `EN Guided JSON` **`170.99`** (`3.96`), `KO Code` **`150.38`** (`3.61`), `EN Code` **`125.61`** (`2.86`), `KO Free JSON` **`118.95`** (`2.69`), `EN Free JSON` **`116.29`** (`2.53`), `KO Prose` **`103.42`** (`2.30`), `EN Prose` **`96.81`** (`2.13`).
      - `T = 0.7` (`seed=42`, 7-domain avg **`139.60 tok/s`**; grand 17-domain avg **`143.71 tok/s`**, `+3.6%` over Row-Major Wave 6C-1 `138.66 tok/s`, beating Wave 6C-1 across all 3 MoE tiers and total step latency at both `R=4.0` and `R=6.0–6.1`): `EN Struct` **`214.91`** (`6.51`), `EN Guided JSON` **`164.93`** (`4.34`), `KO Code` **`139.78`** (`3.51`), `EN Code` **`126.77`** (`2.97`), `EN Free JSON` **`112.60`** (`2.60`), `KO Prose` **`111.26`** (`2.49`), `EN Prose` **`106.95`** (`2.48`).

### DeepSeek-V4.1 (`deepseek_v41`) Waves 6A–6C.2 — 2-Node RoCEv2 PP All-VRAM, Stage CUDA Graphs & `3,894.7 tok/s` `32K` Prefill

- **2-Node RoCEv2 Pipeline-Parallel Worker (`vx ds41-pp-worker`, `--pp-peer`) & Extreme Squeeze**
  - **Files**: `src/ds41/{ds41_engine.{h,cu},ds41_expert_pool.{h,cu},ds41_pp.{h,cu},ds41_remote_aux.{h,cu},ds41_kernels.cu,ds41_plan.h}`, `src/cli/vx_main.cpp`.
  - **All-VRAM 2-Node PP & Kernels**: Added `vx ds41-pp-worker` + `--pp-peer` (`VXDS_FORCE_PP=1`) placing `L00–L23` on the primary `6× V100` node and `L24–L39` + `DSpark` on the remote `3× V100` node (`15,360 / 15,360 = 100%` All-VRAM, `0%` CPU offload), persistent unified VTQ MoE, 3-GPU sharded FP16 `lm_head`, native `Q8P` + strided-batched `wo_a`, `MB=512` micro-batch pipelined prefill, strict-IOMMU P2P guards, `worker_graph=100%` stage CUDA Graphs, and L11 cuBLAS lazy-cubin OOM / stage-graph VRAM floor fixes (`5c07e38`).
  - **Live Pure-Stock `9× Tesla V100` Verification (`VXDS_FORCE_PP=1`, `100%` All-VRAM, `--mode lossless`, `ECC DBE = 0`)**:
    - **Pure Prefill (`vx-prefill --mode lossless --bench 3`, 100% exact `next` `11490 / 40790 / 31783`)**: **`2,204.8 tok/s`** (`4K`, `2.16×` vs Wave G.2 `1,021.9`) / **`3,465.7 tok/s`** (`16K`, `2.55×` vs `1,360.0`) / **`3,894.7 tok/s`** (`32K`, **`2.75×`** vs `1,415.7` — all-time `9× V100` record).
    - **17-Domain Lossless Decode (`vx serve --mode lossless --no-think --no-reuse`, `256t`, Best-of-3, `17/17 PASS`, `0` errors)**:
      - `T = 0.0` (10-domain avg **`123.83 tok/s`**): `KO Free JSON` **`143.61`**, `KO Guided JSON` **`139.41`**, `KO Struct` **`139.25`**, `EN Code` **`138.73`**, `EN Struct` **`135.75`**, `KO Code` **`135.53`**, `EN Free JSON` **`122.80`**, `EN Guided JSON` **`122.31`**, `KO Prose` **`82.33`**, `EN Prose` **`78.57`**.
      - `T = 0.7` (`seed=42`, 7-domain avg **`105.41 tok/s`**): `EN Code` **`122.99`**, `KO Code` **`122.28`**, `EN Guided JSON` **`116.71`**, `EN Struct` **`115.54`**, `EN Free JSON` **`108.90`**, `EN Prose` **`76.66`**, `KO Prose` **`74.82`**.
      - *Note*: For pure decode throughput on `9× V100`, `4+2+3R` RemoteAux (`72.4%` VRAM) remains faster (`143.83 tok/s` `T=0.0` avg), whereas 2-Node RoCEv2 PP (`VXDS_FORCE_PP=1`) achieves `100%` All-VRAM (`0%` CPU offload) and **`2.75×`** higher `32K` pure prefill (`3,894.7 tok/s`).

### 한국어 요약 (Mistral 5 실리콘 하한 캠페인 Wave 1A–3B · Volta `sm_70` 하이퍼 흡수 Wave 1–2 · Mistral 5 Flash 422B `VTQ_NM` Wave 6C-2.3 · DeepSeek-V4.1 2-노드 RoCEv2 PP Wave 6C.2)

- **Mistral 5 실리콘 하한 캠페인 (Wave 1A–3B) — `Nano-95B` 프리필 `7,313 tok/s` · `C=16` 1-Graph `1,353 tok/s` · `Flash-422B` 프리필 `2,615 tok/s`**
  - **프리필 하한 (Wave 1A–1C · 3B)**: 혼합 양자화(`vtype_up != vtype_dn`) 및 ragged `ff_e` 밴드 패딩(`M5VtqBatchDesc8::ff[8]`)을 지원하는 `StridedBatched` cuBLAS MoE(`min_nc=8`)를 단일 서버 상주 경로, `epyc-server` `exec_vtq_batch`(6 GPU), `epyc2` `m5-aux-worker` 전역에 이식했습니다. `ep_aux`/`RemoteAux` 경로에 Sequence-Parallel MoE Reduce-Scatter + `R/4` `routed_norm`/`routed_up`을 활성화하고, `VX_M5_PREFILL_2SLICE` 기본값을 `OFF`(선택형 `=1`)로 전환해 단일 풀-청크 RoCEv2 RPC로 원격 가중치 중복 읽기를 절반으로 줄였으며, `plan_m5_worker_gpu_partition`을 HBM 대역폭 균형 워터필링으로 개선했습니다.
  - **디코드 · MTP · `C=16` 1-Graph 배칭 (Wave 2 · 2b)**: 제로스필 Volta `HMMA.884` LM-Head(`N_TILES ∈ {1,2,4}`, 단일 가중치 패스, FP16 매직 니블 Q4S 언팩, CTA 문법 고속 스킵; `C=4` `lm` `-43%`) 및 다중 타일 `Q8S HMMA` / `split4` / 융합 LL16·LL8-BF16 RowBar `R <= 32` 확장(`C=4` `gdp_p` `-45%`)을 구현했습니다. 검증 스냅샷 풀(`conv/qkv/S_ver_pool`)을 평탄 행 32-슬롯 풀(`-176 MB/GPU`, `4×` 기준 `-704 MB`)로 압축해 `--slots 16`에서도 `100%` All-VRAM 단일 32-행 융합 CUDA Graph(`kLl8MaxRows=32`, `B<=16`)로 동작합니다.
  - **검증 게이트 & 순정 실측 (`ECC DBE = 0`, 환경변수 0개, Best-of-3)**: `ptxas` 감사 `575` 심볼 신규 위반 `0`건(`0 B` 스필), `vx gpu-kcheck --synthetic` 실패 `0`건, Linux `CTest` `17/17` PASS, Windows MSVC 19.44 `/W4 /WX` 경고/오류 `0`건.
    - **`Nano-95B 4.2bpw` (`4× V100` NVLink, 무손실)**: 순수 프리필 `4K/16K/32K` **`6,464.4 / 6,425.0 / 6,303.1`** (`chunk=2048`) · **`7,313.7 / 6,615.8 / 6,837.0 tok/s`** (`chunk=4096`, `+55.0%`), `C=1` `T=0.0` `EN Struct` **`417.94`** (`+62.6%`) / `KO Struct` **`403.94`** / `KO Code` **`259.91`**, `C=16` 1-Graph `structured` **`1,162.05 / 1,353.09`**, `code` **`882.06 / 996.91`**, `prose` **`1,026.96 / 1,125.91 tok/s`**.
    - **`Nano-95B 4.2bpw` (`6× V100` `4+2`, 무손실)**: 순수 프리필 `4K/16K/32K` **`5,850.7 / 5,505.6 / 5,315.9`** (`chunk=2048`) · **`5,950.9 / 5,653.9 / 5,331.0 tok/s`** (`chunk=4096`), `C=1` `T=0.0` `EN Struct` **`428.74`** / `KO Struct` **`413.86`** / `KO Code` **`264.31`**, `C=16` `structured` **`1,148.60 / 1,350.41`**, `code` **`922.90 / 1,033.20`**, `prose` **`1,024.14 / 1,139.01 tok/s`**.
    - **`Flash-422B VTQ-NM` (`9× V100` `4+2+3R`, 100% 2-서버 All-VRAM, 무손실)**: 순수 프리필(`chunk=2048`) **`2,615.5` / `2,590.1` / `2,525.3 tok/s`** (`+18.9% / +22.8% / +26.1%`, `--decode-check 8` `KL=4.98e-5`), `C=1` 10도메인 평균 `T=0.0` **`147.69`** (`EN Struct 220.39`, `KO Guided 196.71`) · `T=0.7` 전 10도메인 평균 **`138.29 tok/s`**, `C=8` `structured` **`298.28 / 318.97`**, `code` **`245.90 / 262.57`**, `prose` **`285.03 / 294.83 tok/s`**.

- **Volta `sm_70` 하이퍼 흡수(Wave 1–2), CUDA OOM 장애 격리 및 토폴로지 어드바이저 통합**
  - **집합 통신 · 컨텍스트 병렬화**: 대칭 `6×FP16+seq` `LL16`(`VX_TP_LL16_F16=1`), 적응형 MoE `W2` 직접 누적(`VX_TP_W2_ACCUM=auto`), 선택형 `EpDirectPushLL16`(`VX_TP_DIRECT_PUSH=0`), PTX 정식 스칼라 `u64` `LL8`, 고속 P2P/NVLink `world ∈ {2,3,4}`용 토폴로지 적응형 디코드 컨텍스트 병렬화(`VX_DECODE_DCP=auto`)를 추가했습니다.
  - **적응형 투기 · 2D KV 블록 테이블 · 3계층 어휘 탐색**: 슬롯별 가변 `DFlash2` 드래프트 창(`VX_ADAPTIVE_DRAFT_K=1`), 이질 배치 마이크로-코호트 분할(`VX_BATCH_COHORT_K=1`), 2D `[max_req][max_pages]` KV 블록 테이블 축약(`VX_KV_BT_2D=1`), 3계층 드래프트 어휘 탐색(`draft_dir → model_dir → assets/`)을 적용했습니다.
  - **선택형 Wave 2 프리필 가속기**: `VX_PF_FA2_SPARSE`, `VX_PF_MOE_ZEROSYNC`, `VX_PF_GDN_WY2_CH64`(기본 `0`, `exact`/`reproducible` 자동 OFF)를 추가했습니다.
  - **OOM 장애 격리 & 공개 환경변수 141종**: 서빙 중 일시적 CUDA OOM이 `backend_faulted_`를 영구 래치하지 않도록 수정하고 `DFlash2` 그래프 캡처 OOM 시 eager 실행 폴백을 추가했습니다(`e5db12a`). `vx::kPublicEnvVars`를 **141종**으로 확장하고 `vx plan` 토폴로지 어드바이저(`#51`)를 병합했습니다.
- **Mistral 5 Flash (`NemoChonk-Flash-422B`) Wave 1A–6C-2.3 — Neuron-Major `VTQ_NM` + 제로스필 `NM_QP` · RoCEv2 RDMA · 순정 `146.59 tok/s`**
  - **커널 · 리패커**: ReLU² `~50%` 제로-스킵 Neuron-Major `W_dn`, WHT 도메인 누적, `0 B` 추가 VRAM 로드 시점 `NM_QP` SoA 스위즐, 오프라인 리패커(`tools/repack_m5_vtq_nm.py`)를 구현했습니다. `ptxas` 전수 감사 **`49/49` 커널 `0 B` 스필**(`MAX_REGS=80`, `MEMBAR_SYS=0`)을 달성했습니다.
  - **디코드 · 프리필 · 2-서버 RDMA**: CUDA Graph `device_counted` `ks` 스케일링(`gy<=16`, `ks=56`), 핫/콜드 분리 배치 `NM_HMMA` 프리필(`s3_vtq_hot` `ks=10..16` 선행 런치), Volta `HMMA.884` `Q8S` GEMM, 1-Graph `T=0` MTP Fast Path A2, 가변 깊이 `3..6` + 서픽스 투기, 3-상태 RoCEv2 RDMA(`VX_M5_RDMA=1`), NVLink 우선 리밸런싱(`VX_M5_RA_BALANCE=1`), 52층 세그먼트 CUDA Graph(`VX_M5_SEG_GRAPHS=1`), 지연 프로파일러(`VX_M5_PROFILE`), 엄격-IOMMU 워커 P2P 가드를 통합했습니다.
  - **순정 `9× Tesla V100` 최종 실측 (`4+2+3R`, `100.0%` 2-서버 All-VRAM `132.90 GB`, `VTQ-NM-mixed-160g`, `RoCEv2 RDMA`, `ECC DBE = 0`, 환경변수 0개)**:
    - **순수 프리필(`vx-prefill --bench 4`, Best-of-3)**: **`2,200.1 tok/s`** (`4K`, 초기 `978.8` 대비 `2.25×`, `next=2599` `4/4` 일치) / **`2,109.5 tok/s`** (`16K`, `next=10188` `4/4` 일치) / **`2,002.4 tok/s`** (`32K`, `next=3339` `4/4` 일치), `4K --decode-check 8` **PASS** (`argmax=2599`, `KL = 1.219e-04`, 실패 `0`건).
    - **17개 도메인 무손실 디코드(`vx serve --no-relax --no-think --no-reuse`, `256t`, Best-of-3, `17/17 OK`, 오류 `0`건)**:
      - `T = 0.0` (10도메인 평균 **`146.59 tok/s`**, 초기 `85.07` 대비 `1.72×`): `EN Struct` **`216.14`** (`E[τ]=6.35`), `KO Guided JSON` **`192.94`** (`4.47`), `KO Struct` **`174.34`** (`4.49`), `EN Guided JSON` **`170.99`** (`3.96`), `KO Code` **`150.38`** (`3.61`), `EN Code` **`125.61`** (`2.86`), `KO Free JSON` **`118.95`** (`2.69`), `EN Free JSON` **`116.29`** (`2.53`), `KO Prose` **`103.42`** (`2.30`), `EN Prose` **`96.81`** (`2.13`).
      - `T = 0.7` (`seed=42`, 7도메인 평균 **`139.60 tok/s`**, 17도메인 총평균 **`143.71 tok/s`** — Row-Major Wave 6C-1 `138.66` 대비 `+3.6%`, `R=4.0`·`R=6.0–6.1` 전 3개 MoE 티어 및 총 스텝 시간 우세): `EN Struct` **`214.91`** (`6.51`), `EN Guided JSON` **`164.93`** (`4.34`), `KO Code` **`139.78`** (`3.51`), `EN Code` **`126.77`** (`2.97`), `EN Free JSON` **`112.60`** (`2.60`), `KO Prose` **`111.26`** (`2.49`), `EN Prose` **`106.95`** (`2.48`).
- **DeepSeek-V4.1 (`deepseek_v41`) Wave 6A–6C.2 — 2-노드 RoCEv2 PP All-VRAM · 스테이지 CUDA Graph · `32K` 프리필 `3,894.7 tok/s`**
  - **2-노드 PP 워커 & 커널**: `vx ds41-pp-worker` + `--pp-peer`(`VXDS_FORCE_PP=1`)로 주 노드(`6× V100`, `L00–L23`)와 원격 노드(`3× V100`, `L24–L39`+`DSpark`)에 **`15,360/15,360 = 100%` All-VRAM**(CPU 오프로드 `0%`)을 달성했습니다. 통합 영속 VTQ MoE, 3-GPU 분할 FP16 `lm_head`, 네이티브 `Q8P` + strided-batched `wo_a`, `MB=512` 마이크로배치 프리필, 엄격-IOMMU P2P 가드, `worker_graph=100%` 스테이지 CUDA Graph, L11 cuBLAS 지연 cubin OOM 및 스테이지 그래프 VRAM 하한 수정(`5c07e38`)을 적용했습니다.
  - **순정 `9× Tesla V100` 최종 실측 (`VXDS_FORCE_PP=1`, `100%` All-VRAM, `--mode lossless`, `ECC DBE = 0`)**:
    - **순수 프리필(`vx-prefill --mode lossless --bench 3`, `next` `11490 / 40790 / 31783` 100% 일치)**: **`2,204.8 tok/s`** (`4K`, Wave G.2 `1,021.9` 대비 `2.16×`) / **`3,465.7 tok/s`** (`16K`, `2.55×`) / **`3,894.7 tok/s`** (`32K`, **`2.75×`** — `9× V100` 역대 최고 기록).
    - **17개 도메인 무손실 디코드(`vx serve --mode lossless --no-think --no-reuse`, `256t`, Best-of-3, `17/17 PASS`, 오류 `0`건)**:
      - `T = 0.0` (10도메인 평균 **`123.83 tok/s`**): `KO Free JSON` **`143.61`**, `KO Guided JSON` **`139.41`**, `KO Struct` **`139.25`**, `EN Code` **`138.73`**, `EN Struct` **`135.75`**, `KO Code` **`135.53`**, `EN Free JSON` **`122.80`**, `EN Guided JSON` **`122.31`**, `KO Prose` **`82.33`**, `EN Prose` **`78.57`**.
      - `T = 0.7` (`seed=42`, 7도메인 평균 **`105.41 tok/s`**): `EN Code` **`122.99`**, `KO Code` **`122.28`**, `EN Guided JSON` **`116.71`**, `EN Struct` **`115.54`**, `EN Free JSON` **`108.90`**, `EN Prose` **`76.66`**, `KO Prose` **`74.82`**.
      - *비고*: `9× V100`에서 순수 디코드 처리량은 `4+2+3R` RemoteAux(`72.4%` VRAM, `T=0.0` 평균 `143.83 tok/s`)가 더 높고, 2-노드 RoCEv2 PP(`VXDS_FORCE_PP=1`)는 `100%` All-VRAM(CPU 오프로드 `0%`)과 **`2.75×`** 빠른 `32K` 순수 프리필(`3,894.7 tok/s`)을 제공합니다.

### DeepSeek-V4.1 (`deepseek_v41`) Volta `sm_70` Engine — Multi-Tier VTQ (`Opt265`), RoCEv2 RDMA RemoteAux, TreeSpark & Wave F/G/G.2

- **Dedicated `deepseek_v41` Volta `sm_70` Engine & Unified Serving Backend**
  - **Files**: `src/ds41/*`, `src/serve/{ds41_backend.{h,cpp},cli.{h,cpp},gpu_backend.cpp}`, `src/cli/{vx_main.cpp,vx_pf_cmd.cpp}`, `assets/deepseek_v41_*.bin`.
  - **Checkpoints & Formats**: Multi-Tier VTQ GGUF v3 (`VTQ_T2..T5`, mixed-tier `Opt265` active `3.156 bpw`), 0-conversion Raw HF Safetensors (`FP4_E2M1_X2` + `FP8_E4M3` + `BF16`), and `.vxds`.
  - **Multi-GPU & RDMA Topologies (`1×–9×` Tesla V100)**: `NVLink 2.0 TP+EP-4` + `Local PCIe EP-Aux` + `40GbE/RoCEv2 RDMA RemoteAux` protocol v2.
  - **RemoteAux Enforcement**: Authoritative primary precision and W2-Q8 enforcement via `vx ds41-aux-worker`.
  - **Speculative Decoding & Caching**: `DSpark-3L` + `TreeSpark` lossless speculative decoding, `Engram` pinned RAM sidecar, and `S3-FIFO` dynamic expert cache.
  - **CLI & Serving Integration**: `vx inspect`, `vx plan` (`--cards`/`--ram`/`--ctx`/`--slots` VRAM & RAM residency planner), `vx serve`, `vx chat`, `vx bench`, and `vx-prefill`.

- **Wave F/G/G.2 Extreme Prefill & `6×`/`9×` Decode Optimizations**
  - **Files**: `src/ds41/{ds41_engine.{h,cu},ds41_expert_pool.{h,cu},ds41_cpu_moe.{h,cpp},ds41_remote_aux.{h,cu}}`.
  - **Decode Cold-Expert & Mixed-Tier CPU Execution**:
    - Disabled PCIe H2D decode cold-expert stealing (`VXDS_DECODE_GPU_COLD=0` default; opt-in via `VXDS_DECODE_GPU_COLD=1`).
    - Lowered balanced waterfill auto-threshold (`0.85 → 0.65`) and added RAM-aware auto `Vtq2Fast40` + `Vtq3Fast` NUMA striping.
    - Added **single-dispatch mixed-tier VTQ CPU execution** (`run_cold_experts_mixed_vtq_cpu_avx2`): unifies `VTQ_T2` + `VTQ_T3` cold experts into one 64-thread pass/layer (0-ULP bit-exact).
  - **`6× V100-16GB` Decode (`4+2`, `Opt265`, `32.1%` VRAM, `--mode lossless --no-think --no-reuse`, Best-of-3)**:
    - 10-domain bilingual avg **`101.51 tok/s`** (`T=0.0`, **`+46.7%`** vs Wave F `69.20 tok/s`, **`2.71×`** vs Wave E `37.47 tok/s`) and **`96.62 tok/s`** (`T=0.7`, peak `129.76 tok/s`).
    - Per-domain (`T=0.0`): `KO Struct` **`137.04`**, `EN Struct` **`132.42`**, `KO JSON Guided` **`110.29`**, `EN Code` **`108.93`**, `EN Prose` **`71.05 tok/s`**.
  - **`9× V100` Decode (`4+2+3R`, `Opt265`, `72.4%` VRAM / `97.2%` hits, `--mode lossless --no-think --no-reuse`, Best-of-3)**:
    - 10-domain bilingual avg **`143.83 tok/s`** (`T=0.0`) and **`140.41 tok/s`** (`T=0.7`, peak `168.95 tok/s`), cutting `cpu_cold` per decode step by `-30.8%` (`9.52 → 6.59 ms`).
    - Per-domain (`T=0.0`): `EN Code` **`173.41`**, `EN Struct` **`170.35`**, `KO Struct` **`170.12`**, `KO Code` **`162.08`**, `KO JSON Free` **`158.42`**, `EN Prose` **`97.33 tok/s`**.
  - **Super-Chunk `M=2048` Prefill (`VXDS_PF_SUPER_CHUNK=2048` Default)**:
    - Added unified `NVLink4` + `LocalAux2` + `RemoteAux3` VRAM headroom reserves and `super_warmed_m_` warm-VRAM gating (zero Call 2+ fallback or OOM across 32K).
    - Added persistent pinned host staging buffers, background `EngramPrefetchPool` prefetch (overlapping `L01`/`L14` Engram with `L00..L13`), and overlapped Phase-1 `x` D2H.
    - Added parallel per-rank `LocalAux` P2P (`aux[0]↔rank 0`, `aux[1]↔rank 1`) overlapped with CPU/RemoteAux, calibrated `dyn_cpu_nt` (`nt <= 256`), and in-place `vec_add_f32_avx2_mt` on `epyc2`.
  - **Pure Prefill Benchmarks (`vx-prefill --mode lossless --bench 3`, 100% exact `next` token parity `11490` / `40790` / `31783`)**:
    - **`9× V100`**: **`1,021.9 tok/s`** (`4K`, `+39.0%`) / **`1,360.0 tok/s`** (`16K`, `+46.4%`) / **`1,415.7 tok/s`** (`32K`, `+47.6%`).
    - **`6× V100-16GB`**: **`933.4 tok/s`** (`4K`, **`2.28×`** vs `408.7`) / **`1,240.3 tok/s`** (`16K`) / **`1,284.9 tok/s`** (`32K`).

- **Host Regression Coverage (`tests/ds41_{cpu_moe,rdma}_fixture.cpp`, `tests/plan_fixture.cpp`, `CMakeLists.txt`)**
  - Added `vx-ds41-cpu-moe-fixture` (0-ULP bit-exact single-dispatch mixed `VTQ_T2+VTQ_T3` and `vec_add_f32_avx2_mt` parity) and `vx-ds41-rdma-fixture`.
  - Verified **`14/14` CTest PASS** across Linux Host Release, ASan+UBSan+LSan, Volta `sm_70` CUDA 12.9, and Windows MSVC `/W4 /WX` under `-DVX_WERROR=ON`.

### 한국어 요약 (`DeepSeek-V4.1` Volta `sm_70` 엔진 · 멀티-티어 VTQ `Opt265` · RoCEv2 RDMA RemoteAux · Wave F/G/G.2 최적화)

- **전용 `deepseek_v41` Volta `sm_70` 추론·서빙 엔진 통합**
  - `NVLink TP+EP-4 + Local PCIe EP-Aux + 40GbE/RoCEv2 RDMA RemoteAux`(`vx ds41-aux-worker`)와 멀티-티어 `VTQ` GGUF v3(`Opt265` 활성 `3.156 bpw`)를 통합했습니다.
  - 무변환 Raw Safetensors·`DSpark-3L`/`TreeSpark`·`S3-FIFO` 동적 캐시·`vx inspect`/`plan`/`serve`/`bench`/`vx-prefill` 통합을 별도 독립 브랜치로 정리했습니다.
- **Wave F/G/G.2 극한 슈퍼청크 프리필(`M=2048`) 및 `6×`/`9×` 무손실 디코드 최적화**
  - `VXDS_DECODE_GPU_COLD=0` 기본화, 균형 워터필 임계(`0.85 → 0.65`) 하향, RAM 여유 인지형 자동 `Vtq2Fast40`/`Vtq3Fast` NUMA 스트라이핑을 적용했습니다.
  - **단일 디스패치 혼합 티어 VTQ(`VTQ_T2+VTQ_T3`) CPU 실행**으로 10개 도메인 한/영 무손실(`--mode lossless --no-think --no-reuse`, Best-of-3) 디코드 평균을 대폭 끌어올렸습니다.
  - **`6× V100` 디코드**: **`101.51 tok/s`** (`T=0.0`, Wave F 대비 `+46.7%`, `KO Struct` `137.04` / `EN Prose` `71.05`) · **`96.62 tok/s`** (`T=0.7`).
  - **`9× V100` 디코드**: **`143.83 tok/s`** (`T=0.0`, `EN Code` `173.41` / `EN Struct` `170.35` / `EN Prose` `97.33`, VRAM 적중률 `97.2%`) · **`140.41 tok/s`** (`T=0.7`).
  - `SC=2048` 기본 활성화·웜 VRAM 게이트·영구 고정 호스트 버퍼·백그라운드 `Engram` 프리페치·병렬 `LocalAux` P2P 오버랩·비용균형 `dyn_cpu_nt`·`epyc2` 멀티스레드 인플레이스 AVX2 합산을 적용했습니다.
  - **무손실 순수 프리필 (`next` 토큰 `11490 / 40790 / 31783` 전 구간 100% 일치)**:
    - **`9× V100`**: **`1,021.9`** (`4K`, `+39.0%`) / **`1,360.0`** (`16K`, `+46.4%`) / **`1,415.7`** (`32K`, `+47.6%`) tok/s.
    - **`6× V100`**: **`933.4`** (`4K`, `2.28×`) / **`1,240.3`** (`16K`) / **`1,284.9`** (`32K`) tok/s.

### Mistral 5 Flash (`NemoChonk-Flash-422B-A24B-Preview`) Per-Expert Ragged `pad128` VTQ, 2-Server 40GbE RemoteAux & Mistral v15 `--no-think` Sync

- **Per-Expert Ragged `pad128` MoE & Non-Uniform `expert_ff` Support**
  - **Files**: `src/model/mistral5.cpp`, `src/serve/cli.cpp`, `src/mistral5/mistral5_engine_{impl.cuh,load.cu,moe.cu,decode.cu,spec.cu}`.
  - **Kernels/CPU**: `src/mistral5/{mistral5_kernels.{cuh,cu},mistral5_vtq.cuh,mistral5_cpu_moe.{h,cpp}}`.
  - Extended `bind_mistral5()` and the Mistral 5 Volta `sm_70` + AVX2/FMA CPU MoE pipeline for non-uniform per-layer `mistral5.expert_feed_forward_length` arrays.
  - Added optional `blk.L.ffn_exp_ff` (`I32[E]`) ragged per-expert FFN widths, skipping completely pruned `ff_e == 0` experts with zero compute/VRAM.
  - Supports `NemoChonk-Flash-422B` (`52` layers: `40` GDP + `12` MQA/DSA, `36` MoE + `4` Dense + `12` None, `H = 5632`, `D_lat = 1536`, `512` routed + `1` shared expert).
  - Enables lossless dead-neuron pruning (`66.316B` zero-contribution params / `16.31%` removed, max error `3.55e-15`).
  - Compresses `NemoChonk-Flash-422B` into a `135.96 GiB` (`3.281 bpw`) VTQ GGUF v3 core plus a `4.70 GiB` MTP sidecar.

- **2-Server 40GbE RemoteAux Expert Co-Processor (`vx m5-aux-worker`)**
  - **Files**: `src/mistral5/mistral5_remote_aux.{h,cu}`, `src/mistral5/mistral5_remote_aux_proto.cpp`, `src/cli/vx_main.cpp`, `src/core/env_registry.h`, `docs/CLI_AND_ENV.md`.
  - Added `vx m5-aux-worker <model.gguf> --listen <ip:port> [--gpus ...] [--vram-reserve-mb 384] [--once]` and `--remote-aux <host:port>`.
  - Registered 4 public env vars (`VX_M5_REMOTE_AUX`, `VX_M5_REMOTE_AUX_FP32`, `VX_M5_REMOTE_AUX_TIMEOUT_MS`, `VX_M5_REMOTE_AUX_SPIN_MS`; 124 total).
  - Distributes overflow routed experts across heterogeneous remote V100 GPUs (e.g., `16+16+32 GB`) over low-latency TCP with Shortcut-MoE Lookahead overlap.
  - Uses FP16 wire transport with automatic FP32 overflow/exact fallback and `>= 1800 s` `ASSIGN` cold-cache timeout protection.
  - Uses global popularity-per-byte 3-tier placement (`all_vram_2server` optimistic pass).
  - **Live `9× Tesla V100` Verification (`6× 16 GB` primary + `2× 16 GB + 1× 32 GB` remote over 40GbE)**:
    - **`100.0% 2-server all-VRAM`** (`132.90 / 132.90 GB`, `0%` S3 CPU offload); `vx-prefill` pure prefill **`978.8` (`4K`) / `957.3` (`16K`) / `920.7` (`32K`) tok/s** (`0` failures).
    - `sparkDash` + `sparkDash-KO` 12-prompt Best-of-3 avg **`85.07 tok/s`** (`en_structured` **`119.52`**, `E[τ] = 4.00`).
    - Other domains: `ko_structured` **`101.97`**, `ko_json_guid` **`100.94`**, `en_json_guid` **`99.81`**, `ko_code` **`90.06 tok/s`**.

- **Mistral v15 `--no-think` `reasoning_effort="none"` Sync & Regression Tests**
  - **Files**: `src/serve/openai.cpp`, `tests/{plan_fixture,serve_protocol_fixture}.cpp`.
  - Synced `--no-think`, `enable_thinking: false`, and Anthropic `thinking: {type: "disabled"}` to `reasoning_effort = "none"` when referenced by the Jinja template.
  - Preserves explicit client-provided `reasoning_effort` values without clobbering.
  - Added host tests: `PASS 67` (Flash-422B ragged binding & bit-exact CPU MoE) and `PASS 68` (RemoteAux loopback RPC, 3-tier placement, `VX_M5_REMOTE_AUX*` parity).
  - Added 17 `VX_M5_*` parser + Mistral v15 `reasoning_effort` tests in `vx-serve-protocol-fixture`.

### 한국어 요약 (`Mistral 5 Flash 422B` Per-Expert Ragged `pad128` VTQ · 2-서버 40GbE RemoteAux · Mistral v15 `--no-think` 동기화)

- **Per-Expert Ragged `pad128` MoE 및 비균일 `expert_ff` 지원**
  - `bind_mistral5()`와 Volta `sm_70` CUDA + AVX2/FMA CPU MoE 전 경로에 레이어별 비균일 `expert_feed_forward_length` 및 선택적 `blk.L.ffn_exp_ff`(`I32[E]`, `ff_e == 0` 완전 스킵) 지원을 추가했습니다.
  - 무손실 죽은 뉴런 가지치기(`66.316B` 파라미터 / `16.31%` 제거, 최대 오차 `3.55e-15`)가 적용된 **NemoChonk-Flash-422B (`135.96 GiB`, `3.281 bpw`)** 실행을 구현했습니다.
- **2-서버 40GbE RemoteAux (`vx m5-aux-worker` + `--remote-aux`)**
  - 이기종 원격 V100(`16+16+32 GB`) 분산 워커와 3계층 배치(`all_vram_2server` 최적화 패스, 기본 여유 `384 MiB`, 콜드 적재 `ASSIGN` 타임아웃 `>= 1800s`, 공개 환경변수 `VX_M5_REMOTE_AUX*` 4종 등록)를 추가했습니다.
  - **`9× V100`** (`6×16GB` + 원격 `2×16GB+1×32GB`, **`100.0% 2-서버 All-VRAM`**, S3 CPU 오프로드 **0%**):
    - `sparkDash`+`sparkDash-KO` 12프롬프트 평균 **`85.07 tok/s`** (최고 **`119.52 tok/s`**, `E[τ] = 4.00`), `vx-prefill` **`978.8` (`4K`) / `957.3` (`16K`) / `920.7` (`32K`) tok/s**.
- **Mistral v15 `--no-think` `reasoning_effort="none"` 동기화 및 회귀 테스트**
  - `reasoning_effort`를 참조하는 Mistral v15 템플릿에서 `--no-think` / `enable_thinking: false`가 `reasoning_effort="none"`으로 정확히 반영되도록 수정했습니다(명시적 클라이언트 `reasoning_effort`는 보존).
  - `PASS 67`/`PASS 68` 및 `vx-serve-protocol-fixture` 17종 `VX_M5_*` 파서 회귀 테스트를 추가했습니다.

---

## [0.4.4] - 2026-12-21

### Default-ON 1-Pass FP16 Tensor-Core S4 Prefill (`pf_hi`), Standard GGUF Routed MoE cuBLAS Acceleration & 120B `w_cache` Fix

- **Default-ON `pf_hi` in `--mode default`**
  - **Files**: `src/gpu/{engine.h,engine_impl.cuh}`, `src/kern/registry.{h,cpp}`, `src/cli/vx_pf_cmd.cpp`, `src/plan/vram_budget.cpp`, `src/serve/{gpu_backend.cpp,cli.cpp}`, `src/prefill/pf_engine.cuh`.
  - Promoted S4 prefill 1-pass FP16 precision (`pf_hi`, `hilo = false`, `KL_mean = 9.87e-3` vs `pf_gdn_gch` `1.23e-2`) from `Lossy::OptIn` to **`Lossy::DefaultOn`**.
  - Enabled in `--mode default` via `resolve_pf_far_env().hi_default_on = true`, removing the `~2,380–2,800 tok/s` 2-pass `HiLo` cap on `4× V100-32GB NVLink` without `--opt-in pf_hi`.
  - Unified all `pf_hi`/`hilo` resolvers (`pf_default_cfg`, `vx-prefill` single-GPU & `--stages`, `vram_budget`, `/v1/status` `backend.lossy`, startup notices) onto `gpu::pf_resolve_hilo(sel)`.
  - Fixed `register_s4_prefill_entries` so `pf_hi_default` applies to all GGML/FITQ/VTQ/F32 formats as well as NL3/NL4.
  - Strict modes (`--mode exact`, `--mode lossless`, `--mode reproducible`, `--check-invariance`, `s3:repro=1`) keep exact 2-pass `HiLo` prefill.
  - Explicit opt-outs (`--disable pf_hi`, `--disable all`, `VX_PF_HILO=1`, `VX_PF_HI=0`, `VX_PF_HI_DEFAULT=0`) also keep 2-pass `HiLo` and reject conflicting `VX_PF_HI=1` / `VX_PF_HILO=0` / `--single`.

- **Standard GGUF Routed MoE cuBLAS Tensor-Core Prefill**
  - **Files**: `src/prefill/{tpep_cublas_policy.h,tpep_cublas.cuh,tpep_pf_ops.{h,cu},pf_engine.cuh}`, `src/gpu/engine_pf_gemm.cu`.
  - Extended 4-stream LPT `cublasGemmBatchedEx` routed MoE prefill (`pipe_gu`, `overlap_dn`, zero-VRAM `pingpong`) beyond `VTQ`/`FITQ` to all row-major standard GGUF formats.
  - Formats: `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `Q5_1`, `Q5_0`, `Q4_1`, `Q4_0`, `IQ4_XS`, `IQ4_NL`, `F16`, `BF16`, `Q2_0`, `Q2_K`, `Q3_K`, `Q8_K`, `IQ2_*`, `IQ3_*`.
  - Also includes `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `MXFP4`, `NVFP4`, and `GGML_NVFP4`.
  - Enables full cuBLAS Tensor-Core MoE prefill for standard `llama.cpp` `120B` quants like `Q5_K+Q5_1` (`90.8 GB`) and `Q6_K+Q8_0` (`114.2 GB`) on `4× V100-32GB NVLink`.
  - Added warp-coalesced multi-expert dequantizers (`Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `Q8_0`, `Q5_1`, `F16`, `BF16` + `deq32<T>`) in `src/gpu/engine_pf_gemm.cu` (sharing i-quant LUTs).
  - Applied `kWScale = 64.0f` / `alpha = 1/64` subnormal protection (`1.0f` for `F16`/`VTQ`/`FITQ`), non-rotated gather & SiLU*Up (`rot_mode = 0`, `K % 32 == 0`), and `pf_cublas_moe_align_ok`.
  - Added `!lane_from_canon` guards so `L4`/`NL3`/`NL4`/`F32` stay on dedicated S4 kernels, while S4 cleanly rejects unsupported TP-sharded `exp_tp` layouts.
  - `vx-prefill --stages` now defaults to EP layout unless `VX_TP_EXPERT_TP=1` is explicitly set.
  - Added `T_Q5_1` and `T_Q4_1` support to dense cuBLAS prefill (`pf_tpep_cublas_fmt_supported`, `pf_try_tpep_cublas_dense`, `pf_try_tpep_cublas_ggml_f16_out`).

- **120B `w_cache` Row Cap Fix & Host Regression Coverage**
  - **Files**: `src/prefill/{tpep_cublas_policy.h,tpep_pf_ops.cu,pf_engine.cuh}`, `tests/{plan_fixture,tpep_cublas_fixture}.cpp`.
  - Raised `kTpCublasWCacheMaxM` (`8192 → 16384`, bounded by `<= 16M` elements / `32 MiB` per matrix, keeping `lm_head` excluded).
  - Lets `Qwen3.8-Flash-Next 120B` `hc_attn.up` / `hc_ffn.up` (`10240 × 320`, 96 matrices) cache in FP16 instead of re-dequantizing every sub-chunk.
  - Added host regression checks for `pf_resolve_hilo` (`PASS 66`) and GGUF cuBLAS MoE (`vx-tpep-cublas-fixture`: eligibility, alignment, `min_row_bytes`, `alpha`, `kTpCublasWCacheMaxM`).

### 한국어 요약 (`v0.4.4` — `--mode default` 1-패스 `pf_hi` 기본 활성화 · 일반 GGUF 라우팅 MoE cuBLAS 가속 · 120B `w_cache` 상한 해제)

- **`--mode default` 1-패스 `pf_hi` 프리필 기본 활성화**
  - **관련 파일**: `src/gpu/engine.h`, `src/kern/registry.{h,cpp}`, `src/cli/vx_pf_cmd.cpp`, `src/plan/vram_budget.cpp`, `src/serve/{gpu_backend.cpp,cli.cpp}`, `src/prefill/pf_engine.cuh`.
  - S4 1-패스 FP16 텐서 코어 프리필(`pf_hi`, `hilo = false`, `KL_mean = 9.87e-3` — 기본 활성 `pf_gdn_gch` `1.23e-2`보다 낮음)을 `--mode default`의 **기본값(`Lossy::DefaultOn`)**으로 전환했습니다.
  - `4× V100-32GB NVLink`에서 별도 `--opt-in pf_hi` 없이도 2-패스 `HiLo` 상한(`~2,380–2,800 tok/s`)을 즉시 해소했습니다.
  - `pf_default_cfg`·`vx-prefill`·`vram_budget`·`/v1/status`(`backend.lossy`)·시작 배너 전 호출부를 `gpu::pf_resolve_hilo(sel)` 단일 소스로 통일했습니다.
  - `--mode exact`/`lossless`/`reproducible`/`--check-invariance` 및 `--disable pf_hi`/`VX_PF_HILO=1`/`VX_PF_HI=0`/`VX_PF_HI_DEFAULT=0` 시 기존 2-패스 정밀 `HiLo` 동작과 충돌 환경변수 거부를 유지합니다.
- **일반 `llama.cpp` GGUF 라우팅 MoE cuBLAS 텐서 코어 가속**
  - **관련 파일**: `src/gpu/engine_pf_gemm.cu`, `src/prefill/{tpep_cublas_policy.h,tpep_cublas.cuh,tpep_pf_ops.{h,cu},pf_engine.cuh}`.
  - 기존 `VTQ`/`FITQ` 전용 4-스트림 LPT `cublasGemmBatchedEx` MoE 파이프라인(`pipe_gu`, `overlap_dn`, `pingpong`)을 표준 row-major GGUF 전 포맷으로 확장했습니다.
  - 지원 포맷: `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`Q5_1`/`Q5_0`/`Q4_1`/`Q4_0`/`IQ4_XS`/`IQ4_NL`/`F16`/`BF16` 등 (`4× V100-32GB`에서 `Q5_K+Q5_1` `90.8 GB`·`Q6_K+Q8_0` `114.2 GB` cuBLAS MoE 프리필).
  - `engine_pf_gemm.cu`에 워프 병합 다중 익스퍼트 디퀀타이저(`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS`/`Q8_0`/`Q5_1`/`F16`/`BF16` + `deq32<T>`, i-quant LUT TU 공유)를 추가했습니다.
  - 비회전 `gather`/`SiLU*Up`(`rot_mode=0`), `pf_cublas_moe_align_ok`, 밀집 cuBLAS `T_Q5_1`/`T_Q4_1` 지원을 추가했습니다.
  - `L4`/`NL3`/`NL4`/`F32`는 전용 S4 커널에 유지되며, 미지원 TP 분할 익스퍼트(`exp_tp`)는 진입 전 명시 거부(`vx-prefill --stages`는 `VX_TP_EXPERT_TP=1` 미지정 시 EP 기본)합니다.
- **120B `w_cache` 행 상한(`8192 → 16384`) 상향 및 회귀 테스트 추가**
  - `kTpCublasWCacheMaxM`을 `16384`로 올려 `120B` `hc_attn.up`/`hc_ffn.up`(`10240 × 320`, 96개 행렬)이 FP16 캐시에 상주하도록 수정했습니다(`lm_head`는 `16M` 원소 상한으로 제외).
  - 호스트 회귀 테스트(`PASS 66` 및 `vx-tpep-cublas-fixture`)를 추가했습니다.

---

## [0.4.3] - 2026-12-21

### 4× Tesla V100-32GB NVLink `VX_PF_TPEP_CUBLAS=1` Prefill Hotfix — Workspace-Reset Fix, Pre-Barrier Prewarm, Fast-Abort Barriers & 64K VRAM Budgeting

- **cuBLAS `cublasSetStream_v2` Workspace-Reset Fix & Thread-Safe API Load**
  - **Files**: `src/prefill/{tpep_cublas.cuh,tpep_pf_ops.cu,tpep_cublas_policy.h}`, `src/mistral5/mistral5_kernels.{cuh,cu}`, `src/spec/dflash2_engine.cuh`.
  - Eliminated silent cuBLAS workspace resets from calling `cublasSetStream_v2` after `cublasSetWorkspace_v2` by deferring stream-0 workspace attachment.
  - Replaced every `set_stream_fn(handle, s)` call across TP+EP prefill (9 dense + FITQ/VTQ MoE sites) and Mistral 5 (`mistral5_kernels.cu`).
  - Uses stream-tracked `pf_tpep_cublas_bind_stream_locked()` / `m5_cublas_bind_stream()`, re-binding stream + workspace ONLY when `!ws_bound || ws_stream != s`.
  - Enforced strict error checks on `set_stream_fn` and `set_ws_fn`, and verified aux-lane `gemm_h[1..3]` stream-before-workspace ordering.
  - Attached a pre-allocated 4 MiB user workspace to `DFlash2Engine` after `set_stream_fn(handle, st)` (freed cleanly in `destroy()`), avoiding lazy internal `cudaMalloc`.
  - Hardened `TpCublasApi::load()` and `M5CublasApi::load()` with `std::mutex` + acquire/release `std::atomic<int> state` against multi-rank data races.
  - Aligned `pf_tpep_cublas_fmt_supported()` with `pf_tpep_cublas_api_ok()`, and relaxed `pf_fitq_cublas_moe_available()` to accept `gemm_batched_ex_fn || gemm_grouped_batched_ex_fn`.

- **Pre-Barrier Resource Prewarm & Zero Mid-Barrier `cudaMalloc`/`cudaFree`/Sync**
  - **Files**: `src/prefill/{pf_engine.cuh,engine_track.cuh,tpep_pf_ops.{h,cu}}`.
  - Added `pf_tpep_cublas_prewarm()` in `Prefiller::Impl::run_begin()`, synced via CPU `coord.host_barrier()` BEFORE any rank launches NVLink spin-barriers.
  - Pre-initializes `g_tpep_split_dev` (`T64->T32` scratch) and `TpCublasDev` (`handle`, `ws`, `w_cache_ev`, bound stream, `w_f16`, `x_hi`/`x_lo`, aux lanes `gemm_h[1..3]`).
  - Pre-initializes `PfFitqCublasMoeDev` (partial-alloc cleanup + `D.op_mu`-locked capacity checks) and a bounded `w_cache` slab pool (`>= 1 GiB` free on `>= 14 GiB` GPUs, `<= 2 GiB` cap).
  - Enforced mid-barrier `no_alloc` guard while `pf_tpep_cublas_is_tpep_active(dev)` is active, forbidding `cublasCreate_v2`, `cudaMalloc`, `cudaFree`, `cudaStreamSynchronize`, and `cudaDeviceSynchronize`.
  - Synced streams before non-active `cudaFree` across prefill & Mistral 5, and replaced `w_cache` cross-stream `cudaStreamSynchronize` with `D.w_cache_ev` + `cudaStreamWaitEvent`.
  - Fixed `pf_tpep_cublas_clear_wcache(dev, dying_stream)` to always clear dangling `w_cache_stream`/`ws_stream`/`last_stream` even when sibling `Prefiller`s stay live.

- **Fast-Abort GPU NVLink Barriers & Clean Error Diagnostics**
  - **Files**: `src/prefill/{pf_engine.cuh,engine_track.cuh,tpep_pf_ops.{h,cu}}`.
  - Added a zero-copy mapped pinned host `abort_flag` (`cudaHostAllocMapped | cudaHostAllocPortable`) on `PfTpEp` wired into `PfTpEpView::abort_flag`.
  - Checked via system-scope acquire loads (`pf_tp_ld_acq_sys32`) at entry and inside spin loops of `pf_tpep_barrier_kernel` and `pf_tpep_wait_logits_kernel`.
  - Cuts single-rank failure cascades from a 64-minute timeout hang to a sub-second abort (with host bail-outs in `pass_layer` and after `cudaEventSynchronize(S.ev_meta_ready)`).
  - Cleared CUDA error state via `(void)cudaGetLastError()` with one-time `stderr` diagnostics on `pf_fitq_cublas_moe_run` fallbacks.
  - Logged full `(dev, rc, M, n_tok, K, ldy, c_type, ws_bound)` context on dense cuBLAS failures.

- **Silent Corruption Guards, 64K/32GB VRAM Budgeting & Regression Tests**
  - **Files**: `src/prefill/{pf_engine.cuh,tpep_pf_ops.cu,tpep_cublas_policy.h}`, `tests/tpep_cublas_fixture.cpp`.
  - Ported `x_hi_ext` guards: `!ext_hit && D.x_hi_ext == nullptr` on `EPI_SILU_DIV4`, clearing `D.x_hi_ext` on `D.x_lo` realloc & `pf_tpep_ag_ffn`, `pf_tpep_rebind_normed_f16` on `skip_norm && norm_is_f16`.
  - Added `(h.up.ncols & 31) != 0` + `h.up` checks in `can_hc_f16_io` and full non-sliced `D.x_hi` guard `pf_tpep_can_skip_f32_act` on `skip_ob2_f32` / `skip_hs_f32`.
  - Unified `est_tpep_ws` and `alloc_workspace` onto shared `compute_tpep_moe_pad_align()` (`32/16/8` parity).
  - Upgraded `cublas_headroom_b` via model-aware `compute_tpep_cublas_headroom_bytes()` to prevent 64K VRAM oversubscription on 32 GB V100s.
  - Fixed `qsa_in_w` (`std::max` across `{q, k, v, iq, ik}`) and `gdn_in_w` (`{qkv, z, alpha, beta}`), and added `vx-tpep-cublas-fixture` (`12/12` CTest PASS under `-DVX_WERROR=ON`).

### 한국어 요약 (`v0.4.3` — `4× V100-32GB NVLink` `VX_PF_TPEP_CUBLAS=1` 프리필 핫픽스 · 워크스페이스 리셋 차단 · 배리어 전 사전 워밍업 · 즉시 중단 NVLink 배리어)

- **cuBLAS `cublasSetStream_v2` 워크스페이스 초기화 버그 및 스레드 안전성 수정**
  - `cublasSetStream_v2` 호출 시 `cublasSetWorkspace_v2`가 해제되는 결함을 TP+EP 프리필 전 호출부(9곳)·보조 레인(`gemm_h[1..3]`)·Mistral 5(`mistral5_kernels.cu`)에 걸쳐 일괄 수정했습니다(`!ws_bound || ws_stream != s`일 때만 스트림 직후 재부착).
  - `DFlash2Engine`에 4 MiB 전용 cuBLAS 워크스페이스를 부착하고, `TpCublasApi::load()`·`M5CublasApi::load()`를 `std::mutex` + acquire/release `std::atomic<int>`로 스레드 안전화했습니다.
- **NVLink 배리어 전 사전 워밍업 & 배리어 구간 `cudaMalloc`/`cudaFree`/동기화 전면 차단**
  - `Prefiller::Impl::run_begin()`의 `prewarm_tpep_cublas()` + CPU `host_barrier()`에서 `T64->T32` 분할 버퍼·cuBLAS 핸들/워크스페이스/스크래치/보조 레인·FITQ/VTQ MoE 버퍼·`w_cache` 슬랩(`>=14 GB` 카드 최소 `1 GiB` 여유 보존, 최대 `2 GiB` 상한)을 선할당했습니다.
  - 활성 프리필 구간(`tpep_active`) 중 동적 할당·해제·호스트 동기화를 원천 차단하고, `w_cache` 크로스-스트림 동기화를 비차단 `cudaEvent` 대기로 교체했으며 `pf_tpep_cublas_clear_wcache(dev, dying_stream)`의 댕글링 스트림 UAF 및 비동기 `cudaFree`를 해소했습니다.
- **즉시 중단 NVLink 배리어 · 무음 손상 가드 · 64K VRAM 예산 정합화**
  - 제로카피 매핑 호스트 `abort_flag`를 `pf_tpep_barrier_kernel`·`pf_tpep_wait_logits_kernel` 진입부 및 스핀 루프에 연동해 단일 랭크 실패 시 64분 행 대신 1초 미만 즉시 탈출하도록 개선했습니다.
  - `x_hi_ext`/`can_hc_f16_io`/`skip_ob2_f32`/`skip_hs_f32` 손상 가드, `est_tpep_ws` `moe_pad_align` 1:1 통일, 모델 기반 `cublas_headroom_b` 산정을 추가했습니다.
  - `qsa_in_w` 5-행렬 최대치 보정 및 호스트 회귀 테스트 `vx-tpep-cublas-fixture`(`12/12` CTest PASS)를 추가했습니다.

---

## [0.4.2] - 2026-12-21

### Real-World Production Hardening — 100% Lossless Serve Defaults, Tool-Calling & Thinking Sync, Multi-Token Spec Budget Clamping, Fault Isolation & CUDA 13.x `fitq.h`

- **100% Lossless Speculative Serve Defaults & Accurate `/v1/status` Telemetry**
  - **Files**: `src/serve/{selection_opts.h,openai.{h,cpp},gpu_backend.cpp}`, `src/mistral5/mistral5_backend.cpp`, `src/spec/prose.{h,cpp}`, `docs/PRECISION_MODES.md`.
  - Switched `vx serve --mode default` to **100% lossless speculative acceptance** (`relax_r = 0.0, relax_r_prose = 0.0`); relaxed acceptance is opt-in via `--mode fast` or `--relax`.
  - `--relax 0` zeroes both base and prose thresholds, and `tools` requests remain lossless unless explicitly overridden via `vx_relax`.
  - `--mode lossless` and `--mode exact` enforce FP32 KV on all supported models (Qwen4 and Mistral 5), with every active approximation reported in `/v1/status` `backend.lossy`.
  - Added `ProseState::reset()` after `</think>` / `[/THINK]` and early structured-marker + fullwidth `｜` (`U+FF5C`) protection in `src/spec/prose.{h,cpp}`.

- **Thinking/Reasoning Sync, Tool-Block `<think>` Guard & Multi-Token Speculative Budget Clamping**
  - **Files**: `src/serve/{think_tracker.h,sched.{h,cpp},openai.cpp,cli.cpp}`, `src/spec/{tree.{h,cpp},spec_step_runtime.cuh,engine_track.cuh,lang_guard.cpp}`.
  - Unified thinking controls (`enable_thinking`, `thinking`, `thinking_mode`, `reasoning_effort="none"|"off"`, non-clobbering `--no-think`).
  - Handled disobeyed and interleaved `<think>` / `[THINK]` streams via shared `ThinkFenceTracker` (`src/serve/think_tracker.h`).
  - Excluded `stop` sequences from `State::Reasoning`, preserved Qwen multi-turn `</think>` stripping in `EscapeState`, and added Mistral/fullwidth protection in `src/spec/lang_guard.cpp`.
  - Guarded `<think>` / `[THINK]` tags inside XML, DSML, and Mistral `[TOOL_CALLS]...[ARGS]{...}` tool arguments (incl. byte-split tags).
  - Prevents them from entering reasoning, miscounting `reasoning_tokens`, or mutating via `reasoning_budget_tokens`.
  - Clamped draft windows (`max_depth`, `max_nodes`, `burst_max_nodes`, `hard_max_draft`) against remaining reasoning budget so `M > 1` batches never overshoot `reasoning_budget_tokens`.

- **Tool Calling, Protocol & HTTP Server Hardening (`src/serve/{openai.cpp,anthropic.cpp,ollama.cpp,http_server.cpp}`)**
  - Hardened XML, Mistral, and DSML tool calling: 4 DSML spacing variants, flexible closing tags, Jinja dialect probing, 8-state DFA `vxdsmltext` allowing `<<` and clean EOF fallback.
  - Added nullable array JSON Schema `type`, JSON `object`/`array` value rules, non-repeating optional params, single-quoted/spaced XML attributes, and non-fabricating `Finish::Length` truncation.
  - Normalized empty/blank `arguments: ""` to `{}` and omitted tools from template render when `tool_choice="none"`.
  - Preserved optional `<think>` / `[THINK]` prefix in non-prefill GBNF and kept literal `</think>` wait when `think_end == -1`.
  - Fixed `stop_sequence` reporting in OpenAI & Anthropic (streaming & non-streaming) responses.
  - Preserved `tool_calls[].id` across Ollama input history and streaming/non-streaming responses while dropping truncated `Finish::Length` tool calls in Ollama.
  - Added RFC 8259 JSON string escaping for `/v1/models/swap` error payloads.

- **Recoverable Fault Isolation, Multi-Replica Routing, WDDM/VRAM Planners & CUDA 13.x Header Fix**
  - **Files (serving/backends)**: `src/serve/{gpu_backend.cpp,sched.cpp}`, `src/mistral5/{mistral5_backend.cpp,mistral5_engine_{load,spec}.cu}`, `src/gpu/engine_impl.cuh`.
  - **Files (planners/headers)**: `src/plan/{hw_profile.h,vram_plan_cli.h}`, `src/multi/split_plan.cpp`, `src/probe/probe_cuda.cu`, `src/cli/vx_main.cpp`, `src/quant/fitq.h`.
  - Isolated recoverable per-request errors across Qwen4 & Mistral 5 backends so bad requests never kill sibling requests or brick the server (`backend_faulted_` for fatal CUDA faults only).
  - Added multi-replica prefix-affinity routing with failover in `src/serve/sched.cpp`.
  - Fixed Qwen4 `protected_tokens_` bitmap for host `verify_relaxed` and pinned `--ctx` `vram_fit_ctx` (`resolve_kv_ram_vram_pool_pages()`, exact `KvTier::Ram` trigger without 64-page floor).
  - Added Mistral 5 default slot auto-sizing on constrained VRAM, first-token `--lang-guard` / `--ko-en-penalty` enforcement, and `prose_now` propagation.
  - Added WDDM NVML physical-free bounding, `ctx_already_created` double-subtraction guard, and `wddm_clamped_off` compensation across Qwen4, Mistral 5, `split_plan.cpp`, `probe_cuda.cu`, `vx plan`.
  - Added `#include <cuda_fp16.h>` in `src/quant/fitq.h` for CUDA 13.x portability and expanded host tests (`tests/{serve_protocol_fixture,plan_fixture,close_fixture}.cpp`, `11/11` CI CTest under `-DVX_WERROR=ON`).

### 한국어 요약 (`v0.4.2` — 무손실 서빙 기본값 · 툴콜/추론 동기화 · 투기 추론 예산 클램핑 · 장애 격리 · WDDM/VRAM 플래너 · CUDA 13.x 호환)

- **무손실 투기 수락 기본값 전환 및 정밀도 투명성**
  - `vx serve --mode default` 기본값을 **100% 무손실 투기 수락**(`relax_r=0.0, relax_r_prose=0.0`)으로 전환했습니다(완화 수락은 `--mode fast`/`--relax` 명시 선택, `--relax 0`은 base/prose 동시 0화, `tools` 기본 무손실).
  - `--mode lossless`/`--mode exact`는 Qwen4·Mistral 5 전 모델에서 FP32 KV를 강제하고 `/v1/status` `backend.lossy`를 정확 보고하며, `</think>` 이후 `ProseState::reset()` 및 초기 구조화 마커·전각 `｜` 보호를 추가했습니다.
- **추론 동기화 · 툴 블록 `<think>` 가드 · 멀티-토큰 투기 예산 클램핑**
  - `enable_thinking`/`thinking`/`thinking_mode`/`reasoning_effort="none"|"off"` 및 `--no-think` 비덮어쓰기를 통합하고, 공유 `ThinkFenceTracker`로 인터리브 `<think>`/`[THINK]` 동기화 및 XML/DSML/Mistral 툴 인자 내부 `<think>` 오인식·변조를 차단했습니다.
  - `State::Reasoning` 내 `stop` 제외, `EscapeState` Qwen 멀티턴 `</think>` 보존, 멀티-토큰 투기 배치(`M > 1`)의 누적 `reasoning_budget_tokens` 초과 방지를 구현했습니다.
- **프로토콜 · 장애 격리 · 메모리 플래너 및 빌드 호환성 강화**
  - XML/Mistral/DSML 툴콜 파서·GBNF 보강, 빈 `arguments: ""` → `{}` 정규화, `tool_choice="none"` 생략, Anthropic `stop_sequence`, `/v1/models/swap` JSON 이스케이프를 수정했습니다.
  - Ollama `tool_calls[].id` 보존 및 `Finish::Length` 잘린 툴콜 차단을 반영했습니다.
  - Qwen4·Mistral 5 단일 요청 장애 격리, 멀티-레플리카 프리픽스 친화 라우팅, Qwen4 `protected_tokens_`·`KvTier::Ram` 트리거(`vram_fit_ctx`), Mistral 5 기본 슬롯 자동 산정·첫 토큰 `--lang-guard`·`prose_now` 전파를 반영했습니다.
  - WDDM NVML 여유 VRAM 클램핑·`wddm_clamped_off` 보정 및 CUDA 13.x `src/quant/fitq.h` `<cuda_fp16.h>` 포함을 반영했습니다.

---

## [0.4.1] - 2026-12-20

### Community Patch Release — Multi-GPU Prefill `4096` Chunking (`+20–53%`), Majority-NUMA Collectives, Multi-GPU `--kl-ref`, `auto-ko-only` Fixes & Community Benchmarks

- **`lang-guard` `auto-ko-only` Fixes (#50, thanks `@USSUERNAME`)**
  - **Files**: `src/spec/lang_guard.cpp`, `tests/plan_fixture.cpp`.
  - Recognizes the exact Qwen reasoning-effort system preamble without disarming on pure-Korean prompts (still disarms on partial matches, English instructions, or tools).
  - Preserves `USER_DEFINED` (type 4) `<think>`/`</think>` control tags without exempting arbitrary user-defined tokens, and adds multi-turn prefix-reuse regression tests.

- **All-VRAM PP V-Regime `4096` Prefill Chunk Policy (#52, thanks `@USSUERNAME`)**
  - **Files**: `src/prefill/{pp_chunk_policy.h,engine_track.cuh}`.
  - Selects `chunk = sub_run = 4096` when every pipeline stage has `>= 4096` chunk/sub-chunk workspace headroom and `tokens > 2048`.
  - Delivers **`+20%` to `+53%`** faster `4K–32K` All-VRAM PP prefill on 24–32 GB workstations with zero extra VRAM allocation and zero change on tight `< 4096` 16 GB configs.

- **Majority-NUMA Shared Host Mailbox & `HostL3Reducer` Locality (#54, thanks `@USSUERNAME`)**
  - Selects the majority NUMA node across active stages (`src/multi/numa_policy.h`) for shared host mailboxes and `HostL3Reducer` thread affinity instead of pinning to `stages[0]`.
  - Eliminates cross-socket QPI/UPI penalties on asymmetric dual-socket PCIe topologies such as `2+1`.

- **Multi-GPU `vx-prefill --stages` `--logits-out` / `--kl-ref` Support (#57, thanks `@USSUERNAME`)**
  - Wires optional per-request logits capture through `pf_run_{tpep,hybrid,pp}_stages` and expands `tests/gold_verify_input_fixture.cpp`.
  - Adds host-tested `src/prefill/pf_kl_ref.h` with strict reference byte-length validation and overwrite-aliasing guards against `--logits-out` / `--kl-dump`.

- **Block-128 Symmetric INT8+Scale Prefill Wire Primitive (#55, thanks `@USSUERNAME`)**
  - Adds standalone `PfHyperI8sBlk128` (`132 B / 128 elem`, 4-byte aligned, safe non-finite / subnormal / `FLT_MAX` scaling) with round-trip & invariance tests (`src/prefill/pf_hyper_i8s_wire.h`).

- **Public Reproducible `--mode exact` Certification Criteria & Community Benchmarks Index (#49, #61, #62)**
  - Defined `SHA256SUMS.txt`-verified public prompt suites in `benchmarks/prompts/` as the contributor `--mode exact` (`Precision::Exact`) gate (`src/kern/registry.h`, `docs/PRECISION_MODES.md`, #61).
  - Added `3× V100-PCIE-32GB` Dual-Xeon community profile (`profiles/volta/3x32gb-pcie-dual-xeon.md`, #49 by `@USSUERNAME`).
  - Created release-indexed **[docs/COMMUNITY_BENCHMARKS.md](docs/COMMUNITY_BENCHMARKS.md)** linked from `README.md`, `README.ko.md`, and `docs/BENCHMARKS.md` (#62).

### 한국어 요약 (`v0.4.1` 커뮤니티 패치 릴리스 — 멀티 GPU 프리필 · 다수결 NUMA · `auto-ko-only` 수정 · 커뮤니티 벤치마크 인덱스)

- **기여자 PR 6건 통합 (`@USSUERNAME`)**
  - `auto-ko-only` Qwen reasoning-effort 시스템 프리앰블·`<think>` 제어 태그·멀티턴 프리픽스 재사용 버그 수정(#50) 및 24–32 GB All-VRAM PP 프리필 `chunk=4096` 가속(`+20~53%`, 타이트 16 GB 무영향, #52)을 반영했습니다.
  - 듀얼소켓 PCIe 다수결 NUMA 메일박스·`HostL3Reducer` 친화도(#54), 멀티 GPU `vx-prefill --stages`의 `--logits-out`/`--kl-ref` 정식 지원 및 크기·덮어쓰기 방어(#57)를 추가했습니다.
  - 블록-128 대칭 INT8+scale 와이어 프리미티브 `PfHyperI8sBlk128`(#55) 및 `3× V100-PCIE-32GB` Dual-Xeon 첫 커뮤니티 프로파일(#49)을 반영했습니다.
- **공개 검증 기준 및 커뮤니티 벤치마크 분리 (#61, #62)**
  - 외부 기여자가 재현 가능한 공개 프롬프트 기반 `--mode exact` 인증 기준을 `src/kern/registry.h`와 `docs/PRECISION_MODES.md`에 명문화(#61)했습니다.
  - 메인 `1×/2×/4×` 순정 기준표와 분리된 릴리스 버전별 커뮤니티 벤치마크 페이지(`docs/COMMUNITY_BENCHMARKS.md`)를 신설해 `README.md`/`README.ko.md`에서 바로 접근할 수 있게 정리했습니다(#62).

---

## [0.4.0] - 2026-12-20

### Mistral 5 Multi-Slot (`wb = 1..4`) 1-Graph Fused MTP Serving, DFlash2 Prefix-Cache Snapshot Restore, `VX_ADAPTIVE_RELAX=1` & 6-TU Split

- **Track 1 — Multi-Slot (`wb = 1..4`) 1-Graph GPU-Fused `MtpChain + Verify` & Coalesced `MtpWarmupVerIdx` CUDA Graph Warmup**
  - **Files**: `src/mistral5/{mistral5_spec_plan.h,mistral5_kernels.{cuh,cu},mistral5_engine_{decode,spec}.cu,mistral5_backend.cpp}`.
  - Generalized 1-Graph GPU-fused `MtpChain + Verify` from single-slot (`wb == 1`) to multi-slot waves (`wb = 1..4`, `B * (d + 1) <= 16`) with in-graph root D2D scatter.
  - Generalized `B = 1..8` `m5_ll8_mtp_step_bridge_kernel`, added clean `GraphKey::top_k`, and unified mixed-wave `VX_ADAPTIVE_RELAX=1` GPU Top-20 verification (`fvtk = any_relax ? 20 : 0`).
  - Coalesced per-slot `commit_chains()` Step-0 & Step-2 MTP KV warmups into one batched CUDA Graph (`FastPassKind::MtpWarmupVerIdx`).
  - Eliminates per-slot ungraphed warmup launches and CPU syncs in `C = 2..4` serving.
  - **Pure Factory-Stock Verification (`300.00 W / 877.5 MHz`, `ECC DBE = 0`, `--slots 4 --ctx 4096 --reps 3 --max-tokens 128 --no-reuse`)**:
    - **`6× V100 Hybrid [0,1,2,3,4,5]` (`5.1bpw`, `ep_aux=4+2`)**:
      - `C=2` Lossless `code_c16`: **`329.08 steady / 334.96 overlap-dec tok/s`** (`+9.24` overlap-dec vs unfused `325.72`).
      - `C=4` Lossless `code_c16`: **`410.64 steady / 393.47 overlap-dec tok/s`** (`+12.74` vs unfused `380.73`, `+5.37 / +7.31` vs pre-multi-slot `405.27 / 386.16`).
      - `C=4` `VX_ADAPTIVE_RELAX=1`: `code_c16` **`449.78 steady / 451.72 overlap-dec tok/s`** (`112.45 tok/s/req`, `tok/win=11.51`).
      - `C=4` `VX_ADAPTIVE_RELAX=1`: `prose_c16` **`439.99 / 450.30 tok/s`** (**`+39.0%`** vs lossless `323.96`).
    - **`4× V100 NVLink [2,3,4,5]` (`4.2bpw`, `100%` VRAM)**:
      - Lossless `code_c16`: `C=2` **`313.22 / 316.75`**, `C=4` **`396.91 / 388.88 tok/s`**.
      - `C=4` `VX_ADAPTIVE_RELAX=1`: **`432.99 / 431.77 tok/s`** (`code_c16`) and **`445.20 / 445.21 tok/s`** (**`+37.5%`** vs lossless `323.89`) on `prose_c16`.
    - **`C=4` Batch-Invariance & Fused-vs-Unfused Bit-Exact Parity (`--mode reproducible --draft 3 --check-invariance` on `4× 4.2bpw` & `6× 5.1bpw`)**:
      - **`0` invariance mismatches** (`same as alone 4/4`), **`0` fused-vs-unfused diffs** (`windows = 30 == 30`, `+11.14 tok/s` / `+3.5%` fused lift on `4×`).

- **Track 2 — DFlash2 Prefix-Cache `SlotSnapshot` Restore, `/v1/status` Instrumentation & Host Fixtures**
  - **Files**: `src/spec/{dflash2_bridge.h,dflash2_stub.cpp,dflash2_cuda.cu}`, `tests/serve_protocol_fixture.cpp`.
  - **Mistral 5**: `src/mistral5/{mistral5_engine.{h,cu},mistral5_engine_{load,decode,spec}.cu,mistral5_backend.cpp}`.
  - Added `spec::dflash2::SlotSnapshot` + `snapshot_req()` (full ring-wrapped `written_max` coverage) and fail-safe `restore_req()` (invalidates slot KV on mid-copy CUDA error).
  - Wired into `Mistral5Engine::{snapshot_slot,restore_slot}` with `SlotMeta::d2_invalid` Native MTP fallback guards while preserving `.d2tap` recording (`VX_DFLASH2_TAP_DIR`).
  - Exposed `fused_draft_calls`, `fused_verify_calls`, `fused_verify_chains`, `fused_fallbacks`, `d2_restore_snapshots`, `d2_restore_fallbacks` in `/v1/status` (`engine_detail`).
  - Exposed accurate per-chain `mtp_etau` (`1 + mtp_accepted / mtp_chains`), live-verified on `vx serve` (`4× V100 4.2bpw` `C=4` + prefix reuse).
  - Live counters: `fused_verify_calls = 33`, `fused_verify_chains = 76`, `fused_fallbacks = 0`, `mtp_etau = 3.158`.
  - Added host unit tests in `tests/serve_protocol_fixture.cpp` (`2,643` checks PASS) for `280`-cell (`R = 260`, `71,680 > 65,536` elements) Phase-3 parallel CPU MoE reduction.
  - Also covers `M5FusedVerifyPlan`, `resolve_m5_fused_wave_depth`, `AdaptiveRelaxState` `d = 3`, DFlash2/D2TAP02 prefix restore, and Fast Path A `--depth-rule`/confidence gating.

- **Track 3 — Modular 6-TU Split of `mistral5_engine.cu` & Unified RAII `capture_or_get_graph()`**
  - **Files**: `src/mistral5/{mistral5.cmake,mistral5_engine_impl.cuh,mistral5_engine.cu,mistral5_engine_{load,collectives,moe,decode,spec}.cu}`.
  - Split monolithic `mistral5_engine.cu` into internal header `mistral5_engine_impl.cuh` + 6 parallel-compiled CUDA translation units with unified RAII `capture_or_get_graph()`.
  - Achieved `48 s` incremental 6-TU Linux CUDA 12.9 `-DVX_WERROR=ON` rebuild, zero warnings, `ctest 11/11`, and zero edits to `qwen4exp` CUDA core.

### 한국어 요약 (`Mistral 5` 멀티-슬롯 `wb=1..4` 1-Graph 융합 MTP 서빙 · DFlash2 스냅샷 복원 · `VX_ADAPTIVE_RELAX=1` · `/v1/status` · 6-TU 모듈 분리)

- **트랙 1 (멀티-슬롯 `wb=1..4` 1-Graph 융합 `MtpChain+Verify` + 병합 `MtpWarmupVerIdx` CUDA Graph)**
  - 단일 슬롯(`wb=1`) 1-Graph 융합 MTP를 다중 슬롯(`wb=1..4`, `B*(d+1) <= 16`, 혼합 웨이브 `VX_ADAPTIVE_RELAX=1` GPU Top-20)으로 확장하고, `commit_chains()` 워밍업을 단일 CUDA Graph(`MtpWarmupVerIdx`)로 병합했습니다.
  - **`6× Hybrid 5.1bpw` 순정(`300 W / 877.5 MHz`)**: `C=4` 무손실 **`410.64 steady / 393.47 overlap-dec`** (`+12.74` vs 비융합), `VX_ADAPTIVE_RELAX=1` `code_c16` **`449.78 / 451.72`** · `prose_c16` **`439.99 / 450.30 tok/s`** (`+39.0%`).
  - **`4× NVLink 4.2bpw` 순정**: `C=4` 무손실 **`396.91 / 388.88`**, `VX_ADAPTIVE_RELAX=1` `code_c16` **`432.99 / 431.77`** · `prose_c16` **`445.20 / 445.21 tok/s`** (`+37.5%`).
  - `C=4` `--mode reproducible --draft 3 --check-invariance`: 불일치 **`0`건** 및 융합-비융합 비트차 **`0`건**.
- **트랙 2·3 (DFlash2 프리픽스 스냅샷 복원 · `/v1/status` 계측 · 호스트 테스트 · 6-TU 모듈화)**
  - `spec::dflash2::SlotSnapshot` (`snapshot_req`/`restore_req` 오류 시 안전 슬롯 무효화, 라이브 전용 `d2_invalid` 폴백 가드, `.d2tap` 비차단)을 구현했습니다.
  - `/v1/status` `engine_detail` 6종 카운터 및 체인당 정확 `mtp_etau` (`3.158`, `fused_fallbacks=0`)를 추가하고, `280`-셀(`71,680 > 65,536` 원소) CPU MoE·`M5FusedVerifyPlan`·`AdaptiveRelaxState(d=3)` 호스트 픽스처(`2,643` 체크)를 보강했습니다.
  - 모놀리식 `mistral5_engine.cu`를 `mistral5_engine_impl.cuh` + 6개 병렬 `.cu` TU와 통합 RAII `capture_or_get_graph()`로 분리해 증분 CUDA 12.9 `-DVX_WERROR=ON` 빌드 `48초`·경고 `0`건·`ctest 11/11`을 달성했습니다.

### Mistral 5 (`NemoChonk-Nano-95B-A7B-Preview`) Dedicated Engine Parity — True S3 Offload (`6–11.6×`) & Generalized Asymmetric `TP(N)-NVLink + EP(N+K)-Asym`

- **Track 1 — True VoltaXceed S3 Offload Engine (`1×` & `2×` PCIe `4.2bpw`)**
  - **Files**: `src/mistral5/{mistral5_cpu_moe.cpp,mistral5_engine.{h,cu},mistral5_kernels.{cuh,cu}}`, `tests/serve_protocol_fixture.cpp`.
  - Replaced synchronous PCIe cold-expert streaming with a **60-thread NUMA-interleaved AVX2+FMA `int8` VTQ CPU MoE executor** overlapped asynchronously with GPU VRAM hits.
  - Added **Wave 2** decode-once `T=5..32` multi-cell YMM-tile AVX2 INT8 kernels cutting VTQ decodes & DDR4 reads up to `8×` during prefill (`vxhost` 0-bit-diff parity fixtures).
  - Added a **background async LFU/LRU dynamic VRAM hot-expert cache** and **100% VRAM-resident MTP `blk.0` CUDA Graph**.
  - Added **persistent reserved-core-pinned `S3CopyPool` + `S3CpuAsyncRunner`** (eliminating per-batch/per-layer thread spawns and spin contention).
  - Added **descending GPU-miss scheduling + pure-H2D `copy_stream`** (moving VTQ swizzle onto `compute_stream`).
  - Added **topology/core-scaled auto hybrid CPU+GPU prefill** (`74%` / `10,500`-cell cap on `1×`, `60%` / `7,500`-cell cap on `2×+` at `60` cores; `VX_M5_PREFILL_CPU_PCT=auto`).
  - **Zero-Override Pure-Stock (`300.00 W / 877.5 MHz`) Breakthroughs**:
    - **`1× V100-16GB PCIe (4.2bpw)`**:
      - Decode: RAW `8.49 →` **`74.81`** (**`8.8×`**), Lossless `T=0.0` `8.80 →` **`101.85`** (**`11.6×`**, `E[τ]=2.91`), `T=0.7` `9.15 →` **`98.12 tok/s`** (**`10.7×`**, `E[τ]=3.31`).
      - Default Relaxed: `10.73 →` **`117.27 tok/s`** (**`10.9×`**, `E[τ]=3.53`); `C=4` serving `89.62 →` **`107.79`** steady (`132.59` overlap-dec, TTFT `3,117 → 1,801 ms` `-42.2%`).
      - Pure Prefill `4K/16K/32K`: `528.9 / 636.3 / 702.8 →` **`1,639.4 / 1,542.2 / 1,449.9 tok/s`** (**`3.1× / 2.4× / 2.1×`**, `+30.6% / +14.6% / +3.7%` Wave-2 over `1,255.0 / 1,346.2 / 1,397.5`).
    - **`2× V100-16GB Pure PCIe (4.2bpw)`**:
      - Decode: RAW `19.15 →` **`105.93`** (**`5.5×`**), Lossless `T=0.0` `22.16 →` **`163.86`** (**`7.4×`**, `E[τ]=2.97`), `T=0.7` `24.56 →` **`134.64 tok/s`** (**`5.5×`**, `E[τ]=3.11`).
      - Default Relaxed: `27.14 →` **`164.23 tok/s`** (**`6.1×`**, `KO Struct`, `E[τ]=3.42`); `C=4` serving **`166.05`** steady (**`202.47`** overlap-dec, TTFT `1,145 ms`).
      - Pure Prefill `4K/16K/32K`: `940.2 / 1,197.9 / 1,314.8 →` **`2,181.7 / 1,969.3 / 1,847.2 tok/s`** (**`2.3× / 1.6× / 1.4×`**, `+15.6% / +4.5%` Wave-2 lift at `4K/16K`).

- **Track 2 — Generalized Asymmetric `TP(N)-NVLink + EP(N+K)-Asym` (`ep_aux` Default for `5× 4+1`, `6× 4+2` & `K× PCIe + N× NVLink` Hybrid Rigs)**
  - **Files**: `src/mistral5/{mistral5_ep_aux.h,mistral5_engine.cu,mistral5_kernels.{cuh,cu}}`, `tests/serve_protocol_fixture.cpp`.
  - Kept all 40 layers of GDP, Sparse MQA/DSA, Dense, Shared MoE, MTP, and LM Head strictly on the **`N×` NVLink clique** (**0 PCIe AllReduces**).
  - Uses `LL128_BF16` on verified `4× NVLink` cliques (`LL8_BF16` on other `N`) and 1-Graph fused `MtpChain+Verify`.
  - Turned `K` PCIe auxiliary GPUs into parallel **Routed-MoE Co-Processors**: `5× 4+1` (`4×100 NVLink + 1×112 Aux`) and `6× 4+2` (`4×80 NVLink + 2×96 Aux = 192 Aux`, freeing **`+2.34 GB`/NVLink GPU**).
  - Assigned aux GPUs via `owner = a % N` (`1:1` for `K <= N`, round-robin for `K > N`) with independent **4-slot exact-FP32 Direct-PUSH `uint2` rings** and **2-Slice Async P2P Prefill Pipelines**.
  - Added host-tested bidirectional VRAM rebalancing, heterogeneous aux waterfill, and auto early-OOM fallback to `TP+EP` S3 (`VX_M5_EP_AUX=auto`; legacy `1+(W-1)` via `VX_M5_PP_HYBRID=1` for `K=1`).
  - **`5× V100 Hybrid [0,2,3,4,5]` (`5.1bpw`, `59.84 GB` All-VRAM, Pure Stock, Zero Overrides)**:
    - Default Relaxed **`312.96 tok/s`** (`+7.8%`, `E[τ]=3.66` — **beating `4× NVLink 4.2bpw` `305.79` on 5/6 domains & peak**); RAW **`152.99 tok/s`** (`+6.0%`).
    - 100% Lossless **`260.94 tok/s`** (`T=0.0`, `E[τ]=2.98`, beating `4×` on 4/6 domains) and **`223.02 tok/s`** (`T=0.7`, `E[τ]=3.01`, beating `4×` on 4/6 domains).
    - Pure Prefill **`5,031.1 / 4,679.3 / 4,464.4 tok/s`** (**`+53.4–60.1%`** vs `3,142.3 / 3,002.2 / 2,910.4`, beating `4× NVLink 4.2bpw` `4,412.1` at `32K`).
  - **`6× V100 Hybrid [0,1,2,3,4,5]` (`4+2`, `ep_aux=4+2(aux_exps=192,p2p=2/2)`, Pure Stock, Zero Overrides)**:
    - **`5.1bpw` Prefill**: **`5,200.1 / 4,794.9 / 4,567.1 tok/s`** (**`1.97×` / `+96.5%`** vs `6× TP-EP-6` `2,646.4`, beating `5× 5.1bpw` and `4× NVLink 4.2bpw` at `4K/16K/32K`).
    - **`5.1bpw` Decode**: 100% Lossless **`267.79 tok/s`** (`T=0.0`, `EN Struct`, `E[τ]=3.04`, beating `5×` & `4×`) / **`216.04`** (`T=0.7`); Default Relaxed **`302.80`** (`EN Code 281.01` vs `258.66` `+8.6%`).
    - **`5.1bpw` `C=4` & `4.2bpw`**: `C=4` Lossless **`405.27 tok/s`** (`101.32 tok/s/req`, `386.16` overlap-dec, `105 ms` min TTFT); `4.2bpw` Prefill **`5,242.3 / 4,827.3 / 4,602.9`**, Lossless `T=0.0` **`259.96`**, Relaxed **`301.44 tok/s`**.
  - **Verification, Pure-Stock Note & Docs Refresh**:
    - Builds & tests PASS: `-DVX_WERROR=ON` Windows MSVC & Linux CUDA 12.9 (`0` warnings), `ctest 11/11` (incl. `test_mistral5_ep_aux_nk_planner()`), `--mode default` PASS.
    - Parity checks: `256/256` bit-exact fused MTP (`VX_M5_FUSED_MTP=1` vs `0` on `4×`/`5×`/`6×`) and `vx-prefill --decode-check 8` (`0` failures, `KL = 4.30e-6..1.42e-5`).
    - `vx gpu-kcheck --mode exact` (`graph=off`): `bit_diffs=0` (3/3 gates) on `1× PCIe`, `2× Pure PCIe`, `4× NVLink`, `5× EP-Aux 4+1`, and `6× EP-Aux 4+2` (`p2p=2/2` & `VX_M5_P2P=0` D2H/H2D).
    - `vx gpu-kcheck --mode reproducible` (`graph=on`): `bit_diffs=0` (3/3 gates) on `4×`, `5×`, `6×` (`p2p=2/2` & `VX_M5_EP_AUX=1 VX_M5_P2P=0` / auto `VX_M5_P2P=0` `ep_aux=4+2(aux_exps=192,p2p=host)`).
    - Pure-stock note: `4× NVLink 4.2bpw` (`305.79` Relaxed, `5,069.0 / 4,695.6 / 4,412.1` prefill) is strictly factory stock (`300.00 W / 877.5 MHz HBM2 / <= 1,530 MHz SM`).
    - Measured Best-of-3 over `#1..#3`, superseding earlier `300 W TDP` pre-stock wave numbers below.
    - Refreshed `README.md`, `README.ko.md`, `docs/BENCHMARKS.md`, `docs/CLI_AND_ENV.md`, and `src/core/env_registry.h` with 5-topology (6-config) 6-domain tables and 13 public `VX_M5_*` vars.

### 한국어 요약 (`Mistral 5` 전용 엔진 동등화 — `1×/2×` PCIe 진짜 S3 오프로드 `6~11.6×` · `5× 4+1` / `6× 4+2` 비대칭 `TP(N)-NVLink + EP(N+K)-Asym`)

- **트랙 1 (`1× / 2×` PCIe `4.2bpw` 진짜 S3 오프로드 엔진 + Wave 2 가속)**
  - 동기 PCIe 스트리밍을 **60스레드 NUMA 인터리브 AVX2+FMA `int8` VTQ CPU MoE 비동기 중첩**으로 교체했습니다(`T=5..32` YMM 타일로 프리필 VTQ 디코드·DDR4 읽기 최대 8× 절감, `vxhost` 0-bit-diff 테스트).
  - **비동기 LFU/LRU 동적 VRAM 핫-전문가 캐시**, **MTP `blk.0` 100% VRAM CUDA Graph**, **예약코어 고정 `S3CopyPool` + 영속 `S3CpuAsyncRunner`**, **내림차순 GPU-미스 스케줄링·순수 H2D `copy_stream`**, **`74%`/`60%` 하이브리드 프리필**을 통합했습니다.
  - **`1× PCIe` 순정(`300 W / 877.5 MHz`, 환경변수 0)**: 무손실 `T=0.0` `8.80 →` **`101.85 (11.6×)`**, 기본 완화 **`117.27 tok/s (10.9×)`**, `C=4` **`107.79 / 132.59`** (TTFT `-42.2%`).
  - **`1× PCIe` 순수 프리필**: **`1,639 / 1,542 / 1,450 tok/s`** (`4K 3.1×`, Wave 2 `+30.6% / +14.6% / +3.7%`).
  - **`2× 순수 PCIe` 순정**: 무손실 `T=0.0` `22.16 →` **`163.86 (7.4×)`**, 기본 완화 **`164.23 tok/s (6.1×)`**, 순수 프리필 **`2,182 / 1,969 / 1,847`** (`4K 2.3×`, Wave 2 `+15.6% / +4.5%`), `C=4` **`166.05 steady / 202.47 overlap-dec`**.
- **트랙 2 (`5× 4+1` · `6× 4+2` 일반화 비대칭 `TP(N)-NVLink + EP(N+K)-Asym` 기본값 승격)**
  - 40층 어텐션/GDP/Dense/Shared/MTP/LM 헤드는 100% `N× NVLink` 클리크(`4× NVLink` `LL128_BF16` / 그 외 `LL8_BF16`, PCIe AllReduce 0회, 1-Graph 융합 MTP+Verify)에서 처리합니다.
  - `K`장 PCIe GPU를 NVLink 소유자(`owner = a % N`, `K <= N` 1:1 · `K > N` 순환 공유)에 연결한 **4-슬롯 exact-FP32 Direct-PUSH `uint2` 링** + **2-슬라이스 비동기 P2P 프리필** 기반 **병렬 Routed-MoE 코프로세서**로 통합했습니다.
  - `src/mistral5/mistral5_ep_aux.h` 양방향 VRAM 인지 샤딩·호스트 테스트 및 `VX_M5_EP_AUX=auto` 초기 OOM/용량 부족 시 표준 `TP+EP` S3 자동 폴백을 포함합니다.
  - **`5× (4+1, 112E)` `5.1bpw`**: 기본 완화 **`312.96 tok/s`**, 무손실 `T=0.0` **`260.94`** · `T=0.7` **`223.02 tok/s`**, 순수 프리필 **`5,031 / 4,679 / 4,464 tok/s (+53.4~60.1%)`**.
  - **`6× (4+2, 192E)` `5.1bpw` / `4.2bpw` 프리필**: **`5,200 / 4,795 / 4,567 tok/s`** (`6× TP-EP-6` 대비 **`1.97×`**, `5× 5.1bpw`·`4× 4.2bpw` 전 구간 추월; `4.2bpw` **`5,242 / 4,827 / 4,603`**).
  - **`6× (4+2, 192E)` 디코드·서빙**: 무손실 `T=0.0` **`267.79`**, 완화 **`302.80`**, `C=4` **`405.27`** (`386.16` overlap-dec), NVLink 카드당 **`+2.34 GB`** KV 헤드룸 확보.
  - `-DVX_WERROR=ON`·`ctest 11/11`·`gpu-kcheck exact/reproducible` (`p2p=2/2`, `VX_M5_P2P=0` 호스트 복사 / `graph=on` 매핑 호스트 링 3/3 게이트 `bit_diffs=0`) 통과.
  - `256/256` 융합 MTP 비트일치·`vx-prefill --decode-check 8` 통과 후 공식 문서(`README.md`, `README.ko.md`, `docs/BENCHMARKS.md`, `docs/CLI_AND_ENV.md`)를 갱신했습니다.

### Mistral 5 (`NemoChonk-Nano-95B-A7B-Preview`) Volta `sm_70` Deep Optimization Wave — GPU Top-K & Grammar Bitmask, Lossless Grammar Jump, Zero-Stack `HMMA.884` Prefill & Auto-IOMMU P2P

- **GPU Sampling, Grammar Acceleration & MTP Decode Kernels**
  - **Files**: `src/mistral5/{mistral5_backend.cpp,mistral5_engine.{h,cu},mistral5_kernels.{cuh,cu}}`.
  - Added vocab-sharded **GPU Top-K Sampler**, **GPU Grammar Bitmask** (`mask_words` checked before Q8S LM-head loads, skipping 95%+ HBM2 traffic), and **Lossless Grammar Jump-Forward (`VX_GRAMMAR_JUMP=1`)**.
  - Added bit-exact GPU Top-20 `verify_relaxed_from_topk` (eliminating `262,144`-float D2H transfers during `T=0.7`, Guided JSON, and Relaxed verification).
  - Added **CUDA-Graph MTP KV warmup** (`MtpWarmupVer`/`MtpWarmupSlot` with async pinned staging) and **fused Wide-Residual write+read+RMSNorm**.
  - Added **FP16 MoE router GEMV** (`VX_M5_ROUTER_F32=1` opt-out) and **zero-stack `LL8` collectives**.
  - **Benchmarks (`4× V100 NVLink 4.2bpw`, `300 W` TDP)**:
    - Default Relaxed **`308.14 tok/s`** (`EN Struct`, `E[τ]=3.46`); Lossless `T=0.0` **`256.99`** EN Struct / **`240.68 tok/s`** EN Guided JSON (**`+48.6%`**).
    - 100% Lossless `T=0.7`: **`250.39 tok/s`** EN Struct (**`+71.3%`**) / **`228.67 tok/s`** KO Code (**`+84.3%`**).

- **Zero-Stack Volta `HMMA.884` Pure Prefill & Multi-Topology Collectives**
  - **Files**: `src/mistral5/{mistral5_vtq.cuh,mistral5_kernels.cu,mistral5_engine.cu,mistral5_backend.cpp}`.
  - Implemented 8-warp cooperative SMEM-cached 32-cell FP16-activation Volta `HMMA.884` VTQ prefill (`m5_vtq_rot_f16` + `m5_vtq_prefill_f16`, `0 B` stack).
  - Implemented `16×32` tiled `HMMA.884` DSA indexer (`0 B` stack), FP16-workspace GDP WY (`-39.4%` HBM2, `0 B` stack), and block-tile FP16-SMEM `uint4` sparse MQA prefill (`0 B` stack).
  - Added ping-pong double-buffered `ar_buf_in_use[2]` AllReduce, 128-bit `uint4` P2P AllReduce (`world=1/2` & 1-Root `world>=4`), and **double-buffered pinned S3 offload expert metadata**.
  - Added **auto Linux IOMMU detection** (`host_iommu_strict_pcie()`: PCIe P2P on IOMMU-off/passthrough, persistent-pool **AVX2+F16C** host AllReduce on strict IOMMU; override `VX_M5_P2P=0|1`).
  - **Pure Prefill Benchmarks**:
    - `4× NVLink 4.2bpw`: **`5,579.0 / 4,839.3 / 4,640.2 tok/s`** (**`+30–39%`**); `2× Pure PCIe 2.2bpw`: **`2,821.6 / 2,637.6 / 2,493.2 tok/s`** (**`+18–30%`**).
    - `6× Mixed 5.1bpw`: **`2,764.5 / 2,652.6 / 2,586.8 tok/s`** (**`+6–13%`**); `1× PCIe S3 2.2bpw`: **`1,162.0 tok/s`** (**`+37.1%`**).
  - Fixed `512`-expert (`top-10`) Latent MoE architectural spec across `docs/BENCHMARKS.md`, `docs/MODELS.md`, `README.{md,ko.md}`, and `CHANGELOG.md`, with **zero edits to `qwen4exp` CUDA core**.
  - Verified: Windows MSVC `/W4 /WX` & Linux CUDA 12.9 `-DVX_WERROR=ON` `ctest 11/11`, `vx gpu-kcheck --mode exact|reproducible` (`bit_diffs=0` 3/3 gates).
  - Also verified `128/128` bit-exact MTP, `vx serve` HTTP `5/5`, and `qwen4exp` `gpu-kcheck` + `pf-kcheck` `0` failures.

### 한국어 요약 (`Mistral 5` 심화 최적화 — GPU Top-K · 문법 비트마스크/점프 · 제로-스택 `HMMA.884` 프리필 · 자동 IOMMU P2P/AVX2+F16C AllReduce)

- **GPU 샘플러 · 문법 가속 · MTP 워밍업 그래프**
  - 어휘 분할 GPU Top-K + GPU 문법 비트마스크(Q8S LM 헤드 95%+ 스킵) + 무손실 문법 점프(`VX_GRAMMAR_JUMP=1`) + GPU Top-20 완화 검증 + CUDA Graph MTP 워밍업 + FP16 라우터를 적용했습니다.
  - `4× V100 NVLink 4.2bpw` (`300 W`) 실측: 기본 완화 **`308.14 tok/s`**, 100% 무손실 `T=0.0` `EN Struct 256.99 / EN Guided JSON 240.68 tok/s (+48.6%)`.
  - 100% 무손실 `T=0.7`: **`EN Struct 250.39 (+71.3%) / KO Code 228.67 tok/s (+84.3%)`**.
- **제로-스택 `HMMA.884` 프리필 & 멀티 토폴로지 집합통신**
  - 8-워프 협력 FP16-Act VTQ `HMMA.884` 프리필·`16×32` DSA 인덱서·FP16-워크스페이스 GDP WY·핑퐁 이중버퍼 AllReduce·128-bit `uint4` P2P·Linux IOMMU 자동 감지(엄격 IOMMU 환경 자동 AVX2+F16C 영속 풀 호스트 AR 전환)·고정 메타데이터 S3 오프로드를 적용했습니다.
  - 순수 프리필 **`4× 4.2bpw` `5,579 / 4,839 / 4,640 tok/s (+30~39%)`**, **`2× 순수 PCIe 2.2bpw` `2,822 / 2,638 / 2,493 tok/s (+18~30%)`**, **`1× S3` `1,162 tok/s (+37.1%)`** 달성 및 문서 내 `512`-전문가(`top-10`) 표기를 전수 교정했습니다.

### Full Volta `sm_70` Support for `Mistral 5` (`NemoChonk-Nano-95B-A7B-Preview`, `mistral5` + `mistral5_mtp`), Tekken v15 Serving & `O(N)` Min-Heap `top_k` Sampler

- **Dedicated Volta `sm_70` `Mistral 5` Engine**
  - **Files**: `src/mistral5/{mistral5_engine.{h,cu},mistral5_kernels.{cuh,cu},mistral5_vtq.cuh,mistral5_backend.cpp}`, `src/model/mistral5.cpp`.
  - Added end-to-end support for `general.architecture == "mistral5"` (`40` layers: `32×` Gated Delta Product + `8×` Sparse MQA/DSA, `3`-stream Wide Residual, `512`-expert [`10` active + `1` shared] Latent MoE).
  - Supports **VTQ 1.0** `VTQ_T2..T5` GGUF types `64..69` across all `7` tiers (`2.2–5.1bpw`) for routed experts and `Q8_0`/`F16`/`BF16`/`F32` for dense/attention/embedding/LM-head weights.
  - Supports `"mistral5_mtp"` sidecars (`depth=3` lossless speculative decoding, auto-discovered via `mistral5.mtp.file` or `--drafter <path>` / `--no-drafter`).
  - Supports multi-GPU TP+EP, CUDA Graph (`graph=on`), and single-GPU S3 offload — with **zero edits to the `qwen4exp` CUDA core**.
  - Implemented register-lean Volta `sm_70` `dp4a` VTQ decode/verify kernels (`80 regs`, `0` spills, `KS=4` Split-K Down) and zero-barrier grouped prefill VTQ kernels.
  - Added Volta `Q8S` (`K % 128 == 0` incl. `ssm_out K=384`), fused `lm_head+argmax`, and split-output `qkv+gate` & `alpha+beta`.
  - Implemented Volta `HMMA.884` Tensor Core WY GDP prefill (`q_h`/`L_sm` SMEM union, `0` spills) and 48-CTA `Dv`-split decode/verify GDP.
  - Added 256-thread parallel descending radix Top-K DSA indexer and 2-way split-J FP16-SMEM sparse MQA prefill.
  - Added Zero-Fence `LL8` Direct-PUSH NVLink2 AllReduce (`cudaDevP2PAttrNativeAtomicSupported`) and 1-Root Reduce-Broadcast collectives for mixed PCIe+NVLink `W >= 4` (`6× V100` `5.1bpw` prefill `2.71×` faster).

- **Tekken v15 Tokenizer, Mistral v15 Serving Protocol & Planner Integration**
  - **Files (serve/plan)**: `src/serve/{tokenizer.{h,cpp},openai.cpp,cli.cpp,gpu_backend.cpp}`, `src/plan/{ledger.{h,cpp},vram_budget.cpp}`, `src/multi/split_plan.cpp`.
  - **Files (CLI/tests)**: `src/prefill/host_plan.h`, `src/cli/{vx_main.cpp,vx_gpu_cmd.cpp,vx_pf_cmd.cpp}`, `tests/{plan_fixture,serve_protocol_fixture}.cpp`.
  - Added Tekken v15 (`tekken-num3`, `262,144` vocab) UTF-8 encoding/decoding, Mistral v15 `[THINK]...[/THINK]` splitting, and parallel `[TOOL_CALLS]` parsing/rendering.
  - Added architecture-aware `vx plan` / `vx inspect` / `vx bench` / `vx run` / `vx-prefill` / `vx gpu-kcheck` / `vx serve` dispatch and unit fixtures.

- **Bit-Exact `O(N)` Min-Heap `top_k` CPU Sampler & Linear `residual()` (`src/spec/{sampler.cpp,selftest.cpp}`)**
  - Replaced `O(V)` `std::nth_element` random-access scanning with a bit-exact `O(N)` `K`-element min-heap fast path (`top_k <= 1024`), fast pure-temp softmax, and `O(|p|+|q|)` `residual()`.
  - Lifts `4× V100` `T=0.7 top_k=40 top_p=0.95` lossless throughput **`2.25×`** (`64.8 → 146.2 tok/s` EN Struct, `165.0 tok/s` Guided JSON; parity verified in `vx-spec-selftest`).

- **Verified Live V100 Benchmarks & Zero-Regression Gates (`docs/BENCHMARKS.md`, `docs/MODELS.md`, `README.{md,ko.md}`)**
  - **`4× V100 NVLink` (`4.2bpw`)**:
    - `vx gpu-kcheck --mode exact` PASS (`kl = 2.09e-13`), **`254.47`** EN Code / **`251.53`** EN Struct / **`247.17 tok/s`** KO Code (100% lossless MTP `T=0.0`, `E[τ] = 3.01–3.11`).
    - RAW **`163.36 tok/s`** (`90.4%` HBM2 ceiling), pure prefill **`4,283.2 / 3,785.7 / 3,347.8 tok/s`** (`4K/16K/32K`), `5/5` live `vx serve` HTTP tests PASS.
  - **`2× V100 Pure PCIe` (`2.2bpw`, `100%` VRAM)**: **`190.15 tok/s`** EN Code (lossless MTP `T=0.0`, `E[τ] = 3.16`), **`2,398.4 / 2,060.7 / 1,912.5 tok/s`** pure prefill.
  - **`6× V100` (`5.1bpw`, `100%` VRAM) & `1× V100 PCIe` (`2.2bpw` S3)**: `6×` **`143.01 tok/s`** EN Struct, **`2,610.1 / 2,446.3 / 2,297.4 tok/s`** prefill; `1×` `20.34` RAW / `847.3 tok/s` `4K` prefill.
  - **Zero-Regression Gates PASS**: Linux CUDA 12.9 (`-DVX_WERROR=ON`) & Windows MSVC 19.44 (`-DVX_CUDA=OFF -DVX_WERROR=ON`) `ctest 11/11`.
  - `qwen4exp` (`VX-P6-Uncensored-NL3-XXS`): `vx gpu-kcheck` (`0` failures), `vx-prefill pf-kcheck` (`0` failures), and `4× TP-EP-4` `vx bench` (`390.90 tok/s` `T=0.7` lossless).

### 한국어 요약 (`Mistral 5` / `NemoChonk-Nano-95B-A7B-Preview` Volta `sm_70` 정식 지원 및 `O(N)` 최소 힙 `top_k` 샘플러)

- **Mistral 5 (`mistral5` + `mistral5_mtp`) 전용 Volta `sm_70` 엔진 및 서빙 통합**
  - 40층 하이브리드 구조(`32×` GDP + `8×` Sparse MQA/DSA, `3`-스트림 Wide Residual, `512E` [`top-10`] Latent MoE, `VTQ 1.0` `2.2~5.1bpw`)와 네이티브 MTP `depth=3`을 `qwen4exp` CUDA 코어 변경 0건으로 추가했습니다.
  - Volta `HMMA.884` WY GDP 프리필, `Zero-Fence LL8` NVLink2 및 1-Root Reduce-Broadcast 집합통신, `Q8S`+융합 `lm_head+argmax`, Tekken v15 토크나이저, Mistral v15 `[THINK]`·병렬 `[TOOL_CALLS]` OpenAI/Anthropic/Ollama 서빙을 통합했습니다.
- **비트-일치 `O(N)` 최소 힙 `top_k` 샘플러 및 실기 검증**
  - `src/spec/sampler.cpp`의 `top_k` 병목을 `O(N)` 선형 스캔 최소 힙으로 개선해 `T=0.7` 처리량을 **`2.25×`** 높였습니다.
  - 실기 검증: `4× NVLink 4.2bpw` 무손실 `T=0.0` **`254.47 tok/s`**, `4K/16K/32K` 프리필 **`4,283 / 3,786 / 3,348 tok/s`**.
  - `2× 순수 PCIe 2.2bpw` **`190.15 tok/s`**, `6× 5.1bpw` **`143.01 tok/s`**, Windows MSVC·Linux CUDA 12.9 `ctest 11/11` 및 `qwen4exp` GPU 무회귀 완료.

---

## [0.3.9] - 2026-12-18

### AmpereXceed Full Backport (Waves 1–4) + `VX_ADAPTIVE_RELAX=1`, 7-Mode KV (`Q4`+QJL/`K16V8`/`K8V4`), `KvTier::Ram`, HiCache L2/L3, Runtime LoRA & Anthropic API

- **Speculative Decoding & Adaptive Variable Relaxed Acceptance**
  - **Files**: `src/spec/{adaptive_relax.h,suffix_drafter.h,spec_step_runtime.cuh,dflash2_engine.cuh,dflash2_cuda.cu,dmtp_policy.h}`, `src/serve/{sched.cpp,grammar.*}`.
  - **Adaptive Variable Relaxed Acceptance (`VX_ADAPTIVE_RELAX=1`)**:
    - Default ON in unshaped greedy `default` mode; preserves VoltaXceed's `--relax 0.30, prose=0.10` base and `--no-relax` disable, and is **never looser than `base_r`**.
    - Auto-bypasses to strict `0.0` at `>= 0.76` exact-hit ratio and tightens monotonically over `[0.68, 0.76)`.
    - Backs off on persistent post-relax zero-accept collapse (`>= 0.68 / 0.85` over `>= 4` samples) with an 8-window recovery probe.
    - Pure-stock `4× V100 NVLink` (`Qwen4-35B VTQ-5.1bpw`): recovers **`+29.4 tok/s (+4.2%)`** on `EN Struct` (`702.74 → 732.14`), lifts `KO Struct` to **`765.64 tok/s`** (`+21.3` static / `+43.7` vs `v0.3.8`).
    - Also lifts `EN Free JSON` median **`+3.4%`**, preserves `EN Prose` (`E[τ]=3.86`, `198/198` identical rounds) and `2× V100 120B` (`KO Struct` `253.23`, `EN Prose` `131.59`, `+13.1%` vs `--no-relax`).
  - **Lossless Grammar Jump-Forward (`VX_GRAMMAR_JUMP=1`) & Direct-DFA `Grammar::is_token_allowed()`**:
    - Wired across DFlash2, DMTP, and `--no-drafter`.
    - Strict lossless (`--no-relax`) Schema-Guided JSON: **`467.67 tok/s`** (`+21.9%` vs `v0.3.8` `383.79`, `E[τ] 4.27 → 5.03`) on `4× V100 EN`.
    - `4× V100 KO` median **`487.20 tok/s`** (`+19.4%` vs `=0`, `E[τ] 5.20 → 5.98`); `1× V100 EN` **`244.22 tok/s`** (`+13.8%` vs `v0.3.8` `214.59`).
  - **Suffix Decoding 2.0 (`SharedSuffixPool`, `VX_SUFFIX_DRAFT=1`, `VX_DFLASH2_PRE_SUFFIX=1`)**:
    - `256K` O(1) 3-gram pool with strict bidirectional `--no-reuse` / `vx_reuse=false` privacy isolation (`build_suffix_draft_tree()`).
    - Lifts lossless `4× V100` `EN Struct` **`+15.8 tok/s`** (`705.96 → 721.77`) and `KO Struct` **`744.35 tok/s`** (`+18.0` vs `v0.3.8`).
  - **DFlash2/DMTP Low-VRAM Diet & Volta `sm_70` `m8n8k4` Q4 Kernels**:
    - Added SWA Ring KV (`kv_ring_mask`) and zero-copy pinned `host_emb` / `host_cb` (`VX_DFLASH2_HOST_EMB/CB=auto`).
    - Added auto `VX_DFLASH2_Q4=2` on squeezed offload GPUs with Volta `sm_70` `m8n8k4` FP32-accumulate `d2_q4_mma64_{swiglu,m32}_kernel`.
    - Added offload-aware `DmtpBucketEwma` (`!offload_mode` guard), same-GPU DMTP zero-copy, `l45=0` stall fix, batched `on_commit_batch` + adaptive batch slope EWMA, and `R=32/64` auto-scaling.
    - `1× V100-16GB` (`Qwen4-35B VTQ-5.1bpw`): VRAM experts **`4,285 → 4,761 (+11.1%, 9.59 GB)`**, misses **`-25.6%`** (`49.6 → 36.9/win`), `EN Code` TTFT **`352 → 304 ms`**.
    - Lifts lossless `EN Prose` **`+6.3%`** (`146.14 → 155.37 tok/s`) and `EN Code` median **`+4.3%`** (`275.91 → 287.82 tok/s`).

- **7-Mode KV Compression, Active `KvTier::Ram`, HiCache L2/L3 & Dynamic `VramBudgetPlan`**
  - **Files**: `src/kern/kv_q4.cuh`, `src/plan/vram_budget.{h,cpp}`, `src/serve/prefix_disk_cache.h`, `src/gpu/engine_impl.cuh`.
  - Added pure `sm_70`-safe **`KvMode::Q4`** (Hadamard NVFP4 + default-on TurboQuant 1-bit QJL K-cache sidecar `VX_KV_QJL=1`), **`K16V8`**, and **`K8V4`**.
  - Verified all 7 KV modes via `vx gpu-kcheck` and `vx-prefill --decode-check 8` with identical `next token` on `4× V100`.
  - Added **Lossless Active `KvTier::Ram` (`VX_KV_RAM=1`)** pinned host RAM KV spillover with zero-overhead `!has_ram` guards (`PfFa2VoltaSmem` 39,936 B preserved; `--decode-check 8` verified).
  - Added **Radix `HiCache` L2 Host RAM + L3 Persistent NVMe (`.vxp`)** (`--prefix-cache-dir`, `--prefix-cache-ram`, `--prefix-cache-max-gb`) with full model/KV/LoRA compatibility hashing.
  - Added **`VramBudgetPlan` Rung 1–5** (`VX_AUTO_VRAM_PLAN=1`, Tier 0 surplus untouched) and fixes for upstream Issues `#28`, `#29`, and `#30`.
  - Added opt-in load-time dense/head requantization (`VX_DENSE_RQ`, `VX_HEAD_RQ`, strictly rejected in `exact`/`lossless`/`reproducible`).

- **Volta `sm_70` Compute, S3 Offload & Parallel Build (`src/kern/{dense_p15,hc3_expert}.cuh`, `src/offload/*`, `CMakeLists.txt`)**
  - Split monolithic `engine.cu` into **12 No-RDC parallel CUDA translation units** (clean `sm_70` build ~`8m40s` on `-j 64`, `0` warnings under `-DVX_WERROR=ON`).
  - Added **Volta `sm_70` `m8n8k4` Fused `lm_head` + `argmax`** (`VX_FUSED_HEAD_ARGMAX=1`, template `FUSED_AM`, `kArgmaxParts=512`; exact argmax verified, `-0.19 ms/round` on `4× V100` `--lang-guard off`).
  - Added `k_route_plan` inline `shg` + quant fusion (strict `FITQ` vs `VTQ` separation), branchless `kvq8_u2_to_half8()` + GDN `float4`, and S3 `S3-FIFO`/`LRFU` eviction.
  - Added S4 prefill cache reuse (`VX_S3_PF_REUSE=1`), slot-level `ws_lend` (`VX_S3_SLOT_LEND=1`, interleaved-prefill `held > 0` safety), closed-loop waterfill, 2-phase demand pull, and `--opt-in hobbit`.
  - Added opt-in AVX2 INT8 CPU expert lane (`VX_FITQ_CPU_I8=0` default exact FP32 activations; live V100 A/B showed `+10.4%` `EN Code` median and `-34.4%` CPU wait vs lossy INT8 on non-VNNI AVX2).

- **Serving Ecosystem (`src/serve/*`, `src/lora/lora.h`, `src/kern/lora_ops.cuh`)**
  - Added **Anthropic `/v1/messages` & `/v1/messages/count_tokens`** and **Live Model Hot-Swap (`/v1/models/swap`, `vx ctl swap`)**.
  - Added **Runtime GGUF LoRA (`--lora`, `GET/POST /v1/lora`, `vx ctl lora`)** across prefill, `Engine`, and `SpecEngine` (scheduler-serialized hot-scaling + auto Radix/L2/L3 invalidation).
  - Added **`--ko-en-penalty`** unified with `LangGuardProfile`, **Top-N-Sigma (`--top-nsigma`) & Exact Lossless XTC (`--xtc-probability`, `--xtc-threshold`)**, and **Async CPU Delivery Overlap (`VX_ASYNC_OVERLAP=1`)**.
  - **Live V100 Verification**: **`ctest 11/11` (incl. `PASS 1..60`)**, **`vx gpu-kcheck` (`0` failures)**, **`vx-prefill pf-kcheck` (`0` failures)**, **`4× V100` `vx-spec check` (`33/33`, `0` failures)**.
  - Verified **`4× V100` `4K/16K` pure prefill parity (`14,505.5 / 13,718.4 tok/s`, `0` regression vs `v0.3.8`)** and `106` public `VX_*` env vars (`PASS 27`).

### 한국어 요약 (`v0.3.9` — AmpereXceed Wave 1~4 전면 백포트 · `VX_ADAPTIVE_RELAX=1` · 7모드 KV · HiCache L2/L3 · 런타임 LoRA · Anthropic API)

- **가변 완화 수락(`VX_ADAPTIVE_RELAX=1`) + 무손실 문법 점프(`VX_GRAMMAR_JUMP=1`) + Suffix 2.0**
  - VoltaXceed 기본 완화 정책(`relax=0.30/0.10`, `--no-relax` 해제)을 유지한 채, 고수락 구간(`>= 0.76`)은 엄격 `0.0` 바이패스, `[0.68, 0.76)` 점진 강화 및 연속 붕괴 백오프를 적용했습니다(`base_r`보다 절대 느슨해지지 않음).
  - 순정 `4× V100`: `EN Struct` **`702.7 → 732.1 tok/s (+4.2%)`**, `KO Struct` **`765.6 tok/s`** (`v0.3.8` 대비 `+43.7`), `EN Prose` 오탐 **0건**(`198/198` 동일 라운드).
  - 무손실 스키마 JSON: **`467.7 tok/s (+21.9%)`** (`4× EN`) / **`487.2 tok/s (+19.4% 중앙값)`** (`4× KO`) / **`244.2 tok/s (+13.8%)`** (`1× EN`).
- **메모리 · 오프로드 · 빌드 · 서빙 전면 확장**
  - 7모드 KV(`Q4` 순수 `sm_70` NVFP4+1-bit QJL / `K16V8` / `K8V4`), 무손실 활성 `KvTier::Ram`, HiCache L2 RAM + L3 NVMe(`.vxp`), `VramBudgetPlan` Rung 1~5를 통합했습니다.
  - DFlash2 `host_emb`/`host_cb` + Volta `m8n8k4` `Q4=2` 다이어트로 `1× V100` VRAM 엑스퍼트가 **`4,285 → 4,761개 (+11.1%)`**로 증가(미스 `-25.6%`, `EN Prose +6.3%`, TTFT `352 → 304 ms`)했습니다.
  - Volta `m8n8k4` 융합 `lm_head+argmax`, 12-TU No-RDC 병렬 CUDA 빌드, Anthropic `/v1/messages`, 모델 핫스왑 `/v1/models/swap`, 런타임 GGUF LoRA(`--lora`, `/v1/lora`)를 통합했습니다.
  - `--ko-en-penalty`, Top-N-Sigma/무손실 XTC, `VX_ASYNC_OVERLAP=1`을 추가하고 실기 V100 전수 검증(`ctest 11/11`, `gpu-kcheck`, `pf-kcheck`, `vx-spec check 33/33`, 프리필 무회귀)을 마쳤습니다.

---

## [0.3.8] - 2026-12-18

### All-Topology Volta `sm_70` Prefill Wave 1–3 — XOR-Swizzled `HMMA.884` QSA Indexer, 4-Stream LPT MoE, Narrow-`M` Dense & Up to `+61.6%` Pure-Stock Prefill

- **Wave 1 — Volta `HMMA.884` QSA Indexer, Register-Prefetched WY GDN, 2D `Q8_0` Dequant + Fused `EPI_SILU_DIV4`, `64 MiB` `w_cache`, `TpEpHostStaging` & `VX_PF_LASTDEAD=1`**
  - **Files**: `src/kern/pf_idx.cuh`, `src/arch/volta/pf_gdn_wy2_volta.cuh`, `src/prefill/{engine_track.cuh,pf_engine.cuh,tpep_pf_ops.{h,cu}}`, `src/core/env_registry.h`, `docs/{CLI_AND_ENV,PRECISION_MODES}.md`.
  - Ported the `128×128` XOR-swizzled `HMMA.884` QSA indexer (`pf_idx_c5_gemm_kernel`, `int2` candidates, 2 CTAs/SM) and upgraded 2-stage WY GDN (`pf_gdn_wy2_volta.cuh`, `REG:127, STACK:0`).
  - Replaced integer-division `Q8_0` dequantizers with 2D zero-division `pf_deq_q8s_{down,up}_f16_kernel`, fused `EPI_SILU_DIV4 -> x_hi`, and set FP16 `w_cache` slabs to `64 MiB` (`VX_PF_WCACHE_MARGIN_MB=512`).
  - Enabled FP16 I/O in `pf_tpep_hc_mix_sp`, reused persistent NUMA-pinned `TpEpHostStaging` buffers, and promoted lockstep-guarded `VX_PF_LASTDEAD=1` to default ON in `default`/`fast`.
  - Auto-disables `VX_PF_LASTDEAD` in `exact`/`lossless`/`reproducible`, non-terminal PP stages, or `DFlash2`/MTP tap consumers (overridable via `--pf-lastdead 0`).

- **Wave 2 — 4-Stream LPT Concurrent `cuBLAS` MoE, 2-Stage FLOP-Balanced `pipe_gu` Overlap, Zero-VRAM Ping-Pong MoE & Packed Metadata Slabs**
  - **Files**: `src/prefill/{tpep_cublas.cuh,tpep_pf_ops.cu,pf_engine.cuh}`.
  - Added shared 4-stream aux `cuBLAS` lanes (`gemm_st/h/ev/ws`) on `TpCublasDev`, packed 5-slot metadata slabs + cached `d_A`/`d_A_dn` pointer tables, and LPT 4-stream `cublasGemmBatchedEx`.
  - Added descending `nb` with 2-stage FLOP-balanced `pipe_gu` dequant/GEMM overlap and zero-extra-VRAM double-buffered `pingpong` MoE (`512 MiB` `w_dn_f16` headroom).
  - Added VRAM-tiered Volta `ideal_sel` defaults (`960 / 480 / 240` for `>= 1500 / >= 380 / < 380 MiB` free VRAM) and `cudaStreamIsCapturing` guards on `pf_fitq_cublas_moe_run` & `pf_tpep_cublas_try_f32_dense`.

- **Wave 3 — Zero-Spill Narrow-`M` FP16 & Fused `T_F32` Dense GEMM Kernels (`src/prefill/{tpep_pf_ops.h,tpep_pf_ops.cu,pf_engine.cuh}`)**
  - Added `pf_f16_narrow_m4_epi_kernel` (`54 regs, 0 B stack`) and `pf_f16_narrow_m16_epi_kernel` (`64 regs, 0 B stack`) inside `pf_tpep_cublas_prepare_x_and_gemm_locked` (`1 <= M <= 16`, `VX_PF_NARROW_M=1`).
  - Speeds up narrow Hyper-Connection / GDN projections (`-87.2 ms` on `120B` `hc_q8s_down`, `-27.5 ms` on `dense_hc_inj`).
  - Added zero-spill `pf_f32_narrow_f16x_kernel` (`#pragma unroll`, `0 B stack`) and `pf_tpep_f32_pair_f16x` (`VX_PF_F32_PAIR=1`) fusing GDN `w.alpha + w.beta` and narrow `T_F32` (`2 <= M <= 48`) on FP16 activations.

- **Verified `v0.3.8` Pure Factory-Stock 6-Configuration Prefill Gains (`README.{md,ko.md}`, `docs/BENCHMARKS.md`, `docs/OPTIMAL_SETUP_GUIDE.{md,ko.md}`)**
  - Pure factory stock (`300 W / 877.5 MHz HBM2 / <= 1,530 MHz SM`, zero env overrides, `ECC DBE = 0`, `100%` identical `next token`).
  - **All 18/18 cells (`6` topologies × `4K / 16K / 32K`) improved** (`ctest 11/11`, `-DVX_WERROR=ON` `0` warnings, `pf-kcheck` `0` failures, `C3` `sparkDash` EN+KO parity).
  - **`Qwen4-35B-A3B-KO VTQ-5.1bpw`**:
    - `1× V100-16GB PCIe` (`--opt-in pf_hi`): **`4,246.9 / 4,720.6 / 4,450.8 tok/s`** (**`+38.2% / +27.8% / +26.6%`** vs `v0.3.5`).
    - `2× V100-16GB Pure PCIe` (`TP-EP-2 --stage-link host`, `--opt-in pf_hi`): **`5,622.7 / 5,574.7 / 5,564.3 tok/s`** (**`+61.6% / +29.5% / +24.5%`** vs `v0.3.5`).
    - `4× V100-16GB NVLink 2.0` (`TP-EP-4`, `--opt-in pf_hi`): **`14,530.9 / 13,755.8 / 13,525.0 tok/s`** (**`+16.8% / +22.2% / +27.4%`** vs `v0.3.5`).
    - `4× V100-16GB NVLink 2.0` (`--mode fast`): **`14,517.8 / 15,082.1 / 15,985.7 tok/s`** (**`+25.1% (16K) / +36.6% (32K)`** vs `v0.3.6`).
  - **`Qwen3.8-Flash-Next 120B VTQ-3.4bpw`**:
    - `1× V100-16GB PCIe` (`--opt-in pf_hi`): **`1,147.9 / 1,914.8 / 1,876.5 tok/s`** (**`+0.6% / +13.5% / +12.5%`** vs `v0.3.5`).
    - `2× V100-16GB Pure PCIe` (`PP-2 --stage-link host`, `--opt-in pf_hi`): **`1,503.0 / 2,541.3 / 2,755.2 tok/s`** (**`+1.2% / +5.0% / +4.7%`** vs `v0.3.5`).
    - `4× V100-16GB NVLink 2.0` (`TP-EP-4`, `--opt-in pf_hi`): **`6,702.4 / 6,533.6 / 6,178.0 tok/s`** (**`+9.3% / +22.7% / +21.6%`** vs `v0.3.5`).
    - `4× V100-16GB NVLink 2.0` (`--mode fast`): **`6,764.3 / 7,817.8 / 7,639.3 tok/s`** (**`+46.8% (16K) / +50.4% (32K)`** vs `v0.3.5 pf_hi`).

### 한국어 요약 (`v0.3.8` — 전 토폴로지 Volta `sm_70` 프리필 Wave 1~3 전면 가속 · 6종 전 18/18 구간 향상 · 최대 `+61.6%`, `32K` `15,986 tok/s`)

- **Wave 1~3 프리필 파이프라인 전면 고도화**
  - `128×128` XOR-스위즐 `HMMA.884` QSA 인덱서(`pf_idx_c5_gemm_kernel`), 레지스터 프리페치 WY GDN(`STACK:0`), 2D 나눗셈 제거 `Q8_0` 디퀀트 + 융합 `EPI_SILU_DIV4` + `64 MiB` `w_cache` 슬랩을 적용했습니다.
  - 4-스트림 LPT 병렬 `cuBLAS` MoE + 2-스테이지 FLOP 균형 `pipe_gu` 중첩 + 무추가-VRAM 핑퐁 MoE + 5-슬롯 메타 슬랩, 영속 `TpEpHostStaging` 재사용 + 기본 활성 `VX_PF_LASTDEAD=1`(`exact`/`lossless`/`reproducible` 자동 해제)을 통합했습니다.
  - VRAM 티어별 Volta `ideal_sel`(`960/480/240`) + CUDA Graph 캡처 안전 가드, 제로-스필 협폭 `M` 밀집 GEMM(`M <= 16` FP16 및 `w.alpha+w.beta` 융합 `T_F32`)을 추가했습니다.
- **100% 공장 순정(`300 W / 877.5 MHz`, 환경변수 오버라이드 0개, `next token` 100% 일치) 표준 6종 프리필 실측 (`18/18` 전면 향상)**
  - **`Qwen4-35B VTQ-5.1bpw`**:
    - `1× PCIe` **`4,246.9 / 4,720.6 / 4,450.8 tok/s`** (`+38.2% / +27.8% / +26.6%`), `2× 순수 PCIe TP-EP-2` **`5,622.7 / 5,574.7 / 5,564.3 tok/s`** (**`+61.6% / +29.5% / +24.5%`**).
    - `4× NVLink2` `pf_hi` **`14,530.9 / 13,755.8 / 13,525.0 tok/s`** (`+16.8% / +22.2% / +27.4%`) · `--mode fast` **`14,517.8 / 15,082.1 / 15,985.7 tok/s`** (`16K/32K +25.1% / +36.6%`).
  - **`Qwen3.8-Flash-Next 120B VTQ-3.4bpw`**:
    - `1× PCIe` **`1,147.9 / 1,914.8 / 1,876.5 tok/s`** (`+0.6% / +13.5% / +12.5%`), `2× 순수 PCIe PP-2` **`1,503.0 / 2,541.3 / 2,755.2 tok/s`** (`+1.2% / +5.0% / +4.7%`).
    - `4× NVLink2` `pf_hi` **`6,702.4 / 6,533.6 / 6,178.0 tok/s`** (`+9.3% / +22.7% / +21.6%`) · `--mode fast` **`6,764.3 / 7,817.8 / 7,639.3 tok/s`** (`16K/32K +46.8% / +50.4%`).

---

## [0.3.7] - 2026-12-17

### Opt-In Pure-Korean Chat Profile (`--lang-profile ko` / `--lang-guard auto-ko-only|force-ko-only`), Quality Guides & `EN-DFlash2-B16` A/B Benchmarks

- **Opt-In Pure-Korean Chat Guard**
  - **Files**: `src/spec/lang_guard.{h,cpp}`, `src/serve/cli.cpp`, `src/cli/vx_main.cpp`, `src/spec/vx_spec_main.cpp`, `tests/plan_fixture.cpp`, `tests/serve_protocol_fixture.cpp`.
  - Added `LangGuardProfile::KoOnly` (`--lang-profile ko` / `ko-only`, shorthand `--lang-guard auto-ko-only|force-ko-only`).
  - Bans ASCII/Latin letters alongside non-Korean scripts for pure-Korean chat without affecting default `ko-en` users.
  - In `auto-ko-only`, chat-template role headers (`system` / `user` / `assistant` / `tool` after `<|im_start|>`) are skipped during prompt inspection so pure-Korean prompts stay guarded while English/code prompts auto-disarm.

- **Prominent Quality Setup Guidance & Verified Pure-Stock `EN-DFlash2-B16` A/B Benchmarks (`README.{md,ko.md}`, `docs/QUALITY_GUIDE.{md,ko.md}`, `docs/BENCHMARKS.md`)**
  - Highlighted recommended production sampling (`--temperature 0.6 --top-p 0.90 --top-k 30 --min-p 0.05 --repeat-penalty 1.0 --dry-multiplier 0.6`) and script-guard presets in READMEs & quality guides.
  - Pure factory-stock (`300 W / 877.5 MHz`) A/B results for English-specialized `DFlash2-B16` drafters distilled on `2,000` leak-free 100%-English `D2TAP02` trajectories (`vocab64k_en.txt`, `99.86%` EN coverage):
    - **`Qwen4-35B-A3B-EN-DFlash2-B16` (`4× V100 NVLink2`, `VTQ-5.1bpw`)**:
      - Default: **`806.46 tok/s`** `EN Code` (`+5.1%`, `E[τ] 10.77`), **`510.36`** `EN Free JSON` (`+12.0%`, `E[τ] 5.93`), **`374.84`** `EN Prose` (`+6.8%`), **`734.77 tok/s`** `EN Struct` (`+2.4%`).
      - Strict Lossless (`--no-relax`): `EN Code` `E[τ] 9.00 → 10.20 (+13.3%)`, `EN Prose T=0.0` `294.7 → 315.8 tok/s (+7.1%)`, `EN Free JSON T=0.7` `401.3 → 437.1 (+8.9%)`, `EN Schema-Guided JSON` `E[τ] +8.8% / +13.4%`.
    - **`VX-P6-EN-DFlash2-B16` (`Qwen3.8-Flash-Next 120B VTQ-3.4bpw`, `4+1` NVLink2)**:
      - Default: **`570.29 tok/s`** `EN Code` (`+11.2%`, **`E[τ] = 13.39`**), `EN Free JSON` median `380.9 → 402.6 (+5.7%, E[τ] 7.50 → 7.97)`, `EN Struct` median `497.3 → 518.2 tok/s (+4.2%)`.
      - Strict Lossless: `EN Code T=0.0` `E[τ] 9.33 → 10.07` (median `414.3 → 455.4 +9.9%`), `EN Schema-Guided JSON T=0.0` `288.4 → 299.0 (+3.7%)`, `EN Prose T=0.7` median `170.2 → 184.1 tok/s (+8.2%)`.

### 한국어 요약 (`v0.3.7` — 선택형 순수 한국어 대화 `--lang-guard auto-ko-only|force-ko-only` · 품질 가이드 전면 배치 · 영문 특화 `EN-DFlash2-B16` A/B 검증)

- **순수 한국어 대화용 선택 옵션 `--lang-profile ko` (`--lang-guard auto-ko-only|force-ko-only`)**
  - 기본 `ko-en` 코딩·범용 유저에게 영향을 주지 않으면서, 한국어 대화·소설·에세이 중 원치 않는 영어 혼입까지 0% 차단할 수 있는 선택 프로파일을 추가했습니다.
  - `auto-ko-only`는 `<|im_start|>user`/`assistant` 역할 헤더를 무시하며 영어/코드 질문 시 자동 해제됩니다.
- **영문 특화 `DFlash2-B16` 순정 A/B 검증 및 품질 가이드 전면 보강**
  - 누수 없는 100% 영문 2,000건 온폴리시 증류 + `vocab64k_en.txt` 자동 인식 드래프터의 순정(`300 W / 877.5 MHz`) A/B 결과를 반영했습니다.
  - 주요 성과(`Qwen4-35B` `806.46 tok/s` / `EN Free JSON +12.0%`, `Flash-Next 120B` `570.29 tok/s` `+11.2%` `E[τ]=13.39`)와 권장 품질 세팅을 README 및 [docs/QUALITY_GUIDE.ko.md](docs/QUALITY_GUIDE.ko.md)에 배치했습니다.

---

## [0.3.6] - 2026-12-17

### Unified `lossless` / `fast` Mode Presets, Acceleration Overrides (`--route-tau`, `--pf-far-*`, `--pf-lastdead`), `--lang-profile` & Pure-English 64K Draft Vocabs

- **Unified Mode Presets & Per-Option Overrides**
  - **Files (core/offload)**: `src/kern/registry.{h,cpp}`, `src/serve/selection_opts.h`, `src/offload/{loss_policy.h,moe_stage*,engine_track.cuh}`.
  - **Files (prefill/CLI)**: `src/prefill/{prefill.h,pf_engine.cuh}`, `src/multi/split_plan.cpp`, `src/cli/{vx_main,vx_gpu_cmd,vx_pf_cmd}.cpp`.
  - **Files (serve/spec)**: `src/serve/{cli,gpu_backend,sched,openai}.cpp`, `src/spec/{vx_spec_main,vx_spec_gpu}.cpp`, `src/spec/{spec_env_config,spec_step_runtime}.cuh`.
  - Added `--mode lossless` (`VX_MODE=lossless`) and `--mode fast` (`VX_MODE=fast`) alongside `default`, `exact`, and `reproducible` without altering existing defaults.
  - `--mode lossless` enforces `F32 KV`, disables all lossy kernels/features (`hc_q8`, `hc3`, `pf_hi`, `pf_far`, `pf_lastdead`, `route-tau`, `relax`), and keeps `--mode exact` strictly limited to `Precision::Exact`.
  - Admits lossless `gpu-kcheck` format-completeness kernels (`VTQ_T2..T5`, `FITQ_T2..T5`, `F16`, `BF16`) plus strict-lossless `DFlash2` (`relax=0`) under `--mode lossless`.
  - `--mode fast` bundles `pf_hi + pf_far + pf_lastdead + relax (0.30 / prose 0.10)` with individual overrides via `--no-relax`, `--relax`, `--relax-prose`, `--opt-in`, and `--disable`.
  - Added `--route-tau` (`VX_ROUTE_TAU`, dynamic MoE gate drop `w_k < tau * sum(w)` preserving top-1).
  - Added `--pf-far-topk` (`VX_PF_FAR_TOPK`), `--pf-far-near` (`VX_PF_FAR_KEEP`), and `--pf-lastdead` (`VX_PF_LASTDEAD`).
  - **Pure Factory-Stock Verification (`4× V100-SXM2-16GB NVLink 2.0`, `Qwen4-35B-A3B-KO VTQ-5.1bpw`, `300 W / 877.5 MHz`, `ECC DBE = 0`)**:
    - `--mode fast` lifts pure `vx-prefill` to **`12,052.7 tok/s`** (`16K`, `+13.2%`) and **`11,703.8 tok/s`** (`32K`, `+27.9%`).
    - With `--pf-far-topk 2 --route-tau 0.13`: up to **`14,544.4 / 13,712.4 / 13,566.4 tok/s`** (`+17.4% / +28.8% / +48.3%`, `3/3` identical `next token` vs lossless).
    - Preserves `786.9` (`EN Code`) / `554.7 tok/s` (`KO Free JSON`) decode with `0` regression on `default` / `--no-relax` (`776.7` lossless `EN Code`, `734.9` lossless `KO Struct`).

- **Global English/Latin `--lang-guard` Profiles, Hardened `auto` Mode & Pure-English 64K Draft Vocabularies**
  - **Files**: `src/spec/{lang_guard.{h,cpp},dflash2_cuda.cu}`, `src/serve/{cli,gpu_backend,openai}.{h,cpp}`, `src/core/env_registry.h`, `assets/{qwen4,qwen38fn}_en_vocab64k_ids.txt`, `docs/QUALITY_GUIDE.{md,ko.md}`.
  - Hardened `--lang-guard auto` with `trigger_ban_bits` so pasted CJK fullwidth punctuation (`【`, `】`, `《`, `》`, `，`, `。`) stays banned in output without disarming `auto`.
  - Added `--lang-profile ko-en|en|latin` (`VX_LANG_PROFILE`) and shorthand `--lang-guard auto-en|force-en|auto-latin|force-latin` (`0/68` CJK/Kana leaks across all 5 verified modes).
  - Shipped pure-English+Code+Math 64K draft vocabularies (`assets/qwen4_en_vocab64k_ids.txt` & `assets/qwen38fn_en_vocab64k_ids.txt`, **`99.86%`** EN coverage vs `97.93%` KO-64K — **`14.4×`** fewer English OOVs).
  - Auto-selected whenever `--lang-profile en|latin` or `--lang-guard auto-en|force-en` is active.
  - Exposed `--repeat-penalty` and `--dry-multiplier` defaults in `vx serve`, added a startup quality tip for unbounded 248K / `--lang-guard off`, and added bilingual guides (`docs/QUALITY_GUIDE.{md,ko.md}`).

### 한국어 요약 (`v0.3.6` — 통합 `lossless`/`fast` 모드 프리셋 · 개별 가속 오버라이드 · 글로벌 영어/라틴 `--lang-profile` & 영문 64K 어휘 · 품질 가이드)

- **통합 `--mode lossless` / `--mode fast` 및 개별 오버라이드**
  - 기존 `default`/`exact`/`reproducible` 동작을 100% 보존하면서, 원클릭 **`--mode fast`** (`pf_hi + pf_far + pf_lastdead + relax`)와 **`--mode lossless`** (`F32 KV`, 손실 커널 0개, `VTQ/FITQ` + 무손실 `DFlash2`)를 추가했습니다.
  - 개별 조절 플래그(`--route-tau`, `--pf-far-topk`, `--pf-far-near`, `--pf-lastdead`, `--no-relax`, `--relax`, `--relax-prose`)를 지원합니다.
  - `4× V100 NVLink` 순정 기준 `--mode fast`는 `16K` **`12,052.7 (+13.2%)`** · `32K` **`11,703.8 tok/s (+27.9%)`** (`--pf-far-topk 2 --route-tau 0.13` 조합 시 `4K/16K/32K` **`14,544 / 13,712 / 13,566 tok/s`, `+48.3%`**)까지 프리필을 가속합니다.
- **글로벌 영어·라틴 `--lang-profile` & 영문 64K 드래프트 어휘 · 품질 세팅 가이드**
  - `--lang-guard auto`에서 `【 】 ， 。` 전각 구두점이 가드를 해제하지 않도록 보강하고, **`--lang-profile en|latin`** (`--lang-guard auto-en|force-en`)을 추가했습니다.
  - 순수 영문+코드+수학 64K 드래프트 어휘(`assets/qwen4_en_vocab64k_ids.txt`, `assets/qwen38fn_en_vocab64k_ids.txt`, 영문 커버리지 **`99.86%`**, OOV **`14.4×` 감소**)를 번들했습니다.
  - `vx serve`에 `--repeat-penalty`·`--dry-multiplier` 기본 플래그와 외국어 혼입·조어 방지 실전 문서([docs/QUALITY_GUIDE.ko.md](docs/QUALITY_GUIDE.ko.md))를 추가했습니다.

---

## [0.3.5] - 2026-12-16

### All-Topology Volta `sm_70` Prefill & Decode Roofline Maximization — `HMMA.884` FA2, 2-Stage WY GDN, Direct-`VTQ` MoE, Sequence-Parallel `TP-EP` & `chain7` Offload MTP

- **Volta `HMMA.884` FlashAttention-2, 2-Stage Parallel WY GDN, Zero-Spill 4-Way / Fused Direct-`VTQ` MoE & Coalesced `VTQ` Dequant**
  - **Files (arch/kern)**: `src/arch/volta/{pf_flash_attn_volta,pf_gdn_wy2_volta,arch_pf_gemm_hook}.cuh`, `src/arch/portable/arch_pf_gemm_hook.cuh`, `src/kern/pf_gemm.cuh`.
  - **Files (prefill/gpu)**: `src/prefill/{tpep_pf_ops.h,tpep_pf_ops.cu,tpep_cublas.cuh,pf_engine.cuh}`, `src/gpu/engine_pf_gemm.cu`.
  - Added Volta-native `mma.sync.aligned.m8n8k4` multi-query-row GQA causal FlashAttention-2 (`pf_qsa_attn_fa2_dense_volta_kernel`).
  - Merges dense-causal `SelBlock`s at `pos < 2048` and skips QSA block selection under `--opt-in pf_hi`.
  - Added 2-stage column-decoupled parallel WY chunked GDN recurrence (`pf_gdn_volta_wy_prep_kernel` + `pf_gdn_volta_recurrence_kernel`), gated on `CX_ARCH_PACK_VOLTA` and `cc_major == 7 && cc_minor == 0`.
  - Added zero-spill 4-way SMEM weight-sharing Volta `HMMA.884` Direct-`VTQ` MoE prefill kernels (`pf_gemm_vtq_t64_4way_kernel`).
  - Added fused `pf_gemm_vtq_t64_4way_gu_silu_kernel` and prep-only `pf_fitq_silu_mul_prep_kernel` (`ubuf == nullptr`).
  - Achieves `STACK:0 / LOCAL:0`, `126–128` regs across all 6 `VTQ_T2..T5` tiers, `0-ULP` parity, halves HBM2 traffic, and lifts `512`-expert direct VTQ MoE `~1.6×` with zero extra VRAM.
  - Added SMEM-staged coalesced 128B-line `pf_deq_vtq_qp_experts_rot_f16_kernel` (`1.94×` faster, `631 GB/s` HBM2 output, `STACK:0 / REG:64`).
  - Added post-kernel-committed 256 MiB idle-VRAM FP16 dense/HC `cuBLAS` weight cache (`pf_tpep_cublas_lookup_wcache_locked` / `pf_tpep_cublas_commit_wcache_locked`, `>= 4.0 GiB` headroom, `g_pf_live_dev_count`).
  - Added FP16-output `cuBLAS` dense/HC projections (`pf_hc_up_q8s_f16_out`, `pf_dense_gemm_f16_out`) and vectorized `float4`/FP16 glue (`pf_*_f16_fused`).
  - Added `pad_align = 16` MoE alignment (`G4`/`G8` QSA Tensor Core kernels for `TP-EP-2` and `TP-EP-4`).

- **Sequence-Parallel (`SP`) `TP-EP` Prefill Collectives, 4-Stream `16`-Peer-CTA Host-Mailbox AllReduce & `8256`-Chunk `FP16` `PP` Prefill**
  - **Files**: `src/prefill/{tpep_pf_ops.cu,engine_track.cuh,pf_engine.cuh}`, `src/multi/{engine_track.cuh,multi_engine.cpp,split_plan.h,split_plan.cpp}`, `tests/plan_fixture.cpp`.
  - Implemented Sequence-Parallel (`SP`) `TP-EP` prefill HC mixing (`pf_tpep_hc_mix_sp`) and collectives (`pf_tpep_ag_mixed`, `pf_tpep_ag_ffn`).
  - Added `pf_tpep_rs_inject`, `pf_tpep_moe_combine_rs_inject`, and `pf_tpep_allgather_hyper`.
  - Uses block-scaled `INT8` / `FP16` host-PCIe and NVLink P2P wires plus `sub`-shrinking-first offload fallback (`pf_smaller_workspace(..., prefer_shrink_sub)`).
  - Scaled `TP-EP` host-mailbox decode AllReduce to 4 pipelined streams & `16` peer CTAs (`kPfHyperF16s` `FP16` `PP` host wire, persistent NUMA-pinned `h_stage[0..1]` on `Prefiller::Impl`, deferred `ws_lend_now()`).
  - Added `8256`-chunk / `4128`-sub-chunk `s7` alignment (`4K/16K/32K` + chat templates in `1/2/4` clean passes without tail sub-chunks).
  - Added `<= 4`-batch guard for 512-expert `cuBLAS` MoE (keeping tight-VRAM stages on direct `VTQ`/`FITQ` T64) and generalized `split_plan` `TP-EP`/`Hybrid` across `2×..8×` GPUs.

- **Offload `chain7`/`chain6` MTP Depth Unlocking, GPU/AVX2 `int64` Grammar Bitmasks & `DFlash2` P2P Refinements**
  - **Files**: `src/spec/{spec_env_config.cuh,spec_step_runtime.cuh,dflash2_cuda.cu,dflash2_engine.cuh,dmtp_policy.h,sampler.h}`, `src/serve/grammar.cpp`.
  - Unlocked deep `chain7` (`1× V100` `VR`) and `chain6` (`2× V100` `PP-2`) MTP windows when all non-resident experts sit in pinned DDR4 RAM (no SSD tier).
  - Lifts `120B Qwen3.8-Flash-Next` `E[τ]` from `3.98 → 7.97` (`1×16GB`) and `3.90 → 7.15` (`2×16GB PP-2`).
  - Added word-level `uint64_t` GPU/AVX2 grammar bitmask caching (`GrammarBitmask`, `ds::kWalkMaxPath` walk parity guard, grammar-aware `DFlash2` masking), lifting schema-guided JSON **`+25–40%`**.
  - Added P2P stream-owner-safe `copy_tap_to_dev_async` (`stream_dev` check) and dual-drafter (`engine2`) multi-slot `Fast-path B` tap staging.

- **Verified `v0.3.5` Pure Factory-Stock 6-Configuration Benchmark Gains (`README.md`, `README.ko.md`, `docs/BENCHMARKS.md`, `docs/OPTIMAL_SETUP_GUIDE{.md,.ko.md}`)**
  - Pure factory stock: `300.00 W` Default SXM2 TDP, `877.5 MHz` HBM2, `<= 1,530 MHz` Stock SM, `ECC DBE = 0`.
  - **`Qwen4-35B-A3B-KO VTQ-5.1bpw`**:
    - **`1× V100-16GB` (`PCIe + DDR4 Offload`)**:
      - Pure prefill `4K / 16K / 32K`: **`3,072.1 / 3,693.2 / 3,515.1 tok/s`** (**`+27.0% / +78.6% / +56.5%`** vs `v0.3.4`).
      - Lossless `T=0.0`: **`391.55 tok/s`** (`EN Code` **`291.82` `+12.2%`**, `KO Code` **`271.28` `+30.7%`**, Schema-Guided JSON **`214.59 / 227.06` `+40.0% / +29.8%`**).
      - `T=0.7` & Default: `T=0.7` **`351.90 tok/s` (`+11.3%`)**, Default **`387.74 tok/s`** (`Code 288.04`).
    - **`2× V100-16GB` (`Pure PCIe --stage-link host`, `TP-EP-2`)**:
      - Pure prefill `4K / 16K / 32K`: **`3,479.5 / 4,304.9 / 4,470.4 tok/s`** (**`+19.3% / +29.8% / +37.0%`**).
      - Lossless `T=0.0`: **`530.83 tok/s`** (`EN Code` **`529.51` `+8.4%`**, `KO Code` **`477.00` `+23.2%`**, `KO` Schema-Guided JSON **`392.37` `+28.9%`**).
      - `T=0.7` & Default: `T=0.7` **`470.52 tok/s`**, Default **`531.59 tok/s`** (`EN Code 531.14`, `KO Struct 531.25 +20.0%`).
    - **`4× V100-16GB` (`NVLink 2.0`, `TP-EP-4`)**:
      - Pure prefill `4K / 16K / 32K`: **`12,442.2 / 11,259.9 / 10,617.3 tok/s`** (**`+33.6% / +40.2% / +51.8%`** at 100% stock `877.5 MHz` clocks!).
      - Lossless `T=0.0`: **`742.02 tok/s`** (`EN Code 742.02`, `KO Code 654.58 +6.3%`, `KO` Schema-Guided JSON **`519.62` `+25.8%`**).
      - `T=0.7` & Default: `T=0.7` **`662.74 tok/s`** (`EN/KO Code 607.96 / 634.10`), Default **`787.69 tok/s`** (`E[τ] = 10.93`).
  - **`Qwen3.8-Flash-Next 120B VTQ-3.4bpw`**:
    - **`1× V100-16GB` (`PCIe + DDR4 Offload`)**:
      - Pure prefill `4K / 16K / 32K`: **`1,140.9 / 1,687.4 / 1,667.5 tok/s`** (**`+6.1% / +82.0% / +99.5%`**).
      - Decode: Lossless `T=0.0` **`178.02`** (`+42.4%`, `E[τ] = 7.97`, `EN Code 115.50 +26.0%`), `T=0.7` **`168.15`** (`+61.7%`), Default **`179.38 tok/s`** (`+46.3%`).
    - **`2× V100-16GB` (`Pure PCIe --stage-link host`, `PP-2 Offload`)**:
      - Pure prefill `4K / 16K / 32K`: **`1,484.9 / 2,420.2 / 2,630.8 tok/s`** (**`+68.6% / +69.3% / +75.9%`** vs `v0.3.4`, ~97% of PCIe Gen3 x16 switch floor at `32K`!).
      - Decode: Lossless `T=0.0` **`271.43`** (`+20.5%`, `E[τ] = 7.15`, `EN Code 179.42 +8.6%`), `T=0.7` **`248.68`** (`+20.2%`, `EN Code 188.55 +35.8%`), Default **`257.35 tok/s`** (`+14.9%`).
    - **`4× V100-16GB` (`NVLink 2.0`, `TP-EP-4` `100%` All-VRAM)**:
      - Pure prefill `4K / 16K / 32K`: **`6,131.2 / 5,324.1 / 5,078.7 tok/s`** (**`+40.6% / +84.9% / +105.0%`**).
      - Decode: Lossless `T=0.0` **`405.07`** (`EN Code 344.93`, `KO Code 336.62 +21.5%`), `T=0.7` **`382.58`** (`+17.2%`, `EN Code 346.52 +24.2%`), Default **`403.31 tok/s`** (`EN Code 377.70`, `EN Free JSON 363.64 +17.5%`).

### 한국어 요약 (`v0.3.5` — 전 토폴로지 Volta 프리필·디코드 루프라인 극대화 · 순정 `4K` `12,442 tok/s` · `120B` `32K` `+105.0%` · 단일 `1×16GB` `120B` `+42.4%`)

- **Volta `HMMA.884` FA2 · 2-스테이지 WY GDN · 제로-스필 Direct-`VTQ` MoE · 코얼레스드 `VTQ` 디퀀트 · 유휴 VRAM `cuBLAS` 캐시**
  - `pos < 2048` QSA 블록 선택을 생략하는 Volta `m8n8k4` FlashAttention-2와 2-스테이지 열-분리 병렬 WY GDN 커널(`CX_ARCH_PACK_VOLTA`, `cc == 7.0` 엄격 게이팅)을 추가했습니다.
  - 전 6개 `VTQ_T2..T5` 티어 `STACK:0 / LOCAL:0` 4-way SMEM 가중치 공유 및 융합 `Gate+Up+SiLU` Direct-`VTQ` 프리필 커널(`~1.6×` 가속, 추가 VRAM `0 B`), SMEM 스테이징 128B 코얼레스드 `VTQ` 디퀀타이저(`1.94×`, `631 GB/s`)를 통합했습니다.
  - `>= 4.0 GiB` 여유 VRAM 보장·커널 성공 후 커밋되는 256 MiB 슬랩 기반 FP16 `cuBLAS` 가중치 캐시 및 `G4`/`G8` QSA 텐서 코어 커널을 통합했습니다.
- **시퀀스 병렬(`SP`) `TP-EP` 프리필 집합통신 · 4-스트림 `16`-CTA 호스트 AllReduce · `8256`/`4128` 청크 `FP16` `PP` 프리필**
  - INT8/FP16 호스트·NVLink `SP` 집합통신과 `sub` 우선 축소 오프로드 워크스페이스 폴백, `Prefiller::Impl` 영속 NUMA 고정 `h_stage[0..1]` 캐시 및 프리필 후 병렬 `ws_lend_now()` 지연을 적용했습니다.
  - 512-전문가 타이트 VRAM `cuBLAS` 멀티배치(`<= 4`) 가드, `4K / 16K / 32K` + 템플릿 프롬프트를 꼬리 서브청크 없이 `1 / 2 / 4` 패스로 처리하는 `8256`/`4128` 정렬 및 블록 스케일 `FP16` `PP` 호스트 와이어를 적용했습니다.
- **오프로드 `chain7`/`chain6` MTP 깊이 해금 · GPU/AVX2 `int64` 문법 비트마스크 · `DFlash2` P2P 안전성 강화**
  - 고정 DDR4 RAM 오프로드(`VR`) 시 `chain7`(`1× V100`)/`chain6`(`2× V100 PP-2`) 깊이를 해금해 `120B` `E[τ]`를 `3.98 → 7.97`로 2배 끌어올렸고, `uint64_t` 문법 비트마스크 캐싱으로 JSON Schema 유도 생성을 `+25~40%` 가속했습니다.
- **100% 공장 순정(`300.00 W` 기본 SXM2 TDP, `877.5 MHz` HBM2, `<= 1,530 MHz` 순정 SM, `ECC DBE = 0`) 표준 6종 실측 성과**
  - **`Qwen4-35B-A3B-KO VTQ-5.1bpw`**:
    - `1× PCIe`: 프리필 **`3,072.1 / 3,693.2 / 3,515.1 tok/s`** (`+27.0% / +78.6% / +56.5%`), 무손실 **`391.55`** (`Code 291.82 +12.2%`, 스키마 JSON `+40.0%`).
    - `2× 순수 PCIe TP-EP-2`: 프리필 **`3,479.5 / 4,304.9 / 4,470.4 tok/s`** (`+19.3% / +29.8% / +37.0%`), 무손실 **`530.83`** (`Code 529.51`) / 기본 **`531.59 tok/s`**.
    - `4× NVLink2 TP-EP-4`: 프리필 **`12,442.2 / 11,259.9 / 10,617.3 tok/s`** (`+33.6% / +40.2% / +51.8%`), 무손실 **`742.02`** / 기본 **`787.69 tok/s`** (`E[τ] = 10.93`).
  - **`Qwen3.8-Flash-Next 120B VTQ-3.4bpw`**:
    - `1× PCIe`: 프리필 **`1,140.9 / 1,687.4 / 1,667.5 tok/s`** (`16K/32K +82.0% / +99.5%`), 무손실 **`178.02`** (`+42.4%`, `Code 115.50 +26.0%`) / `T=0.7` **`168.15`** (`+61.7%`) / 기본 **`179.38 tok/s`** (`+46.3%`).
    - `2× 순수 PCIe PP-2`: 프리필 **`1,484.9 / 2,420.2 / 2,630.8 tok/s`** (`+68.6% / +69.3% / +75.9%`), 무손실 **`271.43`** (`+20.5%`) / `T=0.7` **`248.68`** (`+20.2%`) / 기본 **`257.35 tok/s`**.
    - `4× NVLink2 TP-EP-4`: 프리필 **`6,131.2 / 5,324.1 / 5,078.7 tok/s`** (`+40.6% / +84.9% / +105.0%`), 무손실 **`405.07`** / `T=0.7` **`382.58`** (`+17.2%`) / 기본 **`403.31 tok/s`**.

---

## [0.3.4] - 2026-12-15

### `VTQ 1.0` Direct-`HMMA.884` & `S3` `QP` Offload, Zero-VRAM Grouped `cuBLAS` / `4128` Prefill, `3-Peer`/`RSAG` `LL16` AllReduce & `1,002.26 tok/s` Showcase

- **Native `VTQ 1.0` (`VTQ_T2..T5`, GGUF Types `64..69`) Volta `sm_70` Direct-`HMMA.884` & `S3` `8×128` Quadpair (`QP`) Offload Runtime**
  - **Files**: `src/quant/vtq.h`, `src/kern/{vtq_kernels,vtq_direct}.cuh`, `src/offload/{cpu_kernels.{h,cpp},cpu_lane.{h,cpp},moe_stage_gpu.cuh,moe_stage_host.cuh}`, `tests/quant_30fmt_fixture.cpp`.
  - Added GGUF v3 runtime support and register-codebook Direct-`HMMA.884` (`mma.sync.aligned.m8n8k4`) Tensor Core MoE kernels.
  - Covers all 6 **[VTQ 1.0](https://github.com/wjsghk7664/VTQ)** tiers (`VTQ_T2`, `VTQ_T2P5`, `VTQ_T3`, `VTQ_T3P5`, `VTQ_T4`, `VTQ_T5`).
  - Achieved `0-ULP` FP16 decode/prefill parity on `Qwen4-35B-A3B` (`n_ff = 512`) and `< 1e-3` max relative error across `128`-col / `8`-row shapes up to `R = 512` (`kMaxCells = 5,120`, `42.2 KB` SMEM, `0` stack spill).
  - Implemented bit-exact (`memcmp == 0`) `8×128` Quadpair (`QP`) Super-Tile CPU readers across `Scalar`, `AVX2`, and `AVX-512` (`Accum::F64`, `F32D`, `F32`, `0.00 GB` `down_cc` RAM overhead).
  - Added alignment-safe `vtq_qp_unpack_blk_dev` staging in `S3` GPU `fallback_loop`, unlocking Volta `HMMA.884` `vtq_direct` decode & `QP` prefill alongside 8-wide AVX2 `int8` CPU lanes on `1×/2×` PCIe offload.

- **Zero-Extra-VRAM `PfWorkspace`-Shared `cuBLAS` Grouped MoE Prefill, `4128` 1-Pass `TP+EP` Chunk Promotion & 3-Stream `FP16` PCIe AllGather**
  - **Files**: `src/prefill/{tpep_pf_ops.h,tpep_pf_ops.cu,pf_engine.cuh}`.
  - Added `PfFitqCublasExtWs` borrowing lifetime-disjoint `PfWorkspace` buffers (`PG.h`, `gbuf+ubuf`, `PB.h`, `PG.sum`) with zero duplicate activation VRAM and async `cudaEventRecord` metadata overlap.
  - Added density-aware multi-batch gating (`allow_multibatch` on `EP=1` `256`-expert offload while keeping zero-sync `pf_gemm_vtq_t64_kernel` on `512`-expert `Flash-Next`).
  - Promoted `TP+EP` prefill to single-pass `chunk = 4128` (`4K` without 2-pass split, `360 MiB` `cuBLAS` reserve) and overlapped `2× Pure PCIe` `--stage-link host` `FP16` AllGather across 3 streams (`S = 4` slices).

- **`3-Peer` 1-Stage & 2-Phase `RSAG` NVLink2 `LL16` AllReduce + Multi-Token Tensor Core Hyper-Connections**
  - **Files**: `src/arch/volta/`, `src/multi/`, `src/spec/`, `tests/plan_fixture.cpp` (PASS 32).
  - Implemented 1-stage `288`-thread `3-peer` NVLink2 `LL16` AllReduce (`R <= 60`) and fence-free `128`-CTA 2-phase FP16 `RSAG` AllReduce (`R >= 64`) with symmetric FP16 rounding (`__half2float(__float2half_rn(...))`).
  - Preserved exact FP32 fallback under `Mode::Exact`, `Mode::Reproducible`, `--check-invariance`, host-mailbox, or non-full-mesh P2P (deferring CUDA Graph capture until peer links validate).
  - Added 1-pass `8-tokens-per-MMA` L2-resident Volta Tensor Core Hyper-Connection kernels (`VX_VTQ_HC_MT`, `VX_HC_MT_HI`) and high-batch `R >= 64` 1-pass dense GEMM (`VX_PF_HI_DENSE64`).

- **Dual-GPU `DFlash2-B16` Asynchronous Lookahead, 64-Slot Sharding & Zero-Env Volta Defaults**
  - **Files**: `src/spec/dflash2_engine.cuh`, `src/core/env_registry.h`, `scripts/vx_pull.py`, `docs/CLI_AND_ENV.md`.
  - Added `worker2` (`VX_DFLASH2_DEVICE2`) async bonus-token lookahead for `C = 1` bursts (`E[τ]` up to `11.59`).
  - Added `50/50` dual-GPU batch sharding up to `64` slots (`kMaxBatchReqs = 64`, `kMaxBatchRows = 1,024`) with RAII guards.
  - Promoted Volta `VTQ` Direct-`HMMA`, `3-peer` NVLink2 `LL16`, `VX_DFLASH2_BLOCK=16`, and Dual-GPU solo lookahead to out-of-the-box defaults (zero `VX_VTQ_*` exports required; `=0` opt-outs preserved).
  - Expanded `kPublicEnvVars` to 69 lockstep-verified variables and added all 14 `qwen4-vtq-{2.2..5.1}bpw` & `flash-vtq-{2.2..5.1}bpw` presets to `vx pull --list`.

- **Verified `v0.3.4` V100 Benchmarks & Global Launch Documentation (`README.{md,ko.md}`, `docs/SHOWCASE_QWEN4_1000TOK_V100{.md,.ko.md}`, `docs/OPTIMAL_SETUP_GUIDE{.md,.ko.md}`, `docs/BENCHMARKS.md`)**
  - **100% Pure Factory Stock (`300 W` SXM2 TDP, `877.5 MHz` HBM2, `<= 1,530 MHz` Stock SM, `ECC DBE = 0`) — Canonical 6-Config `VTQ 1.0` Baseline**:
    - **`Qwen4-35B-A3B-KO VTQ-5.1bpw`**: `1× PCIe` **`388.56`** (`2,418.8` `4K`); `2× Pure PCIe TP-EP-2` **`505.94` / `520.76`** (`3,315.7` `16K`); `4× NVLink2` **`741.64` / `766.53 tok/s`** (`4K/16K/32K` `9,311.3 / 8,031.1 / 6,993.6`).
    - **`Qwen3.8-Flash-Next 120B VTQ-3.4bpw`**: `1× PCIe` **`125.00`** (`1,075.6` `4K`); `2× Pure PCIe PP-2` **`225.18`** (`1,495.9` `32K`); `4× NVLink2` (`0`-miss) **`398.47` / `396.63 tok/s`** (`4K/16K/32K` `4,360.5 / 2,879.8 / 2,477.2`).
    - **`6× V100` (`4+2`) Pure-Stock Showcase (`Qwen4 VTQ-5.1bpw`, `300 W / 877.5 MHz`)**: **`797.67 tok/s`** default / **`748.34`** (`4+1`) & **`745.71 tok/s`** (`4+2`) strict lossless (`9,297.7 tok/s` `4K` prefill).
  - **`volta-doctor` Zero-Flash Clock-Tuned (Within Factory `300 W` SXM2 TDP, Stock VFE Voltage, Zero-SBE HBM2 `1,053–1,107 MHz`, `ECC DBE = 0`)**:
    - Single-stream (`C = 1`) Default: **`1,002.26 tok/s`** (`Median 1,002.20`, 3/3 reps `[1,002.26, 1,001.15, 1,002.20] tok/s`, `E[τ] = 11.59`, `TTFT = 62.0 ms`).
    - 100% Strict Lossless (`--no-relax`, 1:1 `256/256` `sample_token_ids` parity vs `--draft 0`): **`886.28 tok/s`** EN Code / **`872.72 tok/s`** KO Structured.
    - `T = 0.7` Strict Lossless: **`804.50 tok/s`** KO Structured / **`768.62`** EN Structured / **`763.28`** EN Code.
    - Standalone `vx-prefill` (`--opt-in pf_hi`): **`10,148.6 tok/s`** (`4K`, `0.404 s`) · **`8,699.7 tok/s`** (`16K`) · **`8,537.0 tok/s`** (`32K`).
  - Separated English & Korean showcase/optimal setup guides, replaced `"P6"` shorthand in prose with **`Qwen3.8-Flash-Next`**, and updated recipes to public [`volta-doctor`](https://github.com/wjsghk7664/volta-doctor) CLI commands within `300 W` TDP.

### 한국어 요약 (`v0.3.4` — `VTQ 1.0` Direct-`HMMA.884` & `S3 QP` 오프로드 · 무추가-VRAM Grouped `cuBLAS` / `4128` 프리필 · `3-Peer` `LL16` · `1,002.26 tok/s` 쇼케이스)

- **`VTQ 1.0` (`VTQ_T2..T5`, GGUF 타입 `64..69`) Volta `sm_70` Direct-`HMMA.884` 및 `S3` `8×128` Quadpair (`QP`) 오프로드 커널**
  - 전 6종 `VTQ` 포맷의 레지스터 코드북 직결 텐서 코어 커널(`Qwen4-35B` `n_ff = 512` `0-ULP` 정합성, 일반 형상 `R <= 512` `< 1e-3` 상대오차)과 비트-완전 일치(`memcmp == 0`) `QP` 슈퍼타일 CPU 리더(`Scalar`/`AVX2`/`AVX-512`, 추가 `down_cc` RAM `0.00 GB`)를 구현했습니다.
  - `S3` GPU `fallback_loop` `vtq_qp_unpack_blk_dev` 언스위즐링으로 `1×/2×` PCIe 오프로드에서도 Volta 텐서 코어 `vtq_direct`와 8-와이드 AVX2 `int8` CPU 레인이 동시 동작합니다.
- **무추가-VRAM `PfWorkspace` 공유 `cuBLAS` Grouped MoE 프리필 · `4128` 1-패스 `TP+EP` 청크 승격 · 3-스트림 `FP16` PCIe AllGather**
  - `PfWorkspace` 수명 분리 버퍼 재활용, 토큰 밀도 기반 적응형 멀티배치 게이팅, `4K` 단일 패스(`chunk = 4128`) 승격, 3-스트림 `FP16` 호스트 AllGather 파이프라이닝으로 전 토폴로지 `vx-prefill`을 가속했습니다.
- **`3-Peer` 1-스테이지 / 2-페이즈 `RSAG` NVLink2 `LL16` AllReduce · 듀얼 GPU `DFlash2-B16` 비동기 룩어헤드 · 무설정 기본값**
  - 4-GPU NVLink2 메시 감지 시 `3-peer` `LL16` AllReduce, `VTQ` Direct-`HMMA`, `VX_DFLASH2_BLOCK=16`, 듀얼 드래프터 솔로 룩어헤드가 환경변수 없이 자동 활성화되며, `vx pull`에 `qwen4-vtq-*` 및 `flash-vtq-*` 14종 프리셋이 추가되었습니다.
- **실기 검증 성과 (공장 순정 `300 W` SXM2 TDP 내, `ECC DBE = 0`)**
  - **100% 공장 순정 클럭 (`300 W` 기본 TDP, `877.5 MHz` HBM2, `<= 1,530 MHz` 순정 SM, 표준 6종 `VTQ 1.0` 기준)**:
    - **`Qwen4-35B-A3B-KO VTQ-5.1bpw`**: `1× PCIe` **`388.56`** (`4K` `2,418.8`), `2× 순수 PCIe` **`505.94` / `520.76`** (`16K` `3,315.7`), `4× NVLink2` **`741.64` / `766.53 tok/s`** (`9,311.3 / 8,031.1 / 6,993.6`).
    - **`Qwen3.8-Flash-Next 120B VTQ-3.4bpw`**: `1× PCIe` **`125.00`** (`4K` `1,075.6`), `2× 순수 PCIe` **`225.18`** (`32K` `1,495.9`), `4× NVLink2` **`398.47` / `396.63 tok/s`** (`4,360.5 / 2,879.8 / 2,477.2`).
    - **`6× V100` (`4+2`) 순정 쇼케이스 (`300 W / 877.5 MHz`)**: 기본 **`797.67 tok/s`** · 엄격 무손실 **`748.34`** (`4+1`) / **`745.71 tok/s`** (`4+2`).
  - **`volta-doctor` 무플래싱 클럭 튜닝 (공장 순정 `300 W` TDP 내 Zero-SBE HBM2 `1,053–1,107 MHz`)**:
    - 단일 스트림(`C = 1`) 기본 **`1,002.26 tok/s`** (`E[τ] = 11.59`, 3회 연속 `> 1,001 tok/s`), **100% 엄격 무손실(`--no-relax`) `886.28` (EN Code) / `872.72 tok/s` (KO Struct)**, **`T = 0.7` 무손실 `804.50 tok/s` (KO Struct)**.
    - 순수 `vx-prefill` **`4K` `10,148.6` · `16K` `8,699.7` · `32K` `8,537.0 tok/s`** 달성 및 영문/한국어 쇼케이스·최적 조합 가이드 문서 분리 완료.

---

## [0.3.3] - 2026-12-12

### Full 6-Format `int8`-Bias Dual-Row AVX2 `FITQ-128` CPU Expert Lane (`19.1×–27.5×`), `Qwen4` Popularity Asset, Mixed-Quant `ws_carve`/`ws_lend` & Offload Auto-Tuning

- **All-6-Format `int8`-Bias Dual-Row AVX2 Rotated-Activation `FITQ-128` CPU Expert Lane**
  - **Files**: `src/offload/cpu_kernels.cpp`, `src/offload/moe_stage_host.cuh`, `tests/quant_30fmt_fixture.cpp`, `tests/plan_fixture.cpp` (PASS 37).
  - Implemented branchless 8-wide AVX2/FMA/F16C rotated-activation kernels (`R_128^T R_128 = I_128`) covering all 6 GGUF FITQ formats (`FITQ_T2`, `FITQ_T2P5`, `FITQ_T3`, `FITQ_T3P5`, `FITQ_T4`, `FITQ_T5`).
  - Uses 1-instruction `int8_t` bias subtraction (`_mm256_sub_epi8` + `_mm256_cvtepi8_epi32`) and dual-row execution (`fitq_dot_row2_avx2` pairing `gate+up` & adjacent `down` rows to halve L1d loads & double ILP).
  - Preserves `T=1 vs T=5` bit invariance (`inv = 0`) and zero OOB reads under ASan/UBSan (`nrows=17`, `R=5`).
  - **Single-Core EPYC Microbenchmark (`H=2560, nn=128`, vs Scalar)**:
    - `FITQ_T2` `5,224.4 → 189.9 us` (**`27.51×`**, `T=4` `44.1 us/64n/row`), `FITQ_T2P5` `4,714.3 → 206.3 us` (**`22.85×`**), `FITQ_T3` `4,925.5 → 208.9 us` (**`23.58×`**).
    - `FITQ_T3P5` `5,644.5 → 230.0 us` (**`24.54×`**, `T=4` `51.5 us/64n/row`, `4.32 GB/s/core`), `FITQ_T4` `5,559.2 → 237.9 us` (**`23.37×`**, `T=4` `50.4 us`, `5.03 GB/s/core`).
    - `FITQ_T5` `5,514.4 → 289.0 us` (**`19.08×`**, `T=4` `54.5 us`, `5.78 GB/s/core`).
  - **Smart Hybrid Offload Gating (`src/offload/moe_stage_host.cuh`)**:
    - Unlocks Window-0 hybrid CPU+PCIe `WaterFill` (`chunk_us0_layer = 180.0 us`) when x86 AVX2/AVX-512 FITQ kernels are active & aligned.
    - Preserves Issue #25 `2400.0 us` + `tcpu_c1_layer = 0` scalar guard under `VX_CPU_ISA=scalar`, `Accum::F64`, non-x86 hosts, or unaligned shapes.

- **Empirical `Qwen4-35B-A3B` Popularity Asset (`assets/qwen4_popularity.txt`, `src/serve/gpu_backend.cpp`, `src/spec/vx_spec_gpu.cpp`, `.github/workflows/ci.yml`, `docs/{MODELS,ARCHITECTURE}.md`)**
  - Bundled `assets/qwen4_popularity.txt` (`40L × 256E = 10,240` empirical routing counts from `sparkDash` EN + `sparkDash-KO`; top-15% covers `57.6%`, top-25% `73.0%`).
  - Auto-resolved across `vx serve`, `vx bench`, `vx-spec`, and verified in CI `cmake --install`.

- **Zero-Static-Slot & Mixed-Quant `ws_carve`/`ws_lend`/`grow_after_capture`, Single-Stage cuBLAS Margin & Memory Guards**
  - **Files**: `src/offload/{moe_stage_host,moe_stage_numa,engine_track}.cuh`, `src/gpu/{engine.h,engine_impl.cuh}`, `tests/{close,plan}_fixture.cpp`.
  - Rewrote `ws_carve()` to weight lent slots by each size class's RAM-backed expert bytes (fixing `n_slots == 0` / `arena_bytes == 0` starvation on `FITQ-3.7/5.1bpw` & `UD-Q4_K_XL`).
  - Added Pass-2 greedy tail packing, descending `p_use` top-up of empty lent slots after prefill, `uniform_prior` tie-breaking, and `has_future_dynamic` matching `grow_after_capture()`.
  - Raised single-stage `<= 18 GiB` default `grow_margin_mb` (`0.0 → 64.0 MB`, protecting cuBLAS scratch on `V100-16GB` / `Titan V 12GB`) and added `bytes == 0` guards in `st_pool_free()` / `host_pool_free()`.
  - Synced `wddm_proc_cap_bytes()` (`0.865` default + `VX_WDDM_CAP_FRAC`) and Windows direct 256 MiB chunk pinning.

- **Offload `DFlash2`/`DMTP` Auto-Tuning, Batched `ple_ahead_nodes` Fix & Strict `allow_dflash2` Mode/MTP Gating**
  - **Files**: `src/spec/{spec_engine.h,spec_env_config.cuh,spec_step_runtime.cuh,vx_spec_gpu.cpp}`, `src/serve/gpu_backend.cpp`.
  - Unlocked single-pass parallel `DFlash2`/`DMTP` draft depth on single-GPU offload cards (`auto_draft_nodes = min(block_size - 1, cap_nodes)`).
  - Bypasses sequential-MTP `DepthRule::default_16g()` while preserving `v0.3.2` Fix #3 `--parallel pp` behavior.
  - Moved `s3:reserve_extra_mb` / `<= 13.5 GB` `s3:reserve_gb` after `resolve_kv_budget()` and fixed batched `DFlash2` `ple_ahead_nodes(sq, out[i], 0)` (previously `static_cast<int>(i)` skipped `i > 0`).
  - Enforced `SpecConfig::allow_dflash2` + `Mode::Default / !require_batch_invariance / !verify` + `!is_dmtp` `!mtp` safety invariants across `vx-serve` and `vx-spec`.

- **Verified `v0.3.3` Pure Stock (`877.5 MHz`) Single-Card `1× V100-SXM2-16GB` Offload Breakthrough (`docs/BENCHMARKS.md §1.6`)**
  - Verification: `ECC DBE = 0`, `0` skipped chunks, `0` late writes, `CTest 11/11 PASS` (Host/ASan/Volta), Round-2 Audit `P0=0, P1=0`.
  - **`Qwen4-35B-A3B` `FITQ-4.2bpw` (`21.6 GB` on `1× V100-16GB`, Pure Stock `877.5 MHz`)**:
    - `DFlash2` Lossless (`--no-relax`): EN Struct **`361.92` (`T=0.0`) / `349.72` (`T=0.7`)** (`E[τ]=7.65/7.81`, TTFT `129 ms`, **`+47.0% / +47.6%`** vs `v0.3.2` `246.26 / 237.00`).
    - `DFlash2` Lossless domains: KO Struct **`332.83 / 322.49`** (`E[τ]=7.97`, **`+35.4% / +36.3%`**), KO Code **`268.29 / 240.18`** (`+25.2%`), EN/KO JSON Guided **`179.96 / 187.54 tok/s`** (`+21.2% / +25.5%`).
    - `DFlash2` Full-Accel (`--relax 0.30`): EN Code **`275.33`**, KO JSON **`249.61`**, EN Prose **`183.56 tok/s`**.
    - `DMTP-v4` Lossless (`1×16GB`, zero aux GPU): EN Struct **`320.57`**, KO Struct **`291.28`**, KO JSON Guided **`189.37 tok/s`** (`+26.7%` vs `v0.3.2`).
    - Raw & `@emb`: Raw (`T=1`) `86.50 →` **`89.84–90.69 tok/s`** (`+3.9%–+4.8%`); `@emb` Lossless EN Struct **`258.95`** (`+5.2%`), EN Prose **`167.10 tok/s`**.
  - **`Qwen3.8-Flash-Next` (`FITQ-3.4bpw` `55 GB` & `FITQ-3.7bpw` `60.1 GB` on `1× V100-16GB`, Pure Stock `877.5 MHz`, 100% Lossless)**:
    - **Default Serving (`--slots 8 --ctx 8192`) Same-GPU A/B (`v0.3.2` `scalar` vs `v0.3.3` AVX2 `T3P5`, `chunk 115.9 us`, `CPU 47% || PCIe 53%`, `ewma 71.8 → 42.9 ms` `+67.2%`)**:
      - EN Code `49.11 →` **`79.68 tok/s`** (`+62.2%`, TTFT `1.82×`), KO Code `49.43 →` **`76.27`** (`+54.3%`), KO JSON `53.53 →` **`77.83`** (`+45.4%`), KO JSON Guided `50.45 →` **`73.14`** (`+45.0%`).
      - EN JSON `57.87 →` **`81.53`** (`+40.9%`), EN Prose `44.63 →` **`61.02`** (`+36.7%`), EN Struct `88.26 →` **`109.41 tok/s`** (`+24.0%`, TTFT `1,051 → 592 ms`).
    - **Single-User (`--slots 1 --ctx 4096`) Same-GPU A/B**:
      - Lossless: EN Struct **`120.07`** (`T=0.7` `114.60`), KO Code **`96.24`** (`+22.2%`), EN Code **`93.12`** (`+18.2%`, `T=0.7` `93.19`), EN Prose **`78.09 tok/s`** (`+16.3%`).
      - Lossless JSON & TTFT: EN/KO JSON **`97.37 / 93.69`** (`+11.9% / +16.1%`), EN/KO JSON Guided **`85.76 / 86.36`** (`+8.2% / +14.3%`), TTFT **`876 → 489 ms` (`1.79×`)**.
      - Full-Accel (`--relax 0.30`): EN Struct **`120.07`**, KO Code **`97.75`**, EN JSON **`99.59`**, EN Prose **`87.59 tok/s`**.
    - **`Qwen3.8-Flash-Next FITQ-3.7bpw` (`60.1 GB`, mixed `T3P5+T4`)**: `chunk 135.1 us`, `CPU 49.6% || PCIe 50.4%`, `ws_lend 1,757 slots (3.91 GB)`.
      - EN Struct **`113.93`**, KO Code **`92.70`**, KO JSON **`92.91`**, KO Prose **`74.40 tok/s`**!

### 한국어 요약 (`v0.3.3` — 전 6종 `int8`+듀얼-로우 AVX2 `FITQ` CPU 레인 `27.5×` · `Qwen4` 인기도 · 오프로드 `DFlash2`/`DMTP` 대도약)

- **전 6종 `FITQ_T2..T5` 무분기 8-와이드 `int8`-바이어스 + 듀얼-로우 AVX2 회전-활성화 CPU 커널 (`cpu_kernels.cpp`, `moe_stage_host.cuh`)**
  - 전 6종(`T2/T2P5/T3/T3P5/T4/T5`) 모두 1명령 `int8` 바이어스(`_mm256_sub_epi8` + `_mm256_cvtepi8_epi32`)와 듀얼-로우(`gate+up`, `down` 2행 동시)로 구현해 단일 EPYC 코어 **`19.08×~27.51×` 가속**.
  - 세부 수치: `FITQ_T3P5` `24.54×` (`115.0 us/64n`, `T=4` `51.5 us`), `FITQ_T4` `23.37×`, `FITQ_T5` `19.08×`, `T=1 vs T=5` `inv=0`, 0-패딩 `nrows=17 / R=5` ASan 무오류.
  - AVX2 활성 시 윈도우 0부터 CPU+PCIe 병렬 `WaterFill` (`chunk_us0_layer = 180 us`)을 즉시 해금하고, `VX_CPU_ISA=scalar`/`Accum::F64`/비-x86에서는 이슈 #25 안전 가드(`2400 us` + `tcpu_c1_layer = 0`)를 유지합니다.
- **`Qwen4-35B-A3B` 인기도 자산(`assets/qwen4_popularity.txt`) · 혼합 양자화 `ws_carve`/`ws_lend` · 오프로드 `DFlash2`/`DMTP` 자동 튜닝**
  - `1×16GB` 단일 카드 `grow_margin_mb = 64 MB` cuBLAS 보호, 혼합 양자화 `ws_carve`/`ws_lend` 2-패스 배분, 배치 단독 `DFlash2` `ple_ahead_nodes` 인덱스 버그 수정.
  - `--no-drafter`/`exact`/`reproducible`·`!mtp` `DMTP` 엄격 게이팅 및 단일 카드 오프로드 `DFlash2`/`DMTP` 드래프트 깊이 해금을 반영했습니다.
- **순정 `877.5 MHz` 단일 `1× V100-16GB` 오프로드 실측 성과 (`ECC DBE = 0`, `CTest 11/11 PASS`, 2라운드 독립 감사 `P0=0, P1=0`)**
  - **`Qwen4 4.2bpw` (`1×16GB` 오프로드)**:
    - `DFlash2` 무손실: EN Struct **`361.92 / 349.72 tok/s`** (`T=0.0/0.7`, `E[τ]=7.65/7.81`, `v0.3.2` 대비 **`+47.0% / +47.6%`**), KO Struct **`332.83 / 322.49`** (`+35.4%`), KO Code **`268.29`** (`+25.2%`), KO JSON Guided **`187.54`** (`+25.5%`).
    - 풀가속 EN Code **`275.33`** · KO JSON **`249.61`**; 보조 GPU 없는 **`DMTP-v4` 무손실** **`320.57` EN / `291.28` KO / `189.37` KO JSON Guided**!
  - **`P6 FITQ-3.4bpw` (`55 GB` @ `1×16GB`) 동일 GPU A/B**:
    - 기본 서빙(`slots=8, ctx=8192`, `chunk 115.9 us`, `CPU 47% || PCIe 53%`): EN Code **`+62.2%`** (`49.1→79.7`), KO Code **`+54.3%`** (`49.4→76.3`), KO JSON **`+45.4%`** (`53.5→77.8`), EN Struct **`+24.0%`** (`88.3→109.4`), 윈도우 처리량 **`+67.2%`**.
    - 단일 사용자(`slots=1, ctx=4096`): EN Struct **`120.1`**, KO Code **`96.2`** (`+22.2%`), EN JSON **`97.4`**, TTFT **`1.79×` 단축** (`876→489 ms`); 혼합 양자화 **`P6 FITQ-3.7bpw` (`60.1 GB`) `113.9 / 92.7 / 92.9 tok/s`** 달성!

---

## [0.3.2] - 2026-12-11

### 6 Multi-GPU & FITQ P1 Bug Fixes + Complete Pure-Stock (`877.5 MHz`) All-Topology Benchmark Baseline (243 Runs)

- **Fix #1 — Issue #25 FITQ-128 Multi-GPU Offload Scalar CPU Trap (`src/offload/{moe_stage_host.cuh,sched.h,sched.cpp}`, `tests/plan_fixture.cpp` PASS 37)**
  - Fixed a P1 regression where `FITQ-128` (`58..63`) multi-GPU PP offload routed misses onto scalar CPU (`chunk 2400 us`), collapsing decode to `~16 tok/s` (`2× V100-32GB` `P6 FITQ-3.7bpw`).
  - Added format-aware `!any_fitq_layer` gating on `AllCpu` + per-layer `chunk_us0_layer = 2400.0` (`cpu util 0.00`, `split: 0 0 0 0`).
  - Restores PCIe-link GPU execution (**`5.7×`** on `2× V100-32GB` KO prose `16 → 91.3 tok/s`; `115–249 tok/s` across `1×16G..16+16+32G`).

- **Fix #2 — Odd-Rank (`3×` NVLink) Pure-EP `--parallel tp_ep` S4 Prefill Crash (`src/prefill/pf_engine.cuh`, `src/spec/spec_step_runtime.cuh`)**
  - Fixed S4 prefill failure on odd-rank pure-EP groups (`3× V100 NVLink`, `--parallel tp_ep`), passing `4/4` `Qwen4 4.2/5.1bpw` `4K/16K/32K` sweeps (`0 failure(s)`).
  - `pf_hi` `4K/32K`: **`4,738.1 / 4,301.1 tok/s`** (`4.2bpw`) and **`4,710.7 / 4,276.0 tok/s`** (`5.1bpw`).

- **Fix #3 — `VX_DFLASH2_MODEL` Silently Skipping Embedded MTP on `--parallel pp` (`src/serve/gpu_backend.cpp`)**
  - Fixed `gpu_backend.cpp` silently dropping `@embedded` MTP when `VX_DFLASH2_MODEL` was set for `--parallel pp` (where standalone DFlash2 is unsupported).
  - Restores `PP` speeds: `Qwen4 4.2bpw` `3× PP-3` **`388.73`**, `16+32G PP-2` **`323.44`**; `5.1bpw` `2×16G PP-2` **`317.21 tok/s`**.

- **Fix #4 — Exact `hc_q8` Dense Accounting Eliminating Silent `TP+EP` / `Hybrid` RAM Spills (`src/multi/split_plan.{h,cpp}`, `tests/plan_fixture.cpp` PASS 38.1)**
  - Replaced the fixed `hc_q8` discount heuristic in `plan_tp_ep_range()` with exact per-layer/head `BF16 → Q8_0` savings (`30/64` on actual `GgmlType::BF16` `hc_*_down/up/down_inject`, honoring `VX_HC_Q8=0`).
  - Eliminates silent RAM spills on `TP+EP` / `Hybrid` (`s3=off`): on **`P6 FITQ-5.1bpw` `1+4 NVLink Hybrid`**, all 4 NVLink ranks hit **`4224/4224`** (`pinned RAM 0.00 GB`).
  - Lifts Raw **`+10.8%`** (`79.27 → 87.83 tok/s`, `+53.4%` vs `PP-5`) and lossless MTP **`+32.4%` EN / `+32.1%` KO** (`247.13 → 327.18` / `244.37 → 322.74 tok/s`).
  - On **`P6 FITQ-3.4bpw` `4× NVLink`**, accurately rejects `10 MB` over-budget `C=16` instead of spilling while `C=8` runs 100% VRAM (`554.96` steady / `594.37 tok/s` overlap).

- **Fix #5 — Decoupled Hybrid Suffix `tpep_stage` Prefill `chunk` vs `sub` (`src/prefill/pf_engine.cuh`)**
  - Decoupled `cfg.chunk` (`{8192, 6144, 4096, 3072, 2064}`) from `cfg.sub` (`{1024, 512}`) for Hybrid suffix `tpep_stage` (`layer_begin > 0`) using `est_tpep_ws` + `144 MiB` cuBLAS margin + `PfWorkspaceOom` fallback.
  - Eliminates the `chunk 1024 / 33 passes / 404.7 GB H2D` cliff on **`P6 FITQ-5.1bpw` `1+4 Hybrid`** `32K` pure prefill.
  - Surges **`4.15×`** (`def`: `523.9 → 2,174.6`, `chunk 8192 / 5 passes`, `4× NVLink H2D 0 B`) and **`4.79×`** (`pf_hi`: **`2,510.0 tok/s`**, **`+18.7%`** vs `5× PP-5` `2,114.5`).

- **Fix #6 — Asymmetric 2-GPU PP (`16+32 GB`) L1 Pipeline-Wave Balance (`src/multi/split_plan.cpp`, `tests/plan_fixture.cpp` PASS 38.2)**
  - Lowered `use_l1_blend` threshold (`K >= 3` → `K >= 2`), balancing `32 GB` + `16 GB` stages (`[0,30) + [30,48)`).
  - Boosts `16+32 GB` PCIe PP-2 **`+24–28%`**: `P6 FITQ-3.4bpw` `146.9 → 182.9`, `3.7bpw` `141.3 → 176.8`, `4.2bpw` **`177.3`** lossless / **`180.4`** full-accel, `NL3-CNY256` **`230.0 tok/s`** lossless.

- **Complete `v0.3.2` 100% Pure Factory-Stock (`877.5 MHz`) All-Topology Benchmark Baseline (`docs/BENCHMARKS.md §1.5`)**
  - Coverage: `243` runs, `172/172` JSONs `invariance_mismatches = 0`, `ECC DBE = 0`, `CTest 11/11` + Live GPU `PASS 1..38`.
  - **`Qwen4-35B-A3B` (`FITQ 4.2bpw` / `5.1bpw`, Pure Stock `877.5 MHz`)**:
    - `4+0 NVLink` `C=16` (`rows=128`) Struct: **`1,316.9 / 1,294.0 tok/s`** overlap (`1,190.8 / 1,170.2` steady; Full-Accel **`1,322.1 / 1,307.2`**, **`115.9% / 119.2%`** of `4× 900 GB/s` / **`127.7% / 131.3%`** STREAM).
    - `4+0 NVLink` `C=16` Code & Prose: Code **`1,165.9 / 1,143.0`** (Full-Accel **`1,209.8 / 1,225.1`**, **`106.1% / 111.7%`**), Prose `763.7 / 785.2` (Full-Accel **`834.2 / 890.2 tok/s`**).
    - `C=1` Lossless (`T=0.0` / `T=0.7`): `4+1` `DFlash2` **`663.2 / 652.8`** (`T=0.7` `607.6 / 598.2`, `E[τ]=7.97`), `4+0` **`659.2 / 647.9`** (`DMTP-v4` `589.6 / 577.7`), `3× EP-3` **`439.3 / 434.6`** (`C=16` `961.1 / 995.2`).
    - Other topologies: `2× NVLink TP-2` **`562.9 / 551.6`** (`C=16` **`1,077.5 / 1,102.5`**), `1×32G` **`379.3 / 373.4`** (`C=16` `523.0 / 539.5`), `2×16G PCIe` `345.1 / 317.2`, `16+32G PCIe` `323.4`, `1×16G` `246.3 tok/s`.
    - Pure `vx-prefill` (`4K / 32K` `pf_hi`): `4× NVLink` **`9,649 / 6,874`** (`4.2`) · **`9,617 / 6,793`** (`5.1`), `3× NVLink` **`4,738 / 4,301`**, `2× NVLink` **`5,772 / 5,374`**, `2×16G PCIe` `2,271 / 3,368 tok/s`.
  - **`Qwen3.8-Flash-Next` (`P6-Uncensored` `FITQ 3.4 / 3.7 / 4.2 / 5.1bpw` + `NL3-CNY256`, Pure Stock `877.5 MHz`)**:
    - `1+4 NVLink Hybrid` `4.2bpw` (100% VRAM): Raw `104.5` · Lossless **`390.8` EN / `386.9` KO** (`--slots 2`, `T=0.7` `371.9 / 368.3`, `E[τ]=10.20/9.81`) · `C=16` **`519.4` / `540.8`** · `16K/32K` `pf_hi` **`3,653 / 3,419`**.
    - `1+4 NVLink Hybrid` `5.1bpw` (Prefix-S3): Raw **`87.8`** (`+53.4%` vs `PP-5`) · Lossless **`327.2` EN / `322.7` KO** (`T=0.7` `299.3 / 298.1`, `+50.3%` vs `PP-5`) · `C=16` **`379.2`** · `32K` `pf_hi` **`2,510.0 tok/s`**.
    - `4× NVLink` `3.4bpw` & `NL3`: `3.4bpw` Raw `114.4` · Lossless **`383.9` KO / `383.0` EN** (`T=0.7` `363.4`) · `C=8` **`594.4`** · `4K/32K` `4,342 / 2,916`; `NL3-CNY256` Lossless **`400.1`** · `C=8` **`607.5`** · `4K/32K` **`5,070 / 3,348 tok/s`**.
    - PCIe (`FITQ-3.4 / 3.7 / 4.2bpw`): `16+16+32G` `3.4bpw` (static VRAM) **`249.0` EN / `222.3` KO** (`C=8` **`375.2`**) · `3.7bpw` `183.7` (`C=8` `250.1`).
    - Smaller PCIe rigs: `16+32G` `3.4 / 3.7 / 4.2bpw` **`182.9 / 176.8 / 180.4`**, `2×16G` `3.4bpw` **`193.8`**, `1×32G` `117.2 / 114.7`, `1×16G` `115.4 tok/s`.

### 한국어 요약 (`v0.3.2` — 다중 GPU · FITQ P1 버그 6건 수정 & 100% 순정 `877.5 MHz` 전 토폴로지 기준 실측 243건)

- **6대 실전 P1 버그 수정 및 실기 검증**
  - **Fix #1 (이슈 #25 `FITQ-128` 다중 GPU CPU 스칼라 폴백 함정)**: `FITQ` 오프로드 시 `gpu_link_only` 게이팅으로 스칼라 CPU 진입 차단(`cpu util 0.00`, `2× V100-32GB` 한국어 산문 `16 → 91.3 tok/s` **`5.7×`** 복구).
  - **Fix #2 (홀수 랭크 `3× NVLink` `--parallel tp_ep` S4 프리필 크래시)**: `Qwen4 4.2/5.1bpw` `3× NVLink` 순수 프리필 `4/4` 무오류 통과 (`4K/32K pf_hi` **`4,738 / 4,301 tok/s`**).
  - **Fix #3 (`--parallel pp`에서 `VX_DFLASH2_MODEL` 지정 시 내장 MTP 누락)**: `3× PP-3 388.7` · `16+32G 323.4` · `2×16G 5.1bpw 317.2 tok/s` 정상 복구.
  - **Fix #4 (`TP+EP` / `Hybrid` `hc_q8` 유령 절감으로 인한 RAM 스필)**: 실제 `BF16` 텐서 기준 정확 계산으로 `P6 5.1bpw 1+4 Hybrid` 4× NVLink `pinned RAM 0 GB` 달성 (**Raw `+10.8%` `87.8`, 무손실 MTP `+32.4%` `327.2 EN / 322.7 KO`**, `5× PP-5` 대비 `+50.3%`).
  - `P6 3.4bpw 4× NVLink C=8`은 100% VRAM **`555.0 steady / 594.4 tok/s overlap`**으로 동작.
  - **Fix #5 (하이브리드 서픽스 프리필 `chunk == sub` 결합 병목)**: `P6 5.1bpw 1+4 Hybrid` 32K 순수 프리필 **`523.9 → 2,174.6 (def, 4.15×) / 2,510.0 tok/s (pf_hi, 4.79×)`** (`5× PP-5` `2,114.5` 대비 `+18.7%`).
  - **Fix #6 (비대칭 2-GPU `16+32 GB` PP L1 균형 분할 `K >= 3 → K >= 2`)**: `32G [0,30) + 16G [30,48)` 균형 분할로 `16+32G` **`+24~28%`** (`P6 3.4bpw 182.9`, `3.7bpw 176.8`, `4.2bpw 180.4`, `NL3 230.0 tok/s`).
- **`v0.3.2` 100% 순정 클럭(`877.5 MHz`) 전 토폴로지 실측 완비 (총 243건, JSON `172/172` 불변성 불일치 `0`, `ECC DBE = 0`, `CTest 11/11`, `docs/BENCHMARKS.md §1.5`)**
  - **`Qwen4-35B-A3B` (`4.2 / 5.1bpw`)**:
    - `4+0 NVLink C=16`: Struct **`1,316.9 / 1,294.0`** (풀가속 **`1,322.1 / 1,307.2`**, `4×900 GB/s` 대비 **`115.9% / 119.2%`** · STREAM **`127.7% / 131.3%`**) · Code **`1,165.9 / 1,143.0`** (풀가속 **`1,209.8 / 1,225.1`**).
    - `C=1` `4+1` **`663.2 / 652.8`** · `4+0` `659.2 / 647.9` · `3× TP-3` `439.3 / 434.6` · `2× TP-2` **`562.9 / 551.6`** (`C=16` **`1,077.5 / 1,102.5`**) · `1×32G` `379.3 / 373.4`; 순수 프리필 `4× NVLink 4K pf_hi` **`9,649 / 9,617 tok/s`**.
  - **`Qwen3.8-Flash-Next` (`P6 FITQ 3.4/3.7/4.2/5.1` + `NL3`)**:
    - `1+4 Hybrid 4.2bpw` **`390.8 EN / 386.9 KO`** · `C=16` **`519.4 / 540.8`** · `16K/32K pf_hi` **`3,653 / 3,419`**; `5.1bpw` **`327.2 EN / 322.7 KO`** · `32K pf_hi` **`2,510.0`**.
    - `4× NVLink 3.4bpw` **`383.9`** (`C=8` `594.4`, `NL3` **`400.1`** / `C=8` **`607.5`**); PCIe `16+16+32G` `3.4bpw` **`249.0`** (`C=8` `375.2`) · `16+32G` `182.9 / 176.8 / 180.4` · `2×16G` `193.8` · `1×32G` `117.2` · `1×16G` `115.4 tok/s`.

---

## [0.3.1] - 2026-12-10

### TRUE Full-Batch `C=16` (`rows=128`), Prefix-S3 `1+4 NVLink Hybrid`, Grammar-Guided `DMTP`/L1 Fixes, Multi-GPU `vx-prefill` & V100 Roofline Breakthrough

- **TRUE Full-Batch `C=16` (`rows=128`), Grammar-Guided `DMTP` & AmpereXceed Volta-Applicable Backports**
  - **Files**: `src/spec/{dflash2_cuda.cu,dflash2_engine.cuh,spec_step_runtime.cuh,engine_track.cuh,spec_env_config.cuh}`.
  - Raised `DFlash2` / `spec_step_runtime` batch row ceiling (`64 → 128` rows), unblocking true 16-request × 8-draft (`128`-row) verification.
  - Added `R=12` (`VX_BUCKET12=1`), `R=2/3` `bucket_pad` preservation (`VX_BUCKET3=1`), and `observe_verify_ms` `r_bucket <= 16` guard.
  - Added grammar-constrained `DMTP` drafting (`dmtp_gram_ok` + `select_grammar_cutoff`), boosting `Qwen4 4.2bpw` `DMTP-v4` Guided JSON **`+57.3%` EN (`195.5 → 307.5`, `T=0.0`)**.
  - KO Guided JSON rose **`+35.1%`** (`216.3 → 292.2 tok/s`, `T=0.0`; `T=0.7`: `307.5 tok/s`).
  - Backported AmpereXceed `sm_70` kernels: dense `R >= 17` HMMA (`VX_DENSE_R_GEMM=1` with `pf_hi` opt-in/disable & provenance parity).
  - Added GDN input & TC2 dispatch refinements (`src/kern/{dense_gdn_input,dense_tc2_dispatch,hc3_expert}.cuh`).
  - Backported prefill workspace/track optimizations (`src/prefill/{engine_track.cuh,pf_engine.cuh,prefill.h,tpep_pf_ops.cu}` incl. `gch_compact_shape_ok` guard).
  - Added sliced top-k (`PureTemp`/`TopP`/`MinP`) and `vx bench --each-item` + per-item `"temperature"` (`src/serve/{cli,gpu_backend}.cpp`, `tests/serve_protocol_fixture.cpp`).

- **NEW Prefix-S3 Offload `1+4 NVLink Hybrid` (`src/multi/{split_plan.cpp,multi_engine.cpp}`)**
  - Unlocked Prefix-S3 Hybrid (`plan_prefix_dp` / `plan_hybrid_prefix_island` Family 3b, `stage_needs_cpu`, `ws_lend=1` S4 safety, `2+2` 4-GPU fallback).
  - Supports models exceeding physical VRAM (e.g., `82.73 GB` **`P6-Uncensored 5.1bpw`** on `5× 16 GB` = `80 GB`).
  - Keeps the 4× NVLink island (`TP-4+EP-4`, 31–34 layers) **100% ALL-VRAM (`0` misses)** while Stage 0 absorbs excess experts via S3 pinned RAM offload.
  - Beats `5× PP-5` by **`+55.5%`** Raw (`96.07` vs `61.80 tok/s`) and **`+18.4%` to `+45.0%`** across **20/20** `sparkDash` EN/KO MTP items (`332.43` vs `237.83` EN Struct, **`+39.8%`**), unlocking `C=16` at **`408.77 tok/s`** with zero OOM.

- **P0 L1 Pipeline Overlap Grammar Fix (`src/spec/spec_step_runtime.cuh`, `src/serve/gpu_backend.cpp`)**
  - Fixed a P0 crash (`grammar: token N is not allowed in state M`) when L1 `pw_step()` drafted unmasked chains under an active GBNF/JSON Schema (`cfg->grammar != nullptr`).
  - Hardened `pw_suppress_window` serial-commit reset, Standalone `DFlash2` inflight-overlap guard, and host-sampler grammar propagation.
  - On `P6 4.2bpw` `1+4 Hybrid`, Guided JSON passed `20/20`, rising **`+70.8%` EN (`102.9 → 175.8`) / `+35.9%` KO (`139.3 → 189.3`)** at `--slots 2` (`chain15`).
  - At `--slots 1` (`chain7`): **`184.7` EN (`+79.4%`) / `195.1` KO (`+40.1%`)**.

- **Multi-GPU `vx-prefill --stages` Over-Reservation Fix (`src/cli/vx_pf_cmd.cpp`)**
  - Deferred single-GPU `5.48 GB` streaming `reserve_prefill()` until after multi-GPU `--stages` dispatch (plus single-stage device forwarding & link logging).
  - Turned `P6 4.2bpw 1+4 Hybrid` pure `vx-prefill` from `H2D 20.8 GB / 1,186 tok/s` into **`H2D 0 bytes` (100% ALL-VRAM) / `2,407` (`def`) & `3,103 tok/s` (`pf_hi`)**.

- **Verified `v0.3.1` Practical `4.2bpw` & `5.1bpw` V100 Benchmarks (`docs/BENCHMARKS.md §5.7`)**
  - Conditions: `sparkDash` / `sparkDash-KO`, `--no-relax` 100% Lossless, `0` invariance mismatches, `ECC DBE = 0`, `CTest 11/11 PASS`.
  - Server B mixed-clock disclosure: GPU 2 `877.5 MHz` stock barrier (`817 GB/s`), GPU 1 `1,026`, GPU 3/4 `1,053`, GPU 5 `1,080 MHz`.
  - **`Qwen4-35B-A3B` (`4.2bpw` / `5.1bpw`)**:
    - TRUE `C=16` (`rows=128`, `4+0 NVLink` `DFlash2 128K`) Struct: **`1,200.97 / 1,179.03 tok/s`** overlap (`+45.6% / +45.2%` vs `v0.3.0`).
    - Achieves `eqBW 3,790 / 3,870 GB/s` = **`105.3% / 107.5%`** of `4× 900 GB/s` / **`100.5% / 102.6%`** of Server B STREAM (`3,770 GB/s`).
    - `4+0` & `4+1` `C=16`: `4+0` `code_c16` **`1,032.92 / 1,004.64`** (`+27.5%`, **`90.6% / 91.6%`**), `prose_c16` **`708.81 / 719.94`**; `4+1` `structured_c16` **`1,182.70 / 1,157.95`**, `code_c16` **`1,026.31 / 1,001.30 tok/s`**.
    - `C=1` Lossless (`4+0 NVLink`, `T=0.0` / `T=0.7`): Raw **`184.7 / 175.7`**, `DFlash2 128K` EN Struct **`738.1 / 712.0`** (`T=0.7` **`679.3 / 655.0`**, `E[τ]=8.00`), KO Struct **`703.1 / 581.7`** (`T=0.7` `653.2 / 545.7`).
    - `C=1` `DMTP-v4` / `4+1` / `2× NVLink`: `DMTP-v4 128K` EN Struct **`649.3 / 614.9`** (`E[τ]=7.76/7.53`), EN JSON Guided **`307.5 / 302.0`** (`T=0.0`); `4+1` `DFlash2` **`732.2 / 718.8`** (`T=0.7` `658.8 / 611.3`).
    - `2× NVLink` `C=1`: Raw (EN Prose `153.7 / 150.0`; EN Struct `138.9 / 137.1`), `DFlash2` **`604.1 / 580.4 tok/s`** (`T=0.7` `481.9 / 459.8`, `E[τ]=7.92/8.00`, `105.9% / 105.8%` of `2× 900 GB/s`).
    - Pure `vx-prefill` (`H2D 0 bytes`, `4K/16K/32K`): `4× NVLink` `def` **`6,060 / 4,752 / 4,298`** (`4.2`) · **`5,103 / 4,082 / 3,782`** (`5.1`).
    - Pure `vx-prefill` `pf_hi`: `4× NVLink` **`10,234 / 7,264 / 6,642`** (`4.2`) · **`9,631 / 6,804 / 6,350`** (`5.1`); `2× NVLink` **`4,852 / 3,819 / 3,637 tok/s`**.
  - **`Qwen3.8-Flash-Next` (`P6-Uncensored` `4.2bpw` / `5.1bpw`)**:
    - `4.2bpw` `1+4 Hybrid` (100% ALL-VRAM `0` misses, `--slots 2` `chain15`): Raw **`113.08`**, EN Struct **`423.86`** (`T=0.7` **`357.98`**, `E[τ]=10.24`).
    - KO Struct **`329.95`** (`T=0.7` **`317.38`**, `E[τ]=9.85`), EN/KO JSON Guided **`175.78 / 189.30 tok/s`** (`+70.8% / +35.9%`).
    - `4.2bpw` `--slots 1` (`chain7`): EN Code **`276.17`** (`E[τ]=5.69`), EN JSON Free/Guided **`227.09 / 184.67`**, KO JSON Free/Guided **`238.35 / 195.13 tok/s`**.
    - `4.2bpw` `C=16` & Prefill (`H2D 0 bytes`): `C=16` **`517.92`** (Struct, `67.3%` of `5× 900 GB/s`) / **`472.88`** (Code) / **`454.34 tok/s`** (Prose); `4K/16K/32K` `def` **`2,226 / 2,407 / 2,317`**, `pf_hi` **`2,851 / 3,103 / 3,091 tok/s`**.
    - `5.1bpw` **Prefix-S3 `1+4 Hybrid`** (`82.73 GB` on `5× 16 GB`): Raw **`96.07`** (`+55.5%` vs `PP-5` `61.80`), MTP EN Struct **`332.43`** (`T=0.7` `279.39`, `E[τ]=3.86/3.82`, `+39.8%` vs `PP-5` `237.83`).
    - `5.1bpw` domains: EN Code **`219.68`** (`+22.0%`), EN Prose **`179.49`** (`+36.1%`), EN/KO JSON Guided **`152.57 / 152.18`** (`+44.3% / +45.0%`), KO Struct **`270.60`** (`+18.4%`).
    - `5.1bpw` `C=16`: Struct **`408.77 tok/s`** (`eqBW 2,488 GB/s`, `55.3%` of `5× 900 GB/s`, `Code C=16` `165.28` steady).

- **Verified `v0.3.1` Full-Acceleration (`--relax 0.30` + `--opt-in pf_hi`, Quality-Gated, Non-Lossless, Unshaped `T=0.0`, `ECC DBE = 0`, `docs/BENCHMARKS.md §5.7 F`)**
  - **`Qwen4` (`4.2 / 5.1bpw` `4+0 NVLink` & `2× NVLink`)**:
    - `C=16`: Struct **`1,210.73 / 1,190.02`** (`106.1% / 108.5%`, steady `1,098.34 / 1,080.00`), Code **`1,083.03 / 1,083.69`** (`+4.9% / +7.9%`, **`94.9% / 98.8%`**), Prose **`801.81 / 832.96 tok/s`** (`+13.1% / +15.7%`).
    - `C=1` `DFlash2`: EN Code **`679.89 / 624.39`** (`+24.2% / +22.4%`), EN Prose **`352.15 / 357.03`** (`4+1`: `390.37 / 371.69`), KO JSON Free **`477.77 / 491.77 tok/s`** (`+19.4% / +17.4%`).
    - `C=1` `DMTP-v4` & `2× NVLink`: `DMTP-v4` EN Code **`528.68 / 559.46`** (`+19.7% / +28.3%`); `2× NVLink` EN Struct `600.26 / 590.68` (`105.2% / 107.7%`) · EN Code **`455.57 / 439.47 tok/s`**.
  - **`P6` (`1+4 NVLink Hybrid`)**:
    - `4.2bpw` `--slots 2` EN: Struct **`427.92`** (`E[τ]=10.20`), Code **`279.73`** (`s1`: `280.04`), Prose **`230.67`** (`+30.4%`), JSON Free **`293.00`** (`+33.4%`).
    - `4.2bpw` `--slots 2` KO: Struct **`346.73`**, Prose **`190.34`** (`+21.3%`), JSON Free **`272.86`** (`s1`: `277.44`).
    - `4.2bpw` `C=16`: Struct **`552.13`** (`+6.6%`, `71.8%`) / Code **`498.92`** (`+5.5%`) / Prose **`505.38 tok/s`** (`+11.2%`).
    - `5.1bpw` Prefix-S3: EN Struct **`361.45`** (`+8.7%`, `+52.0%` vs `PP-5`), EN JSON Free **`241.71`** (`+14.0%`), `C=16` Struct **`409.30 tok/s`** (`55.4%`).

### 한국어 요약 (`v0.3.1` — 진성 `C=16` 풀배치 `rows=128` · Prefix-S3 `1+4 Hybrid` · 문법 `DMTP`/L1 수정 · V100 루프라인 돌파)

- **진성 `C=16` 풀배치(`rows=128`), 문법 제약 `DMTP` & AmpereXceed Volta 백포트**
  - `DFlash2` / `spec_step_runtime` 배치 행 상한을 `64 → 128`로 상향해 16요청×8드래프트(`rows=128`) 진성 풀배치를 해금했습니다.
  - `R=12` 버킷·`R=2/3` `bucket_pad` 보존·문법 제약 `DMTP` (`dmtp_gram_ok`, `Qwen4 DMTP-v4` JSON Guided `T=0.0` EN **`+57.3%`** / KO **`+35.1%`**, `T=0.7` `307.5`) 및 Volta(`sm_70`) 적용 가능 커널·프리필·서빙 개선사항을 백포트했습니다.
- **신규 Prefix-S3 오프로드 `1+4 NVLink Hybrid` (`src/multi/{split_plan.cpp,multi_engine.cpp}`)**
  - `82.73 GB` **`P6-Uncensored 5.1bpw`**처럼 물리 VRAM(`5×16GB = 80 GB`)을 초과하는 모델에서도 4× NVLink 아일랜드(`31~34`레이어)를 **100% ALL-VRAM(미스 `0`)**으로 유지합니다.
  - Stage 0만 S3 RAM 오프로드를 담당하는 하이브리드 플래너(`stage_needs_cpu`, `ws_lend=1`, 4-GPU `2+2` 안전 폴백)를 추가했습니다.
  - `5× PP-5` 대비 **Raw `+55.5%` (`96.1 vs 61.8 tok/s`), MTP EN/KO 20/20 압승 (`332.4 vs 237.8 tok/s`, `+39.8%`, `E[τ]=3.86`), `C=16` `408.8 tok/s`**를 OOM 없이 달성했습니다.
- **P0 L1 파이프라인 오버랩 문법 버그 & 다중 GPU `vx-prefill` 과다 예약 수정**
  - GBNF/JSON Schema 활성 시 L1 오버랩 드래프터 크래시 P0 버그(`spec_step_runtime.cuh` + `gpu_backend.cpp`)를 수정해 `P6 4.2bpw` JSON Guided `20/20` 통과 및 `--slots 2` **`+70.8%` EN / `+35.9%` KO** (`--slots 1`: `184.7 / 195.1 tok/s`) 복구.
  - 다중 GPU `vx-prefill --stages`에서 단일 GPU용 `5.48 GB` 예약이 5장에 중복 적용되던 버그(`vx_pf_cmd.cpp`)를 수정해 `P6 4.2bpw 1+4 Hybrid` 순수 프리필을 **`H2D 0 bytes` / `3,103 tok/s`**로 복원했습니다.
- **`v0.3.1` 실사용 `4.2/5.1bpw` V100 최종 실측 (`sparkDash` / `sparkDash-KO`, `--no-relax` 100% 무손실, `ECC DBE = 0`, `CTest 11/11`, `docs/BENCHMARKS.md §5.7`)**
  - Server B 혼합 클럭: GPU 2 `877.5 MHz` 스톡 배리어 + GPU 1/3/4/5 OC.
  - **`Qwen4-35B-A3B`**:
    - `4+0 NVLink` `C=16`: **`1,201.0 / 1,179.0 tok/s`** (`+45.6% / +45.2%`, `4×900 GB/s` HBM2 벽 **`105.3% / 107.5%`** 돌파 · `Code C=16` **`1,032.9 / 1,004.6`** = **`90.6% / 91.6%`**).
    - `C=1` & 프리필: `4+0` **`738.1 / 712.0`** (`T=0.7` **`679.3 / 655.0`**, `E[τ]=8.00`) · `4+1` `732.2 / 718.8` · `2× NVLink` **`604.1 / 580.4`** (`T=0.7` `481.9 / 459.8`, `105.9% / 105.8%`), `4K pf_hi` **`10,234 / 9,631 tok/s`**.
  - **`Qwen3.8-Flash-Next` (`P6`)**:
    - `4.2bpw` `1+4 Hybrid` **`423.9 tok/s`** (`--slots 2`, `T=0.7` `358.0`, `E[τ]=10.24`) · `C=16` **`517.9`** · 순수 `vx-prefill` **`3,103 tok/s`** (`H2D 0B`).
    - `5.1bpw` Prefix-S3 `1+4 Hybrid` Raw **`96.1`** · MTP **`332.4`** (`T=0.7` `279.4`, `E[τ]=3.86`) · `C=16` **`408.8 tok/s`** (`55.3%`).
- **`v0.3.1` 풀가속 실측 (`--relax 0.30` + `--opt-in pf_hi`, 품질 게이트 통과 · 비무손실, 비제약 `T=0.0`, `docs/BENCHMARKS.md §5.7 F`)**
  - **`Qwen4` (`4+0 NVLink`)**: `C=16` Struct **`1,210.7 / 1,190.0`** (`106.1% / 108.5%`) · Code **`1,083.0 / 1,083.7`** (`+4.9% / +7.9%`, **`94.9% / 98.8%`**) · Prose **`801.8 / 833.0 tok/s`** (`+13.1% / +15.7%`).
  - **`Qwen4` `C=1`**: EN Code **`679.9 / 624.4`** (`+24.2% / +22.4%`) · KO JSON Free **`477.8 / 491.8`** (`+19.4% / +17.4%`) · `DMTP-v4` EN Code **`528.7 / 559.5 tok/s`** (`+19.7% / +28.3%`).
  - **`P6` (`1+4 Hybrid`, `4.2bpw`)**: `C=1` EN Struct **`427.9`** · EN JSON Free **`293.0`** (`+33.4%`) · EN Prose **`230.7`** (`+30.4%`) · `C=16` Struct **`552.1`** (`+6.6%`, `71.8%`) / Code **`498.9`** / Prose **`505.4`** (`+11.2%`).
  - **`P6` (`1+4 Hybrid`, `5.1bpw` Prefix-S3)**: EN Struct **`361.4`** (`+8.7%`, `PP-5` 대비 **`+52.0%`**) · `C=16` **`409.3 tok/s`** (`55.4%`).

---

## [0.3.0] - 2026-12-10

### Volta `sm_70` Backport, `128K` Vocab, Batched `DFlash2` `T>0`, S4 Prefill `11.5K tok/s` & Practical `4.2/5.1bpw` Benchmarks (PRs #18–#21)

- **Safety, `2× NVLink` `ss4`, Single-GPU All-VRAM Spec & Build Cleanup (PR #18)**
  - Fixed `2× NVLink` `TP-2+EP-2` `ss4` all-reduce synchronization, single-GPU all-VRAM speculative execution, CUDA probe / host-staging guards, and `-DVX_WERROR=ON` compilation.

- **`R=1` Decode Fusions, VRAM PLE, `FITQ-SP` cuBLAS MoE & S4 FP16 Glue (PR #19 + `pf_engine.cuh` `sub <= 4096` Fix)**
  - Backported `R=1` dense/MoE decode fusions, optional VRAM-resident PLE, `FITQ-SP` cuBLAS MoE prefill, and S4 FP16 glue (`src/prefill/tpep_pf_ops.cu`).
  - Lifted `4× V100 NVLink` `Qwen4 4.2bpw` S4 `4K` prefill from `4,540 → 6,163.2 tok/s` (`def hi+lo`, **`+35.8%`**) and **`6,190 → 11,552.9 tok/s`** (`--opt-in pf_hi`, **`+86.6%`**).
  - Fixed multi-GPU `--opt-in pf_hi` fault (`prefill: sub-chunk 8192 outside 1..4128` at free VRAM `>= 7 GiB`) by clamping auto-sized `TP+EP` `cfg.sub` & `pick_chunk_sub()` to `<= 4096` (`src/prefill/pf_engine.cuh`).

- **`128K` Bilingual Compact Vocab, Batched `DFlash2` `T>0`, Grammar-Guided `vx bench` & Sliced Top-K (PR #20)**
  - Added bundled `128K` EN/KO draft vocabularies (`assets/qwen4_enko_vocab128k_ids.txt`, `assets/qwen38fn_enko_vocab128k_ids.txt`) with CWD + exe-relative + `share/voltaxceed/assets/` auto-discovery.
  - Added auto-skip of `@embedded` MTP when standalone `DFlash2` is active (fitting `Qwen4 5.1bpw` `DFlash2` in `2× 16 GB`), batched `DFlash2` `T>0` lossless verification, and sliced top-k (`src/spec/topk_sliced.cuh`).
  - Added `vx bench --set` `json_schema` / `grammar` / `json_object` + Best-of-N GOLD summary alongside committed `sparkdash/` & `sparkdash_ko/` suites.

- **Verified `v0.3.0` Practical `4.2bpw` & `5.1bpw` V100 Benchmarks (`sparkDash` / `sparkDash-KO`, `--no-relax` 100% Lossless, `ECC DBE = 0`, `CTest 11/11 PASS`, `docs/BENCHMARKS.md §5.6`)**
  - **`Qwen4-35B-A3B` (`4.2bpw` / `5.1bpw`)**:
    - `2× NVLink`: Raw `152.6 / 154.4` · `DFlash2 128K` **`587.0 / 585.3 tok/s`** (`T=0.0`, `E[τ]=7.97`, `102.9% / 106.7%` eqBW vs `2× 900 GB/s`) · `T=0.7` **`498.3 / 543.3`**.
    - `4+0 NVLink`: Raw `174.7 / 172.1` · `DFlash2` **`700.1 / 686.6`** (`C=16`: **`825.0 / 812.0 tok/s`**) · `DMTP-v4` EN Prose **`334.1`**.
    - `4+1 NVLink`: `DFlash2` **`727.3 / 722.2 tok/s`** (`T=0.0`, `4.16×–4.20×` over Raw, EN Code `5.1bpw` **`631.1`**) · `DMTP-v4` EN Prose **`359.6`** / KO JSON Free **`536.8 tok/s`**.
    - `4× NVLink` S4 `4K/16K/32K` (`4.2bpw`): `def` **`6,163 / 4,823 / 4,325`**, `pf_hi` **`11,553 / 9,360 / 8,212 tok/s`**.
  - **`Qwen3.8-Flash-Next` (`P6-Uncensored` `4.2bpw` / `5.1bpw`)**:
    - `1 + 4× V100 NVLink Hybrid` (`5×16G`, **100% ALL-VRAM `0` misses**, `4.2bpw`): Raw **`113.16`** (`102.7%` of `s7` floor, `+86.4%` vs `PP-4`).
    - TP-4 Sharded MTP **`434.33 tok/s`** (`T=0.0`, `E[τ]=10.62`, `+84.0%`, `T=0.7` **`342.68`**); S4 `16K` `2,733` (`def`) / **`3,852 tok/s`** (`pf_hi`).
    - `5× V100 PP-5` `5.1bpw`: Raw **`64.41`** · MTP **`239.29 tok/s`** (`T=0.0`, `E[τ]=3.92`) / **`227.47`** (`T=0.7`).

### 한국어 요약 (`v0.3.0` — PR #18~#21 Volta `sm_70` 백포트 · `128K` 보캡 · S4 `11.5K tok/s` · 실사용 `4.2/5.1bpw` 실측)

- **안전성 · `2× NVLink` · `R=1` 융합 · `FITQ-SP` cuBLAS MoE 프리필 및 `pf_hi` P0 수정 (PR #18–#19 & `pf_engine.cuh`)**
  - `2× NVLink` `ss4`, 단일 GPU 올-VRAM 투기 디코딩, `R=1` 융합·VRAM PLE·`FITQ-SP` cuBLAS MoE·S4 FP16 글루를 백포트했습니다.
  - `4× NVLink` `Qwen4 4.2bpw` S4 `4K` 프리필을 `def hi+lo` **`6,163.2`** (`+35.8%`), `--opt-in pf_hi` **`11,552.9 tok/s`** (`+86.6%`)로 향상.
  - 여유 VRAM `≥ 7 GiB` 환경에서 `--opt-in pf_hi` 실행 시 `sub-chunk 8192 outside 1..4128`로 `503` 장애가 나던 P0 버그를 `src/prefill/pf_engine.cuh`에서 자동 `sub <= 4096` 클램프로 수정했습니다.
- **`128K` 한/영 보캡 자동탐지 · 배치 `DFlash2` `T>0` · 문법 가이드 `vx bench` · Sliced Top-K (PR #20)**
  - `128K` 한/영 공용 보캡(`assets/qwen4_enko_vocab128k_ids.txt`, `assets/qwen38fn_enko_vocab128k_ids.txt`) 실행파일 상대경로 자동탐지와 단독 `DFlash2` 시 내장 MTP 자동 생략(`2×16G` `Qwen4 5.1bpw` 수용)을 추가했습니다.
  - 배치 `DFlash2` `T>0` 무손실 검증, `vx bench` `json_schema`/`grammar` + 워밍업 제외 Best-of-N GOLD 요약 및 표준 `sparkdash`/`sparkdash_ko` 프롬프트 세트를 추가했습니다.
- **실사용 `4.2bpw` / `5.1bpw` V100 최종 실측 (`sparkDash` / `sparkDash-KO`, `--no-relax` 100% 무손실, `ECC DBE = 0`, `CTest 11/11`, `docs/BENCHMARKS.md §5.6`)**
  - **`Qwen4-35B-A3B` (`4.2 / 5.1bpw`)**:
    - `2× NVLink` `DFlash2` **`587.0 / 585.3 tok/s`** (`T=0.0`, `E[τ]=7.97`, `2×900 GB/s` 장벽 돌파 `102.9%/106.7%` eqBW) · `T=0.7` **`498.3 / 543.3`**.
    - `4+0 NVLink` `DFlash2` **`700.1 / 686.6`** (`C=16` **`825.0 / 812.0`**); `4+1` **`727.3 / 722.2`** (`4.16×~4.20×`, `5.1bpw` EN Code **`631.1`**) · `DMTP-v4` EN Prose **`359.6`** / KO JSON Free **`536.8`**, `4×` S4 `pf_hi` **`11,553 / 9,360 / 8,212 tok/s`**.
  - **`Qwen3.8-Flash-Next` (`P6-Uncensored` `4.2 / 5.1bpw`)**:
    - 주력 `1+4 NVLink Hybrid` (`5×16G`, **100% ALL-VRAM 미스 0**) `4.2bpw` Raw **`113.16`** (`s7` 하한 `102.7%`) · TP-4 MTP **`434.33`** (`T=0.0`, `E[τ]=10.62`, `PP-4` 대비 `+84.0%`, `T=0.7` **`342.68`**) · S4 `16K` `pf_hi` **`3,852 tok/s`**.
    - `5× PP-5` `5.1bpw` Raw **`64.41`** · MTP **`239.29 tok/s`** (`T=0.0`) / **`227.47`** (`T=0.7`).

---

## [0.2.0] - 2026-12-10

### Wave 1–5 Volta `sm_70` Physical-Limit Kernels, Async Tree/Batched DMTP, Serving/CLI UX & Release Packaging (PRs #12–#16)

- **Volta `sm_70` Dense `Q8S` Lane-Repack (`99.1%` of `900 GB/s` HBM2 Peak), Zero-Spill `L1X TC2`, Single-Wave `HC R=1` & Fused `GDN` (PR #13)**
  - Added global dense `Q8S` lane-repacked GEMV (`Dec<T_Q8S>`, `VX_DENSE_Q8S=1`, `STACK:0 LOCAL:0`, `0/0` bit diffs vs `Q8_0`).
  - Saturates stock `877.5 MHz` V100 HBM2 at **`892 GB/s`** (**`99.1%`** of `900 GB/s` peak, **`100.7%`** of `886 GB/s` `LDG.E.128` RO, **`109.2%`** of `817 GB/s` STREAM).
  - Eliminated register spills in `l1x_q8_tc2_kernel`, added single-wave `hc_q8s_r1` & bit-exact fused `gdn_step_w8_norm` (`0.00e+00`), and fixed `TP+EP` startup (`220 s → <1 s`).

- **Split-Plane Zero-SMEM `FITQ-SP` MoE (`STACK:0 SHARED:0 LOCAL:0`), 1-Wave `nb=5` Down (`ff=640`), Inline `w.shg` & Verified-NVLink `LL16` AllReduce (PR #14)**
  - Replaced shared-memory FITQ routed-expert kernels with zero-SMEM split-plane `FITQ-SP` (`VX_FITQ_SP=1`, `0.00e+00` bit-exact).
  - Cuts live MoE kernel time `-22.1%` (`Qwen4 4.5bpw R=1`), `-24.6%` (`Qwen4 2.2bpw 1×16G R=1`), and `-36.6%` (`Flash-Next 3.4bpw R=1`).
  - Reached **`~549 GB/s/rank`** effective HBM2 BW across 48 layers of `Flash-Next 3.4bpw R=8` (`67.2%` STREAM / `61.0%` of `900 GB/s` incl. FWHT-128, SwiGLU, routing, 96 launches).
  - Added 1-wave `nb=5` down kernel for `ff=640`, fused `w.shg` inline in `fused_rp_v2_kernel`, and added verified-NVLink `LL16` AllReduce (`VX_TP_LL16=1`) for `TP+EP` decode.

- **Async Tree & Joint-Knapsack Batched DMTP, `HALF_M` Q8_0 MMA64, Online `DmtpBucketEwma` & `4+0` Co-Resident Direct HBM2 D2D (PR #15)**
  - Added `HALF_M` (`M <= 8`) Q8_0 MMA64 + SwiGLU kernels, 16-slot async worker ring + Fast Path B multi-slot `on_commit` (`avg_main_commit_ms -60%`).
  - Added tree-aware early L45 gather + Free-Slot Top-2 sibling branching (`VX_DMTP_TREE=1`) and online spike-winsorized `DmtpBucketEwma` (`VX_DMTP_EWMA=1`, monotone `bucket_rows_ms`).
  - Added joint shared-bucket knapsack + CUDA-Graphed trimmed-`M_score` batched DMTP, direct HBM2 D2D tap staging for `4+0` co-resident DMTP (`VX_DMTP_D2D=1`), and opt-in `VX_DFLASH2_ZFULL=1` (default `0`).

- **OpenAI/Ollama Serving UX, `vx pull`, `vx env`, Shared CLI Parsers, `Dockerfile` & Automated CI/Release Pipelines (PR #12 & PR #16)**
  - Added incremental SSE streaming OpenAI `tool_calls` (JSON fallback & GBNF), `<think>` alignment without prefill assumptions, Prometheus `/metrics`, and `vx pull` (`--list`, resume, SHA-256).
  - Added `vx env [--json FILE|-]` backed by a 50-var `vx::kPublicEnvVars` registry (redacting `VX_API_KEY`, cross-checked against `docs/CLI_AND_ENV.md` in `vx-plan-fixture` PASS 27).
  - Added shared `src/core/parse_util.h`, multi-stage Volta `Dockerfile`, ASan+UBSan & Volta `sm_70` CUDA 12.9 CI (`CTest 11/11`), and tag-triggered `.github/workflows/release.yml`.

- **Final Verified `v0.2.0` V100 Throughput Progression (`ECC DBE = 0`, `vx gpu-kcheck` `0 failure(s)` Across All 38 Formats, `docs/BENCHMARKS.md §5.5`)**
  - **`Qwen4 FITQ-2.2bpw` (`1×16G`, Pure Stock `877.5 MHz`)**: `S1` **`121.88 tok/s`** (`+34.8%` vs `v0.1.7` `90.44`; `393 GB/s` = `48.2%` STREAM / `43.7%` peak, ~560 launches/tok).
  - **`Qwen4 FITQ-2.2bpw` Spec**: `@embedded` Strict **`148.29 tok/s`** (`+31.9%`), Relax `0.30` **`216.10 tok/s`** (`+62.1%`).
  - **`Qwen4 FITQ-4.5bpw` (`4×16G NVLink`, Server B)**:
    - `S1` **`174.07 tok/s`** (`--bench 64`: `175.81`), Steady `R=4` **`576.05`** / `R=8` **`814.34 tok/s`** (`+48.3%` vs PR #12), `@embedded` `bench12` Strict **`237.26`** / Relax **`328.54`** (`+28.4%`).
    - `4+1 DMTP-v4` `bench12` Strict **`289.39`** (`+13.8%`) / Relax **`318.25 tok/s`** (`+18.0%`); `4+0` Co-resident `d2d=1` Relax **`317.73 tok/s`** (`p00..05`).
    - Batched `4+1`: `N=2 R=8` **`488.8`**, `N=2` Repro Strict **`259.6`** (bit-identical), `N=4 R=16` **`648.4 tok/s`**.
  - **`Flash-Next FITQ-3.4bpw` (`4×16G NVLink`, Server B)**: Steady `R=1` **`121.08`** (`+10.9%`), `R=4` **`390.95`** (`+13.2%`), `R=8` **`507.18 tok/s`** (`+18.1%`, expert kernels `-31.3%`).

### 한국어 요약 (`v0.2.0` — PR #12~#16 Volta `sm_70` 물리 한계 커널 · 비동기 트리/배치 DMTP · UX/릴리스 자동화)

- **전역 밀집 `Q8S` 리팩(`99.1%` 물리 한계 달성) · 무공유메모리 `FITQ-SP` · NVLink `LL16` (PR #13–#14)**
  - 순수 스톡 `877.5 MHz` V100에서 `Q8S` 리팩 GEMV(`VX_DENSE_Q8S=1`, `0/0` 비트 차이) **`892 GB/s`** (`900 GB/s`의 `99.1%`, STREAM `817 GB/s`의 `109.2%`) 달성; 무스필 `L1X TC2`·`HC R=1`·`gdn_step_w8_norm` 및 `TP+EP` 기동 해소(`220 s → <1 s`).
  - 무공유메모리 `FITQ-SP` (`STACK:0 SHARED:0 LOCAL:0`, `VX_FITQ_SP=1`)·`nb=5` 다운(`ff=640`)·인라인 `w.shg`·NVLink `LL16` (`VX_TP_LL16=1`)로 MoE 커널 `-22.1%~-36.6%` 단축.
  - `Flash-Next 3.4bpw R=8` 48레이어 실효 HBM2 `~549 GB/s/rank` (STREAM `67.2%` / 피크 `61.0%`) 달성.
- **비동기 트리 · 조인트 배낭 배치 DMTP 및 `4+0` 공존 직접 HBM2 D2D (PR #15)**
  - `HALF_M` Q8_0 MMA64, 16-슬롯 비동기 링 + Fast Path B (`avg_main_commit_ms -60%`), 여유 슬롯 Top-2 형제 분기(`VX_DMTP_TREE=1`), 스파이크 완충 온라인 `DmtpBucketEwma` (`VX_DMTP_EWMA=1`).
  - 공유 버킷 조인트 배낭 배치 DMTP 및 보조 GPU 없는 `4+0` 공존 직접 HBM2 D2D (`VX_DMTP_D2D=1`, `317.73 tok/s`)를 구현.
- **서빙 UX · `vx pull` · `vx env` · CI/릴리스 자동화 (PR #12 & PR #16)**
  - 스트리밍 OpenAI `tool_calls`, `<think>` 정렬, Prometheus `/metrics`, `vx pull`, 50종 공식 환경변수 레지스트리 `vx env [--json -]` (`VX_API_KEY` 마스킹 + PASS 27 문서 검증) 구현.
  - `src/core/parse_util.h`, `Dockerfile`, ASan+UBSan·Volta `sm_70` CI (`CTest 11/11`), 태그 기반 `.github/workflows/release.yml` 릴리스 빌드를 완비.
- **`v0.2.0` 실기 V100 최종 성능 (`ECC DBE = 0`, 38종 포맷 `vx gpu-kcheck` `0 failure(s)`, `docs/BENCHMARKS.md §5.5`)**
  - **순수 스톡 `877.5 MHz` `1×16G` `Qwen4 FITQ-2.2bpw`**: `S1` **`121.88 tok/s`** (`+34.8%`, `393 GB/s` = STREAM `48.2%` / 피크 `43.7%`), `@emb` Strict **`148.29`** (`+31.9%`), Relax **`216.10 tok/s`** (`+62.1%`).
  - **`4×16G NVLink` `Qwen4 FITQ-4.5bpw` (Server B)**: `S1` **`174.07`** (`--bench 64`: `175.81`), `R=4` **`576.05`** / `R=8` **`814.34 tok/s`** (`+48.3%`), `@emb` `bench12` Strict **`237.26`** / Relax **`328.54`**.
  - **`4×16G NVLink` `DMTP-v4`**: `4+1 DMTP-v4` Strict **`289.39`** / Relax **`318.25`**, 배치 `N=2 R=8` **`488.8`** / `N=2` Repro Strict **`259.6`** / `N=4 R=16` **`648.4 tok/s`**.
  - **`4×16G NVLink` `Flash-Next 3.4bpw` (Server B)**: `R=1` **`121.08`** (`+10.9%`), `R=4` **`390.95`** (`+13.2%`), `R=8` **`507.18 tok/s`** (`+18.1%`, 엑스퍼트 `-31.3%`).

### Qwen4-35B-A3B `DMTP-v4` Companion Drafter Release & Hugging Face License Alignment

- **Aligned Companion Model Licenses Across All 28 `karwin7664` Hugging Face Repositories (`README.md`, `README.ko.md`, `docs/MODELS.md`)**
  - Added full upstream `LICENSE` files to all 28 public repos: **Apache License 2.0** for all 10 `Qwen4-35B-A3B` repos (`Qwen/Qwen4-35B-A3B`).
  - Set **Qwen Community License 1.0** (`license: other`, `license_name: qwen-community-1.0`, `license_link: LICENSE`) for all 18 `Qwen3.8-Flash-Next` repos (`Qwen/Qwen3.8-Flash-Next`) and updated docs explicitly.

- **Published [`karwin7664/Qwen4-35B-A3B-KO-DMTP-v4`](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-v4) (`770 MiB`, 84 BF16 Tensors) & Updated Docs**
  - **Files**: `README.md`, `README.ko.md`, `docs/{MODELS,BENCHMARKS,CLI_AND_ENV}.md`, `CHANGELOG.md`.
  - Re-distilled `4+1` auxiliary Block-8 DMTP on `3,500` on-policy sequences from `VX-Qwen4-35B-A3B-KO-FITQ-5.1bpw` (`KO-LoRA m=0.15` + official Dec 7 `Qwen/Qwen4-35B-A3B@e45bb95` `blk.40` MTP `h_MTP`).
  - Held-out (`val=64`): `KL 3.3048 → 3.0838`, `p1 62.83% → 66.47%`, `E[τ_dmtp] 1.158 → 1.261` (`+8.9%`).
  - **Lossless Parity Gates**: `vx-spec check --mode default --lang-guard force` with live `DMTP-v4` **`0 failures`** (`48/48` identical vs S1 `T=1`).
  - `--mode reproducible --lang-guard force` embedded MTP **`0 failures`**, `ECC DBE = 0`.
  - Verified `VX_BENCH_GEN_HASH=1` `--mode default --no-relax --policies none,chain7c0.5`: **`dmtp_drafts = 81`**, `4/4` prompts / `256/256` tokens bit-identical to `T=1`.
  - **Uncontended V100 A/B vs `DMTP-v3` (`FITQ-5.1bpw` `bench12`)**: Relax `chain7c0.5` **`279.45 vs 266.18 tok/s`** (`τ 2.977 vs 2.802`, **`+13.27 tok/s / +5.0%`**).
  - Relax `chain7` `269.12 vs 265.92`, Strict `chain7c0.5` `247.38 vs 246.22 tok/s` (`5/6` KO wins).
  - `FITQ-4.5bpw` Strict parity `247.17 vs 247.23 tok/s`; `vx bench` `N=1/2/4` documented with Server B device mapping & mixed-clock disclosure in `docs/BENCHMARKS.md`.

### Volta `sm_70` FITQ-128 `nb4` Experts, Coalesced `Q8_0`/`BF16` 22-Bit Tensor Core, Qwen4 DMTP-v3 Calibration & Companion Release (PR #8)

- **Volta `sm_70` FITQ-128 & 22-Bit Tensor Core Decode Optimizations**
  - **Files**: `src/kern/{fitq_smem_dec,fitq_kernels,hc3_expert}.cuh`, `src/arch/volta/{l1x_tc2_volta,hc_tc_volta,arch_pf_gemm_hook}.cuh`, `src/gpu/engine_impl.cuh`, `src/spec/spec_drafter_kernels.cuh`.
  - Extracted shared 32-bit aligned SMEM FITQ-128 decoding (`src/kern/fitq_smem_dec.cuh`) across decode & `T64` prefill, and added zero-spill `ff=512 nb4` MoE kernels for Qwen4-35B-A3B.
  - Added coalesced `Q8_0` (`l1x_q8_tc2_kernel`, FP64 `max_abs = 2.67e-4`) and `BF16` (`router_fp16_hilo_kernel<IS_BF16=true>`, `max_abs = 9.90e-6`) 22-bit Tensor Core GEMV.
  - Targets `K == 2048`, default `512 <= M0 <= 640`, and row counts `9 <= R <= 16` (`R = 16` bucket).
  - Gated on `--mode default`, `!sel.verify`, `!sel.require_batch_invariance` (`vx-spec check` `0` failures across `chain3`, `R=9 tree8d4b3`, `tree16d6b4`, snapshot, `--lang-guard force`).
  - Documented all 5 new `VX_P15_*` knobs (`VX_P15_L1X_Q8`, `VX_P15_L1X_Q8_MIN_R`, `VX_P15_RTBF16`, `VX_P15_RTBF16_MIN_R`, `VX_P15_RTBF16_ALL`) in `docs/CLI_AND_ENV.md`.

- **Qwen4 DMTP-v3 Calibration & Speculative Runtime Fixes (`src/spec/dflash2_cuda.cu`, `src/spec/{engine_track,spec_env_config,spec_step_runtime}.cuh`)**
  - Updated Qwen4 (`H == 2048`) DMTP-v3 bucket cost defaults (`7.05/7.95/11.10/15.50 → 6.65/7.55/10.20/13.90 ms`) and lowered `dmtp_batch_min_cap` to `3` (`N = 4` at `R = 16` enters GPU-batched DMTP-v3).
  - `4+1 DMTP-v3` `vx bench` on `qwen4-bench12-serve.json` Strict: `N=2: 353.89`, `N=4: 421.60` steady / `446.04 tok/s` overlap-dec (up from `345.4 / 403.0 tok/s`).
  - Fixed P0 async MTP scatter host-read sync (`mtp_scatter_host_synced`), skipped `tensor_cache_tag` during `sizing_only`, and clamped `max_depth` across `cap_dmtp` & `dmtp_batch_cap`.

- **Companion Qwen4-35B-A3B Hugging Face Release (`karwin7664`) & Official Dec 7 MTP (`e45bb95`)**
  - Published **8 target GGUF repos** (`karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-{2.2..5.1}bpw`, `karwin7664/VX-Qwen4-35B-A3B-KO-Q8_0`) embedding official Dec 7 `Qwen/Qwen4-35B-A3B@e45bb95` `blk.40` MTP.
  - `FITQ-4.5bpw` `bench12` `@embedded`: Strict `τ: 2.025 → 2.565` (`+26.7%`), Relax `τ: 2.149 → 2.720` (`255.83 tok/s`).
  - Published **1 standalone auxiliary drafter** (`karwin7664/Qwen4-35B-A3B-KO-DMTP-v3`) and linked all 9 across `README.md`, `README.ko.md`, and `docs/MODELS.md`.

### Native Qwen4-35B-A3B Support, DMTP-v3, `--lang-guard`, Reproducible Prompt Suites & Pure-Stock `877.5 MHz` Verification

- **Full Native `Qwen4-35B-A3B` (`40L / H=2048 / 256E-K8 / d.ff=512`) Engine Support**
  - **Files**: `src/model/qwen4exp.{h,cpp}`, `src/{gpu,kern,arch/volta,prefill,multi,offload,plan,ref,serve}/`, `third_party/minja/minja.hpp`.
  - Generalized `qwen4exp` topology, `TP+EP`/`PP`/`1×16GB` planning, CPU ref, and `--drafter @embedded`.
  - Generalized Volta `sm_70` kernels (`l1x_tc2_volta.cuh`, `arch_pf_gemm_hook.cuh`, `hc3_expert.cuh`, `pf_gemm.cuh`, `tpep_pf_ops.cu`).
  - Verified third-party Qwen4 GGUF compatibility (`Qwen4-35B-A3B-IQ4_XS.gguf` + `mtp-Qwen4-35B-A3B-Q8_0.gguf`).
  - Added Jinja2 `sort(value, reverse, case_sensitive, attribute)` filter in `third_party/minja/minja.hpp` for Qwen4's official `chat_template`.
  - Auto-detected `/v1/models` default ID `"qwen4-35b-a3b"` in `src/serve/cli.cpp`.
  - Fixed fragmented-VRAM OOM in `src/offload/moe_stage_numa.cuh` (`grow_after_capture()`): shrinks bonus slots via `want /= 2` with `cudaGetLastError()` (`wild_1x_relax --no-s1` `+54 slots`, `0` OOM, `106.17 tok/s`).

- **Qwen4 `4+1` DMTP-v3 (`L20/24/28/32/36` `attn_mix` Taps) & Flash-Next Tap-Routing Fix**
  - **Files**: `src/spec/dflash2_{bridge.h,engine.cuh,cuda.cu,stub.cpp}`, `src/spec/{spec_env_config,spec_step_runtime}.cuh`, `assets/qwen4_ko_vocab64k_ids.txt`.
  - Added Qwen4 `attn_mix` 5-layer tap capture (`L20/24/28/32/36`), Qwen4 bucket cost defaults (`7.05 / 7.95 / 11.10 / 15.50 ms`, `dmtp_min_t1_p = 0.45` for `H == 2048`), and `assets/qwen4_ko_vocab64k_ids.txt`.
  - Fixed `dflash2_engine.cuh` `tap_attn_mix` detection (`out.H == 2048 || "\"attn_mix\""`) so Flash-Next `vx-p6-ko-dmtp` (`H == 2560`) never misroutes (recovering `#120` stock Strict `246.60 tok/s`, `τ = 3.784`).

- **Prompt-Aware Language Guard (`src/spec/lang_guard.{h,cpp}`, `src/serve/{cli,gpu_backend}.cpp`, `src/spec/vx_spec_gpu.cpp`)**
  - Added `--lang-guard off|auto|force` (`VX_LANG_GUARD`) and `--ban-mask <file>` (`VX_BAN_MASK`) across target, drafter, PPH, and DFlash2/DMTP (grammar overrides `auto`; all-banned masks rejected).
  - Live HTTP verification on Qwen4 `4.5bpw`: `0/15` CJK token leaks on `komix15`, Korean `0` Han, Chinese (`han=58`) and Japanese (`kana=49, han=44`) pass-through intact.
  - Pruned obsolete internal `VX_*` toggles (zero undocumented `VX_*` added).
  - Documented all 4 new controls (`VX_LANG_GUARD`, `VX_BAN_MASK`, `VX_DFLASH2_TAP_MODE`, `VX_DFLASH2_TAP_LAYERS`) in `docs/CLI_AND_ENV.md`.

- **Reproducible Prompt Suites, Large-Sample Bootstrap KL CIs & Pure-Stock `877.5 MHz` Direct Verification**
  - **Files**: `benchmarks/prompts/`, `docs/{BENCHMARKS,MODELS,CLI_AND_ENV,ARCHITECTURE}.md`, `README*.md`, `profiles/volta/README.md`.
  - Committed all 59 `.tok` (ASCII comma-separated decimal token IDs) / `.json` prompt files (incl. `qwen4-bench12-serve.json`) + `SHA256SUMS.txt` + `gen_long_ctx.py` + `benchmarks/eval_kl_bootstrap.py`.
  - Replaced `n = 307` KL numbers with large-sample teacher-forced KL + 10,000-resample 95% prompt-cluster bootstrap CIs (`vs Q8_0 reference, not BF16`):
    - Flash-Next (`N = 12, n_pos = 2,017`): `FITQ-3.4bpw` `0.01506 [0.0112, 0.0196]` (`1.84× [1.52×, 2.15×]` lower KL than `NL3-CNY256`, strictly monotonic across all 7 tiers).
    - Qwen4-35B-A3B (`N = 27, n_pos = 4,946`): `FITQ-2.2..5.1bpw` `0.51530 → 0.04593` (`4.5bpw` `0.07574 [0.0626, 0.0899]`).
  - **Direct 100% Pure-Stock `877.5 MHz` Strict (`--no-relax`) & Relax Benchmarks**:
    - Flash-Next: `NL3-CNY256` `#120` Strict `235.82` / `dmtp` `246.60`; `FITQ-3.4bpw` `4D` Strict `142.98` / `dmtp` `161.98` / Relax `229.55 tok/s`.
    - Qwen4 `FITQ-4.5bpw` `bench12`: S1 `141.46`, `@emb` Strict `223.38`, `4+1 DMTP` Strict `254.27` / Relax `269.60`, `calib4` Strict `286.69`, `R=8` `703.30`.
    - Qwen4 `FITQ-4.5bpw` S4 `4K..128K`: `4,540..4,273` (`hi+lo`) / `6,190..7,938..6,354 tok/s` (`pf_hi`); `3.4bpw` `DMTP` Strict `257.42` / Relax `262.66`, S4 `32K` `5,158 / 8,054`.
    - Qwen4 `FITQ-2.2bpw` (`1×16GB` core-in-VRAM `+ 11.52 GB` RAM PLE): Strict `112.46` / Relax `133.31`, S4 `4K` `1,975 / 2,846` / `16K` `1,633 / 2,262 tok/s`.
  - Documented codebase scale (`237` files, `166,667` LOC, six `>= 200 KB` `.cuh` files, `482` `VX_*` strings) and modularization roadmap in `docs/ARCHITECTURE.md`.
  - **Verification Gates**: Host & Volta `sm_70` CUDA `-DVX_WERROR=ON` (0 warnings), `CTest 9/9 PASS`, `vx gpu-kcheck` `0 failure(s)`, `vx-prefill pf-kcheck` `0 failure(s)`.
  - `vx-spec check` (Qwen4 & Flash-Next, default & `--mode reproducible`) `0 failures`, `ECC DBE = 0`.

### GGUF-Native FITQ-128 Quantization (`FITQ_T2..FITQ_T5`) & DFlash2/DMTP `Q8_0` Support

- **GGUF-Native FITQ-128 Codecs & Zero-Spill Volta `sm_70` Kernels**
  - **Files (core/quant)**: `src/core/ggml_types.{h,cpp}`, `src/quant/{fitq.h,dequant.cpp}`, `src/kern/{dense_register.h,registry.cpp}`.
  - **Files (kern)**: `src/kern/{fitq_kernels,deq,dense_gemv,dense_expert,hc3_expert,pf_gemm}.cuh`.
  - **Files (gpu/multi/spec)**: `src/gpu/{engine_impl.cuh,engine_kcheck.cu,engine_pf_gemm.cu}`, `src/multi/engine_track.cuh`, `src/spec/spec_drafter_kernels.cuh`.
  - Added all 6 GGUF-native FITQ-128 Hadamard-trellis formats (`FITQ_T2=58`, `FITQ_T2P5=59`, `FITQ_T3=60`, `FITQ_T3P5=61`, `FITQ_T4=62`, `FITQ_T5=63`, 128-element FWHT blocks).
  - Wired across CPU reference dequant, GPU dense GEMV (`dp4a` in `Mode::Default`, FP32 in `Reproducible`/`Exact`/`gpu-kcheck`), HC3 MoE `gulop`/`exp_down`, `fused_rp_v2_kernel<true>`, and S4 `pf_gemm`.
  - Achieved `STACK:0` / `LOCAL:0` across hot FITQ kernels (`decode_4steps_smem`, `int4`/`float4` loads, `ld.global.cs.nc.u32` streaming loads).
  - Uses unconditional warp-shuffle reductions avoiding Volta `sm_70` ITS divergent deadlocks.
  - **Verification**: `-DVX_WERROR=ON` (0 warnings, Host & CUDA `CTest 9/9 PASS`), `--mode reproducible --check-invariance` **`6/6 PASS, 0 bit differences`**, `vx gpu-kcheck` **`0 failure(s)`** across 38 formats.
  - All 6 FITQ `gpu-kcheck` metrics: dequant `0/40960` bit diffs, `dense2` FP32 `2.45–3.32e-08`, `pf_hi` `2.01–3.36e-05`.
  - `dense2-dp4a` rel-L2 `5.92–8.00e-03` (`0` diffs), `hc3-fitq` `nc=4` `1.14–1.20e-02` & `nc=1` `1.12–1.26e-02`.

- **DFlash2 / DMTP `Q8_0` Embedding & LM-Head Support (`src/spec/dflash2_engine.cuh`)**
  - Added `d2_embed_q8_0_kernel` and `d2_dequant_q8_0_to_f16_kernel` so `vx-p6-ko-dmtp` and `vx-p6-ko-dflash2-gen3` run drop-in on `Q8_0` targets (`VX-P6-Uncensored-FITQ-*`, `Q8_0`).

- **Verified Calibration-Free (Zero-Imatrix) 7-Tier `VX-P6-Uncensored-FITQ-*` Ladder (`2.2 → 5.1 bpw`)**
  - `Q8_0` dense + `BF16` router + FITQ-128 MoE; large-sample `N = 12, n_pos = 2,017` vs `Q8_0` reference, `10,000`-resample 95% cluster CIs.
  - **`FITQ-2.2bpw` (`37.4 GB`, `2.38 bpw`)**: `KL_mean = 0.06735 [0.0505, 0.0881]` (`9 GB` smaller than `NL3-XXS`, ratio `1.13× [1.00×, 1.27×]`).
  - `FITQ-2.2bpw` `3× V100` (`48 GB`, `PP-3`, `0` misses, `1,053 MHz` OC): No-MTP `68.39` · Strict `--no-relax` `126.30` · Relax `0.30` `139.71 tok/s`.
  - **`FITQ-3.4bpw` (`55.0 GB`, `3.50 bpw`)**: `KL_mean = 0.01506 [0.0112, 0.0196]` (`1.84× [1.52×, 2.15×]` lower KL than `NL3-CNY256` `0.02763`), `KL_med = 0.00032`, `argmax = 96.73%`.
  - `FITQ-3.4bpw` Pure Stock `877.5 MHz` `4× V100 NVLink` (`0` misses): S4 `4K/32K` `def hi+lo` `2,884.7 / 2,348.8` (`pf_hi` `4,093.4 / 3,856.3`), `128K f16 KV` verified on `4× 16 GB`.
  - `FITQ-3.4bpw` Decode: No-MTP `85.49` · MTP Strict `142.98` / Relax `197.62` · `4+1` `vx-p6-ko-dmtp` Strict `161.98` / Relax `229.55 tok/s`.
  - **`FITQ-3.7 / 4.2 / 4.5 / 5.1bpw` (`60.1 / 67.6 / 72.7 / 82.7 GB`)**: strictly monotonic `KL_mean = 0.00962 / 0.00742 / 0.00558 / 0.00290` (`KL_med` `0.00005`, `argmax 97.32–98.12%`).
  - `FITQ-4.2bpw` matches `T4-IQ4XS` (`70.6 GB`, `0.00737`) at `3 GB` less.

- **Documentation Overhaul & Precision Clarification**
  - **Files**: `README.md`, `README.ko.md`, `docs/{BENCHMARKS,MODELS,PRECISION_MODES,CLI_AND_ENV,ARCHITECTURE}.md`, `profiles/volta/README.md`, `CHANGELOG.md`, `tests/plan_fixture.cpp`, `CMakeLists.txt`.
  - Slimmed `README.md` (`97.8 KB → ~9 KB`) into a concise English front page with a pure-stock `877.5 MHz` headline table and split Korean into `README.ko.md`.
  - Moved full benchmark tables (Pure Stock `877.5 MHz` vs `1,053 MHz` OC, Strict `--no-relax` vs Relax `0.30`), model catalog, precision docs, and CLI/env reference into `docs/`.
  - Separated **strict lossless** (`--no-relax`, `--mode exact`, `--mode reproducible`, `temperature > 0`, grammar) from **relaxed greedy** (`--relax 0.30`, `prose=0.10`).
  - Noted relaxed acceptance is *not* strictly lossless and updated `vx-plan-fixture` PASS 27 to scan the split precision/CLI docs.

### 한국어 요약 (`v0.2.0` 포함 — FITQ-128 · Qwen4 · DMTP-v4 · 라이선스 정합화)

- **Hugging Face 28개 동반 모델 라이선스 정합화 (`README.md`, `README.ko.md`, `docs/MODELS.md`)**
  - `Qwen4-35B-A3B` 계열 10개 리포에 **Apache-2.0 `LICENSE`**, `Qwen3.8-Flash-Next` 계열 18개 리포에 **Qwen Community License 1.0** (`license_name: qwen-community-1.0` + `LICENSE`) 전문을 적용하고 문서에 구분 기재.
- **Qwen4-35B-A3B `DMTP-v4` 보조 드래프터 공개 (공식 12/7 MTP `e45bb95` + `FITQ-5.1bpw` 기반 재증류)**
  - `VX-Qwen4-35B-A3B-KO-FITQ-5.1bpw` (`KO-LoRA m=0.15` + 공식 12/7 `e45bb95` `blk.40` MTP `h_MTP`) strict on-policy `3,500` 시퀀스로 재증류해 [`karwin7664/Qwen4-35B-A3B-KO-DMTP-v4`](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-v4) (`770 MiB`) 공개.
  - `val=64`: `KL 3.3048 → 3.0838`, `p1 62.83% → 66.47%`, `E[τ_dmtp] 1.158 → 1.261` (`+8.9%`).
  - 무손실 패리티: `vx-spec check` **`0 failures`**, `VX_BENCH_GEN_HASH=1` `--policies none,chain7c0.5` **`dmtp_drafts = 81`** (`4/4` 프롬프트 `256/256` 토큰 `T=1` 일치), `--mode reproducible` **`0 failures`**, `ECC DBE = 0`.
  - 비경합 V100 A/B (`FITQ-5.1bpw` `bench12`): Relax `chain7c0.5` **`279.45 vs 266.18 tok/s`** (`τ 2.977 vs 2.802`, **`+13.27 tok/s`**), Relax `chain7` `269.12 vs 265.92`, Strict `247.38 vs 246.22` (한국어 5/6 우세).
  - `FITQ-4.5bpw` Strict 및 `vx bench` `N=1/2/4` 결과를 서버 B 장치 매핑·혼합 클럭 명세와 함께 `docs/BENCHMARKS.md`에 반영.
- **Volta `sm_70` FITQ-128 `nb4` 엑스퍼트, 병합 `Q8_0`/`BF16` 22비트 텐서코어, Qwen4 DMTP-v3 보정 및 배포 (PR #8)**
  - 공용 32비트 SMEM FITQ-128 디코더(`src/kern/fitq_smem_dec.cuh`), 무스필 `ff=512 nb4` MoE, `9 <= R <= 16` (`R = 16`) 병합 `Q8_0` (`l1x_q8_tc2_kernel`, `max_abs=2.67e-4`)·`BF16` (`router_fp16_hilo_kernel<IS_BF16=true>`, `9.90e-6`, `K == 2048`, `512 <= M0 <= 640`) 도입.
  - `--mode default`/`!sel.verify`/비배치불변 가드(`vx-spec check` `0 failures`, `VX_P15_*` 5종 `docs/CLI_AND_ENV.md` 문서화).
  - Qwen4 (`H=2048`) DMTP-v3 버킷 비용(`6.65 / 7.55 / 10.20 / 13.90 ms`), `dmtp_batch_min_cap = 3` (`N=2: 353.89` / `N=4: 421.60` steady · `446.04` overlap).
  - P0 `mtp_scatter_host_synced`, `sizing_only`, `cap_dmtp`·`dmtp_batch_cap` `max_depth` 상한 적용.
  - Hugging Face `karwin7664`에 Qwen4 공개 리포 9종 배포: 공식 12/7 MTP(`e45bb95`) 내장 타깃 GGUF 8종(`VX-Qwen4-35B-A3B-KO-FITQ-{2.2..5.1}bpw`, `KO-Q8_0`) + 보조 드래프터 1종(`Qwen4-35B-A3B-KO-DMTP-v3`).
  - `FITQ-4.5bpw` `bench12` `@embedded`: Strict `τ: 2.025 → 2.565` (`+26.7%`), Relax `τ: 2.149 → 2.720` (`255.83 tok/s`), `README.md`·`README.ko.md`·`docs/MODELS.md` 링크 연동.
- **네이티브 `Qwen4-35B-A3B` (`40L / H=2048 / 256E-K8`) 지원, DMTP-v3 및 `--lang-guard`**
  - `qwen4exp` 토폴로지·Volta `sm_70` 커널·`TP+EP`/`PP`/`1×16GB` 플래너·CPU 참조기·`@embedded` MTP·외부 GGUF(`IQ4_XS` + `mtp-Q8_0`) 호환 확장.
  - `minja.hpp` `sort` 필터·`/v1/models` `"qwen4-35b-a3b"` 자동 식별·`grow_after_capture()` VRAM OOM 축소 폴백(`wild_1x_relax --no-s1` `106.17 tok/s`, OOM 0건) 반영.
  - Qwen4 `L20/24/28/32/36` `attn_mix` 5-레이어 탭·버킷 비용(`7.05 / 7.95 / 11.10 / 15.50 ms`, `dmtp_min_t1_p=0.45`)·`assets/qwen4_ko_vocab64k_ids.txt` 추가 및 `tap_attn_mix` 수정(Flash-Next `#120` Strict `246.60 tok/s` 복구).
  - `--lang-guard off|auto|force` (`VX_LANG_GUARD`) / `--ban-mask` (`VX_BAN_MASK`) 통합(`komix15` CJK 누출 `0/15`, 중·일문·grammar 통과), 신규 제어 4종(`VX_LANG_GUARD`, `VX_BAN_MASK`, `VX_DFLASH2_TAP_MODE`, `VX_DFLASH2_TAP_LAYERS`) 문서화.
- **재현 프롬프트 커밋, 대표본 부트스트랩 KL 95% CI 및 100% 순수 스톡 `877.5 MHz` 직접 실측**
  - `benchmarks/prompts/` `.tok` (ASCII 쉼표 구분 십진 토큰 ID)·`.json` 59개 파일(`qwen4-bench12-serve.json`) + `SHA256SUMS.txt` + `gen_long_ctx.py` + `benchmarks/eval_kl_bootstrap.py` 커밋.
  - `Q8_0` 기준(`BF16` 아님) 10,000회 95% 부트스트랩 CI: Flash-Next `N=12, n_pos=2,017` (`FITQ-3.4bpw` `0.01506 [0.0112, 0.0196]`, **`1.84× [1.52×, 2.15×]`↓**).
  - Qwen4 `N=27, n_pos=4,946`: `0.51530 → 0.04593` (`4.5bpw` `0.07574 [0.0626, 0.0899]`).
  - 순수 기본 클럭 `877.5 MHz` 실측 (Flash-Next): `NL3-CNY256` `#120` Strict `235.82`/`dmtp` `246.60`, `FITQ-3.4bpw` `4D` Strict `142.98`/`dmtp` `161.98`/Relax `229.55 tok/s`.
  - 순수 기본 클럭 실측 (Qwen4): `4.5bpw` `bench12` S1 `141.46`/`@emb` `223.38`/`4+1 DMTP` `254.27`/`269.60`, `calib4` `286.69`, `R=8` `703.30`, S4 `4,540..4,273` / `6,190..7,938..6,354`.
  - Qwen4 `3.4bpw` DMTP `257.42`/`262.66`; `2.2bpw` `1×16GB` (`+ 11.52 GB` RAM PLE) `112.46`/`133.31`, S4 `4K` `1,975/2,846` · `16K` `1,633/2,262 tok/s`.
  - `docs/ARCHITECTURE.md`에 코드베이스 규모(`237` 파일, `166,667` LOC, 200 KB+ `.cuh` 6개, `VX_*` 482개)와 모듈화 로드맵 투명 기재.
- **GGUF 네이티브 FITQ-128 양자화(`FITQ_T2..T5`, 타입 `58..63`) 및 무스필 Volta `sm_70` 커널 구현**
  - 6종 FITQ-128을 CPU 참조, 밀집 `dp4a`/FP32 GEMV, HC3 MoE `gulop`/`exp_down`, 1-런치 융합 `route+plan+prep+FITQ quant_x`, S4 프리필에 통합하고 전 핫 커널 `STACK:0`/`LOCAL:0` 달성.
  - Host/CUDA `-DVX_WERROR=ON` 경고 `0`건, `CTest 9/9 PASS`, `vx gpu-kcheck`·`vx-prefill pf-kcheck`·`vx-spec check` `0 failure(s)`, `ECC DBE = 0` 검증 완료.

---

## [0.1.7] - 2026-12-05

### Security, Parser & Runtime Safety Hardening (30-Round 4-Domain Audit)

- **HTTP/1.1, WebSocket & Serving Hardening (`third_party/httplib/`, `src/serve/{http_server,cli,sched,openai,ollama,gpu_backend,grammar}.cpp`)**
  - Hardened `cpp-httplib` framing & concurrency: monotonic pre-auth header deadline (`Server::set_header_read_timeout`, default 10 s, 408 on timeout).
  - Added RFC 9112 §6.3 zero-length body handling when neither `Content-Length` nor `Transfer-Encoding` is set, plus bounded unread-body draining (`<= 64 KiB` / `50 ms`).
  - Preserved per-connection `SocketStream` pipelining, added RFC 9112/9110 header/chunked validation, atomic `Server::stop()`, `accept()` retry, and WebSocket partial I/O + payload bounds.
  - Added linear-time pre-DOM JSON key/node caps (blocking `ordered_map` $O(n^2)$ amplification on OpenAI & Ollama) and per-request SSE `EventQueue` cap (`4 MiB`).
  - Hardened CLI/HTTP validation, scheduler admission/cancellation, RAII checkpoint guards, and loopback CSRF/DNS-rebinding guards (`403`/`415`).

- **Chat Template (`minja`) & Structured-Output (`GBNF` / `JSON Schema`) Hardening (`third_party/minja/`, `third_party/llama/vx_{gbnf,json_schema_to_grammar}.*`)**
  - Eliminated template recursion/UAF/integer-overflow classes and added shared render budget (`kMaxRenderWork = 2,000,000`) in `minja` (depth caps `24`/`32`/`48`, `16 MiB` output cap).
  - Added heap-owned `ForNode` cycle state, snapshot iteration, cyclic container rejection, and strict 64-bit integer & NaN-safe ordering in `minja`.
  - Hardened `vx_gbnf` & `vx_json_schema_to_grammar`: depth caps (`64`), rule/element/visit/copy budgets, RFC 6901 `$ref` (zero remote fetch), `std::regex`-free escaping.
  - Added bounded `allOf` intersection, UTF-8/surrogate-safe `_not_strings()`, and CSR precomputed rule expansion.

- **Core Engine, Multi-GPU, Offload/Tier, Speculative Runtime, Packaging & Downloader Hardening**
  - **Files**: `src/{gpu,kern,multi,offload,tier,prefill,spec,cli}/`, `scripts/{vx_mtp_fetch.py,cx_verify.sh}`, `CMakeLists.txt`.
  - Added load-time PLE row-range checks (decode + S4 prefill), TP+EP GDN shard bounds checks, `SafetensorsFile` file-size/byte checks, and single-call `dlerror()` safety.
  - Added DFlash2 early-ingest failure tracking & slot invalidation, exception-safe `KvPagePool` pre-reservation, RAII prefix-checkpoint guards, and shared KV-mode & `--max-context` validation.
  - Added `VX_WERROR=ON` CUDA warning promotion (`-Werror=all-warnings`, `-Xcompiler=-Werror`).
  - Hardened `scripts/vx_mtp_fetch.py` & `vx fetch-mtp`: send `HF_TOKEN` only to `https://huggingface.co` (`VX_MTP_MIRROR_TOKEN` for mirrors, origin shown in prompt).
  - Keeps pinned `de4b8e4d` SHA-256 on mirrors unless `--allow-custom-manifest-hashes` is passed, verifying SHA-256 on `.part` before atomic `os.replace`.
  - Installed `LICENSE` & `THIRD_PARTY_NOTICES.md` under `share/licenses/voltaxceed/`, preserved Volta `70-real` in `scripts/cx_verify.sh`, and added `SECURITY.md`.
  - Expanded tests (`tests/close_fixture.cpp`, `tests/plan_fixture.cpp`, `tests/quant_30fmt_fixture.cpp`, `tests/test_mtp_fetch_offline.py`) and host CI + install smoke tests (`.github/workflows/ci.yml`).

### Experimental: Native DMTP (`T1`-Conditioned Parallel Continuation) Drafter Support

- **Native DMTP Checkpoint Auto-Detection & Fused `M=1` Q8 Conditioner (`src/spec/dflash2_engine.cuh`)**
  - Auto-resolves `model.safetensors`, `model-00001-of-00001.safetensors`, or direct `.safetensors` paths and detects `mtp_prefix_conditioner.linear_fc.weight` (`norm1`, `norm2`, `linear_fc`).
  - Added single-pass fused `M=1` Q8 GEMV + residual (`d2_q8_gemv_add_kernel<4>`, `0` SMEM, `0` split-K, in-place add into slot 1) with FP16 fallback.
  - Added CUDA-Graph `M = B - 2` (`T2..T7`) continuation drafting (`run_draft_block_dmtp_staged`).

- **Async P2P / Worker-0 Pipelining, `T1` Confidence Gate & Discrete Bucket-Aware Cutoff**
  - **Files**: `src/spec/dflash2_bridge.h`, `src/spec/dflash2_stub.cpp`, `src/spec/dflash2_cuda.cu`, `src/spec/spec_step_runtime.cuh`.
  - Stages Native MTP pass-0 post-norm `mixed` hidden state via `cudaMemcpyPeerAsync` (pinned host fallback, `VX_DMTP_P2P`).
  - Overlaps DMTP draft execution on `Worker 0` (`kick_dmtp_async`, `VX_DMTP_EARLY_KICK`) with `ple_ahead_new`, `TreeBuilder`, and suffix matching.
  - Added `T1` confidence gate (`VX_DMTP_MIN_T1_P=0.55` / `VX_DMTP_MIN_T1_P_RELAX=0.40`), bucket cutoff (`R ∈ {2, 4, 8, 16}`, `VX_DMTP_BUCKET_COST=1`), `VX_DMTP_FULL=1`, and `cap_dmtp` `VX_PROSE_CAP3=1` fix.

- **Long-Context `max_context` Propagation Fix & Multi-Slot GPU-Batched DMTP (`N = 1..8`)**
  - **Files**: `src/spec/dflash2_{bridge.h,stub.cpp,engine.cuh,cuda.cu}`, `src/spec/spec_{env_config,step_runtime}.cuh`.
  - Fixed pipeline init where `dflash2_init_session(mf)` ran before `MultiEngine` attached `E` (clamping `max_ctx = 4096`); now propagates `cfg.max_context` (`max_ctx_hint`).
  - Added multi-slot GPU-batched DMTP (`kv_slots <= 8`, per-slot KV pool with free-VRAM guard, batched T1 conditioner, block-isolated GDCC, batched sliding-window GQA).
  - Added single-pass `N × (B-2)` 64K Q8 LM-head, parallel `N`-CTA CandidateSelector, and amortized cutoff while keeping `N == 1` slot-0 CUDA Graph untouched (`N = 4` `fnv1a` `256/256` exact).

- **Phase 1C–3 DMTP Serving Optimization, S4 Tensor-Core 5-Layer Tap Prefill & Contiguity Hardening**
  - **Files**: `src/spec/dflash2_{bridge.h,stub.cpp,cuda.cu}`, `src/spec/spec_{env_config,step_runtime}.cuh`, `src/prefill/pf_engine.cuh`, `src/cli/vx_main.cpp`, `src/serve/cli.cpp`, `scripts/cx_verify.sh`.
  - **S4 Tensor-Core 5-Layer Tap Capture (`VX_DFLASH2_S4_PREFILL=1`)**: Captures `L5/15/25/35/45` HC-mean taps in S4 prefill (`d2_pf_tap` + `pf_tpep_allgather_hyper`), cutting `12K` TTFT **`26.25 s → 5.89 s` (`4.46×`)**.
  - Verified `S1 == S2` **`0 mismatches`** across unaligned lengths (`257`, `513`, `2,051`, `4,099` tokens, `4,099t` S4 `2,951.5–2,983.7 tok/s`) on DMTP and DFlash2 Gen3.
  - **Zero-Overhead Auto-Fallback (`VX_DMTP_BATCH_MIN_CAP=4`) & `MTPHID1` (`VX_DFLASH2_DUMP_MTP_HID=1`)**: Falls back to Native MTP (`dmtp_multi_bypass`) when `cap < 4`.
  - High-concurrency parity: `N=4` `486.95 → 498.37 tok/s`, `N=8` `529.23 → 551.89 tok/s` (within `<1%` of Native MTP `557.01 tok/s`).
  - Bilingual KO+EN `vx-p6-ko-dmtp`: `#120` Relax **`299.32 tok/s`** (`τ = 4.294`), `512..12K` S4 6-range Relax avg **`222.07 tok/s`**, `N=2` Strict **`398.57 tok/s`**.
  - **Serving Contiguity**: Added `dflash2::invalidate_req()` & `slot_kv_valid`/`slot_kv_end` across `load_slot_local()`, `restore_prefix_checkpoint()`, `step_certain()`, and `N >= 2`.
  - Added explicit `PrefillRoute::S4` unsupported topology / `R.ride` completeness guard in `prefill_hch()`.
  - Preserved slot 0 in `worker0` across `N=2 → N=1`, separated non-chain disarm from `multi_bypass`, and added `vx --version`/`-V` aliases and portable `cpu_pause()`.
  - **Live 6× V100 Audit**: `vx bench --mode reproducible --check-invariance --cancel-after 8 --turns 2` passed with **`0 mismatch(es)`** across `N=1,2,4,8`.
  - Verified `1/1`, `2/2`, `4/4`, `8/8`, cancel `7/7`, and parked/radix turn reuse (`tokens same`) on `vx-p6-ko-dmtp` & `vx-p6-ko-dflash2-gen3`.
  - **Live `vx serve` HTTP Audit**: Cold `4.9K` S4 → Warm Radix hit (**`6,033 → 198.2 ms`**, **`30.4×`**), parked reuse, `N=2 → N=1`, `N=4/8` SSE, abort recovery (`errors: 0`, `active: 0`).
  - Also verified `json_object`, sampling, Ollama `/api/generate` & `/api/chat`, `vx gpu-kcheck` (`0 failure(s)`), `vx sim` (`21/21`, `0` violations), ASan+UBSan (`9/9 CTest`), `ECC 0` / `Xid 0`.
  - *Experimental status*: auto-activated only when `VX_DFLASH2_MODEL` points to a DMTP checkpoint (e.g., [`karwin7664/vx-p6-ko-dmtp`](https://huggingface.co/karwin7664/vx-p6-ko-dmtp); Native MTP and `4+1` DFlash2 unchanged).

### 한국어 요약 (`v0.1.7` — 30라운드 + 공개 전 최종 감사 하드닝 및 실험 기능 마감)

- **보안 · 파서 · 런타임 · 패키징 전면 하드닝**
  - **HTTP/1.1 · WebSocket · 서빙**: `cpp-httplib` 사전 인증 헤더 타임아웃(`Server::set_header_read_timeout`, 10초, 408), RFC 9112 §6.3 무길이 0B 고정, 드레인 상한(`<= 64 KiB`/`50 ms`), 원자적 `Server::stop()`, WebSocket 경계 강화.
  - OpenAI/Ollama 선형 사전 DOM JSON 키·노드 상한, SSE 느린 소비자 `4 MiB` 백로그 취소(`EventQueue`), CLI/HTTP 검증·RAII 가드·루프백 보안(`403`/`415`) 보강.
  - **채팅 템플릿(`minja`) 및 구조화 출력(`GBNF` / `JSON Schema`)**: `minja` 작업 예산(`kMaxRenderWork = 2,000,000`), 깊이 상한(`24`/`32`/`48`), 스냅샷 순회·순환 차단·`16 MiB` 출력 제한·64비트/NaN 안전 비교 도입.
  - `vx_gbnf`·`vx_json_schema_to_grammar` 깊이/규칙/원소/복사 상한, 원격 `$ref` 차단 RFC 6901 해석, `std::regex` 제거, UTF-8 안전 `_not_strings()`, CSR 규칙 확장 하드닝.
  - **코어 · 멀티GPU · DFlash2/DMTP · 플래너**: PLE 행 범위·GDN 샤드 경계·`SafetensorsFile` 크기 검증, 단일 `dlerror()`, DFlash2 조기 실패 무효화.
  - `KvPagePool` 예외 안전, KV 모드·`--max-context` 검증, `VX_WERROR=ON` (`-Werror=all-warnings`, `-Xcompiler=-Werror`) 반영.
  - **다운로더 · 패키징**: 공식 `https://huggingface.co` 한정 `HF_TOKEN` (`VX_MTP_MIRROR_TOKEN` 분리), 미러 핀드 해시(`--allow-custom-manifest-hashes` 시만 우회), `.part` 해시 후 원자 교체.
  - `scripts/cx_verify.sh` Volta `70-real` 보존, `share/licenses/voltaxceed/` 라이선스 설치, GitHub Actions CI (`.github/workflows/ci.yml`), `SECURITY.md` 추가.
- **DMTP (`T1` 조건부 병렬 드래프터) 최적화(Phase 1C–3), S4 5-레이어 탭 프리필 및 서빙 연속성 하드닝**
  - `VX_DFLASH2_MODEL`에 DMTP 체크포인트(`mtp_prefix_conditioner.*`) 지정 시 자동 활성화되며 기존 Native MTP·DFlash2 경로에는 영향이 없음.
  - `M=1` 퓨즈드 Q8 GEMV+Residual, Pass 0 `mixed` 비동기 P2P + `Worker 0` 조기 발사(`kick_dmtp_async`), `T1` 게이트(`VX_DMTP_MIN_T1_P`), 이산 버킷(`R=2/4/8/16`, `VX_DMTP_BUCKET_COST`), `max_ctx` 전파 및 멀티슬롯 DMTP(`N=1..8`) 구현.
  - **S4 5-레이어 탭 추출(`VX_DFLASH2_S4_PREFILL=1`)**: `12K` TTFT **`26.25 s → 5.89 s` (`4.46×` 단축)**, 홀수 길이(`257`/`513`/`2,051`/`4,099`) `S1 == S2` **`0 mismatches`** 실증(DMTP·DFlash2 Gen3).
  - **고동시접속 폴백(`VX_DMTP_BATCH_MIN_CAP=4` + `dmtp_multi_bypass`)**: `N=4` **`498.37`**, `N=8` **`551.89 tok/s`** (Native `557.01` 대비 무오버헤드).
  - **한/영 증류 `vx-p6-ko-dmtp`**: `#120` Relax **`299.32`** (`τ=4.294`), `512..12K` 평균 **`222.07`**, `N=2` Strict **`398.57 tok/s`**.
  - **서빙 무결성 & 6× V100 최종 검수**: `dflash2::invalidate_req()`·`slot_kv_valid`/`slot_kv_end`로 Radix·스냅샷·`N=2→N=1`·비체인·명시적 S4 전 경로 보호.
  - `vx bench --mode reproducible --check-invariance` **`0 mismatch(es)`** (DMTP `N=1..8` + Gen3 `N=1..2`, cancel·turn 재사용), ASan+UBSan `9/9 CTest`, `gpu-kcheck` `0`, `ECC 0`/`Xid 0`.
  - 라이브 HTTP: `4.9K` Cold → Warm Radix `198.2 ms` (`30.4×`), `N=2→1`/`N=4`/`N=8` SSE, Abort 복구, `json_object`, Ollama 검증 완료.

---

## [0.1.6] - 2026-12-01

### Hybrid / Multi-Group `StageGroup` Tensor Core S4 Prefill, `TP+EP`/`Hybrid` Radix Prefix Cache & Live HTTP Load Verification

- **Generalized Hybrid / Multi-Group `StageGroup` S4 Chunked Prefill**
  - **Files**: `src/prefill/{pf_engine.cuh,engine_track.cuh}`, `src/spec/{prefill_bridge.h,spec_step_runtime.cuh}`, `src/multi/{multi_engine.{h,cpp},split_plan.cpp}`.
  - Enabled Tensor Core S4 chunked prefill across arbitrary `StageGroup` chains (`1PP + TP-4`, `Dual TP-2 -> TP-2`, `Dual TP-4 -> TP-4`, `1PP + Dual TP-2 -> TP-2`, `TP-4 -> 1PP`) via `run_hch_prefill_hybrid()`.
  - Added multi-rank `PfPipe::Stage` (`in_done_ranks` / `in_rec_ranks`, `pp_rank`, `pp_is_sender`, `balanced_passes`).
  - Uses double-buffered NUMA-local pinned host staging (`pipe.host_link = true`, zero cross-group P2P DMA, strict `AMD-Vi`/`VT-d` IOMMU safe) for inter-group 1-to-W broadcast.
  - Preserves per-group NVLink P2P or Host-L3 `PfTpEp` AllReduce (`MultiEngine::group_tp_ep_host_link()`), synchronized terminal `VX_S4_MTP_BATCH`, and non-terminal `TP+EP` head/workspace guards.
  - Preserves **zero deferred S4 reservation** (`prefill_workspace_bytes = 0`, `ws_lend` disabled at load) on Hybrid prefix `PP` and `TP+EP` ranks so **100% VRAM residency (`0` misses)** holds.
  - Lazily sizes S4 workspaces within live free VRAM with automatic `PfWorkspaceOom` fallback down to `chunk = 128`.

- **Copy-on-Write Radix Prefix Cache & Multi-Rank Snapshots on `TP+EP` and `Hybrid` (`src/serve/gpu_backend.cpp`, `src/spec/spec_step_runtime.cuh`)**
  - Unlocked CoW Paged KV + Radix Prefix Cache + GDN/MTP checkpoints (`info_.radix_cache` & `info_.snapshots`) across `TP+EP` and `Hybrid` (`paged_ckpt_ok = se_->paged_kv_enabled()`).
  - Fixed `restore_prefix_checkpoint()` to restore `n_mtp` & `pend` across all `m_tp_active` terminal `TP+EP` ranks (with explicit `cudaStreamSynchronize(stg->E->st)` after `install_request_kv_pages`).
  - Fixed `slot_regions()` / `mtp_regions()` to index `d_pend` by `pend_stride()` instead of `Rm + 1` for safe multi-slot serving when `pend_cap > Rm + 1`.

- **Live 6× Tesla V100 (`2 PIX x8 + 4 NV2`, `1,053 MHz`) Verification (`tests/plan_fixture.cpp` `PASS 33.8`)**
  - **Build & Hygiene**: CUDA `sm_70` (`build-volta`) & host (`-DVX_CUDA=OFF`) build `-DVX_WERROR=ON` (`0` warnings), **CUDA `CTest 9/9` (`12.49 s`)**, **host `CTest 9/9` (`9.12 s`)**, **`vx sim` (`21/21`, `0.15%` regret, `0` violations)**.
  - **Live `Dual TP-2 -> TP-2` (`NL3-CNY256`, `27@2+2`, `4× NV2`)**: 4,096-token Hybrid S4 (`hilo`) **`2,516.4 tok/s`** (`1.628 s`, `4` passes `chunk 1024`, `0` misses, **`25.4×`** vs S1).
  - MTP batch `4,095` rows in `0.023 s` + decode **`231.85 tok/s`** (`0` misses, `S1 == S2` `0 mismatches`).
  - **Live `vx serve` HTTP Concurrent `N=4` SSE + Radix Prefix Cache + Mid-Stream Abort**:
    - **`TP+EP-4` (`NL3-CNY256`, `--stages 2,3,4,5 --ctx 4096 --slots 4`)**: Cold `N=4` (`~2,914`-tok prompt) `7.059 s` (S4 up to **`3,205.0 tok/s`**).
    - Warm Radix Hit `N=4` **`1.430 s`** (**`4.94×`** wall speedup); mid-stream abort recovery **`errors: 0`**, `cancelled: 1`, `active: 0`.
    - **`Hybrid 1PP+TP-4` (`T4-IQ4XS`, `--stages 0,2,3,4,5 --ctx 4096 --slots 4`)**: Zero deferred S4 (`0` OOM, `0` spills; lazy S4 `300–378 MB`), S4 **`1,952.6–2,281.0 tok/s`**.
    - Cold `N=4` `9.919 s` → Warm Radix Hit **`1.656 s`** (**`5.99×`** wall speedup); mid-stream abort recovery **`errors: 0`**, `cancelled: 1`, `active: 0`.

### 한국어 요약 (`v0.1.6`)

- **일반화 `Hybrid` / 멀티-그룹 `StageGroup` 텐서 코어 S4 청크드 프리필 구현**
  - `1PP + TP-4`, `Dual TP-2 -> TP-2`, `Dual TP-4 -> TP-4`, `1PP + Dual TP-2 -> TP-2`, `TP-4 -> 1PP` 임의 `StageGroup` 시퀀스에서 S4 프리필(`run_hch_prefill_hybrid`) 지원.
  - 그룹 간 NUMA 고정 브로드캐스트(엄격 IOMMU 호환), 그룹별 NVLink/Host-L3 `PfTpEp`, 다중 랭크 종단 `VX_S4_MTP_BATCH`를 지원.
  - Hybrid 접두사 `PP`와 `TP+EP` 랭크 모두 **지연 S4 예약 0바이트** (`prefill_workspace_bytes = 0`)를 유지해 디코드 **100% VRAM 상주(`0` misses)**를 보존하며, 여유 VRAM 내에서 워크스페이스를 산정(`PfWorkspaceOom` 시 `chunk = 128` 폴백).
- **`TP+EP` 및 `Hybrid` CoW Radix Prefix Cache · 다중 랭크 스냅샷 활성화**
  - `gpu_backend.cpp`의 `TP+EP`/`Hybrid` Radix·스냅샷 차단을 해제하고, `restore_prefix_checkpoint()`의 모든 `m_tp_active` 종단 랭크 `n_mtp`/`pend`·페이지 테이블 동기 복원 및 `slot_regions()`/`mtp_regions()` `pend_stride()` 오프셋을 통일.
- **실기 `6× V100` (`2 PIX x8 + 4 NV2`, `1,053 MHz`) 최종 검증 통과**
  - CUDA·호스트 `-DVX_WERROR=ON` 경고 `0`건, **`CTest 9/9 PASS`**, `vx sim` `0` 위반; **`Dual TP-2 -> TP-2` (`NL3-CNY256`)** 4K S4 **`2,516.4 tok/s`** (`1.628 s`, `0` misses, **`25.4×`**) + 디코드 **`231.85 tok/s`** (`0 mismatches`).
  - **`vx serve` `N=4` SSE + Radix + 중도 중단 복구 (`errors: 0`·슬롯 누수 `0`)**:
    - `TP+EP-4` (`NL3`) Cold `7.059 s` → Warm **`1.430 s`** (**`4.94×`**, S4 `3,205.0`); `Hybrid 1PP+TP-4` (`T4`) Cold `9.919 s` → Warm **`1.656 s`** (**`5.99×`**, S4 `1,952.6–2,281.0 tok/s`).

---

## [0.1.5] - 2026-12-01

### Multi-Island NVLink + Mixed-PCIe Topology Planner, Multi-Group `TP+EP` Chaining & NVLink-Aware DP Replicas

- **NVLink Island Pair Disambiguation & Bidirectional P2P Calibration (`src/probe/probe_cuda.cu`)**
  - Queries active NVLink remote PCI bus IDs via `nvmlDeviceGetNvLinkRemotePciInfo_v2` (with legacy fallback) and evaluates `PairTopo::NvLink` **after** `measure_p2p_pair_bandwidth()`.
  - Requires direct remote-PCI match or sustained NVLink P2P bandwidth (`>= 40 GB/s` bi-dir / `>= 28 GB/s` uni-dir) so cross-island PCIe P2P is never misclassified as NVLink.
  - Fixed `measure_p2p_pair_bandwidth()` bidirectional byte accounting (`2*bytes` A→B + `2*bytes` B→A = **`4.0 * bytes`** vs `2.0 * bytes`).
  - Restores true `NV2` BW (`~88 GB/s` vs `~44 GB/s < 50 GB/s`) so `find_nvlink_islands()` detects `NV1`/`NV2` cliques accurately.

- **`K = 8` Dense TP Sharding Parity (`src/multi/split_plan.cpp`, `src/spec/spec_env_config.cuh`)**
  - Aligned dense TP sharding with `src/gpu/engine_impl.cuh` (`(!shc_want || D_full.HC % tp_world == 0)`).
  - Keeps dense `TP` active for `qwen4exp` (`hc_count = 4`) on `8× V100` (`NV8`) instead of dropping `tp_dense_on`.

- **Generalized Multi-Group `TP+EP` Runtime Chaining (`src/gpu/engine_impl.cuh`, `src/multi/`, `src/spec/`)**
  - Generalized `ParallelMode::Hybrid` from one terminal `tp_stage_begin` group to arbitrary `StageGroup` chains (`PP` size `1` & `TP+EP` `W ∈ {2, 4, 8}`).
  - Supported orders: `Dual TP-4 -> TP-4`, `Dual TP-4 -> TP-2`, `1PP + Dual TP-2 -> TP-2`, `1PP + TP-4`, `TP-4 -> 1PP`.
  - Added per-group `TpLaunchPool`s, non-terminal `TP+EP` `s7` handoff (`pp_out` + `pp_in_host_link`), and group-level `VX_L1_PW` overlap.
  - Added explicit `--parallel hybrid --split CUTS@G0+G1+...` CLI syntax (`--split 24@4+4`, `--split 27@2+2`, `--split 10,29@1+2+2`).

- **Unified Clique-Aware Multi-GPU Planner & Exact `TP+EP` S2 Sizing (`src/multi/split_plan.h`, `src/multi/split_plan.cpp`)**
  - Extracts maximal NVLink cliques (`find_nvlink_islands`, `NV1`/`NV2` `PairTopo::NvLink`) over the full GPU pool **before** subset truncation.
  - Compares Single-Clique `TP+EP`, Multi-Island `Dual TP+EP`, Clique-Aware `Hybrid` (heterogeneous DP prefix + terminal NVLink `TP+EP`), `PP + Dual TP+EP`, and `PP`.
  - Uses calibrated `0.90 GB` fixed TP+EP headroom, `< 0.85 GB` starvation guard, and L1 pipeline cadence scoring (`0 / 60` suboptimal full-VRAM `PP` fallbacks across 60 simulated topologies).
  - Added CPU-side `PlanIn::spec_measure_tp_fn` (`spec::internal::measure_stage` with `ep_world = K` and `is_hybrid` `l1_pw`).
  - Stops `plan_tp_ep_range()` from overestimating S2 scratch with unsharded `ep_world = 1` (`PASS 33.7`).

- **NVLink-Island-Preserving DP Replica Partitioning (`src/serve/cli.h`, `src/serve/cli.cpp`, `src/serve/gpu_backend.cpp`)**
  - Added `probe_multi_topology` to `GpuHooks` and `group_dp_replicas_by_topology()` so `--replicas N` keeps NVLink islands intact instead of slicing contiguous GPU indices across replicas.

- **Live 6× Tesla V100 (`2 PIX x8 + 4 NV2`) & Unit Verification (`tests/plan_fixture.cpp` `PASS 33`)**
  - **Build & Hygiene**: **CUDA `CTest 9/9 PASS`** (`14.97 s`, GPU `PASS 32`, `PASS 33.1–33.7`) & host `-DVX_CUDA=OFF -DVX_WERROR=ON` **`CTest 9/9 PASS`** (`0` warnings).
  - Verified `vx sim` (`21/21` rigs, `1200/1200` asymmetric DP, `0` violations).
  - **Live Multi-Group `Dual TP-2 -> TP-2`** (`NL3-CNY256`, `27@2+2`, `VX_L1_PW=1`, `0` misses, `1.03–1.76 GB` free): **`218.08 tok/s`** lossless greedy (`S1 == S2` `0 mismatches`, `7.9 μs` send / `12.3–13.3 μs` recv).
  - **Live Zero-Flag `5×` (`1 PIX + 4 NV2`) & `6×` (`--stages auto`) `T4-IQ4XS` (`70.6 GB`)**: auto-selects **`Hybrid PP[0,10) -> TP-EP-4[10,48)`** (`0` misses, `0.61–1.44 GB` free).
  - Reaches **`190.83 tok/s`** (`0 mismatches`, `3.38×` vs `56.48` spilling `PP-5`) and **`202.68 tok/s`** (`+21.7` vs `180.99` `PP-5`); zero-flag `6×` `NL3-CNY256` auto-picks `TP-4(2,3,4,5)` at **`243.77 tok/s`** (`0 mismatches`).

### 한국어 요약 (`v0.1.5`)

- **다중 NVLink 아일랜드 + 혼합 PCIe 토폴로지 프로브 · 플래너 · 멀티-그룹 `TP+EP` 체이닝 구현 및 실기 6× V100 검증 완료**
  - `probe_cuda.cu`에 NVML 원격 PCI 조회(`nvmlDeviceGetNvLinkRemotePciInfo_v2`) + 실측 P2P 기준(`>= 40 GB/s` 양방향 / `>= 28 GB/s` 단방향) 도입 및 양방향 바이트 계산(`4.0 * bytes`) 수정으로 `NV2` (`~88 GB/s`) 아일랜드 오인식·누락 해결.
  - `K=8` (`8× NV8`) 밀집 `TP` 조건 통일, 임의 `StageGroup` 체인(`Dual TP-4 -> TP-4`, `Dual TP-2 -> TP-2`, `1PP + TP-4`) + L1 웨이브프런트 + `--split CUTS@G0+G1+...` 지원.
  - `PlanIn::spec_measure_tp_fn` 정확한 `TP+EP` S2 실측 콜백 및 `--replicas N` NVLink 아일랜드 보존(`group_dp_replicas_by_topology`) 구현.
  - **실기 `6× V100` (`2 PIX x8 + 4 NV2`) 검증**: CUDA **`CTest 9/9`** (`PASS 32`/`33`), **`Dual TP-2 -> TP-2`** (`27@2+2`, **`218.08 tok/s`**, `0` misses, `0 mismatches`).
  - 무플래그 `6×` `NL3-CNY256` 자동 `TP-4(2,3,4,5)` (**`243.77 tok/s`**, `0 mismatches`), `5×`/`6×` `T4-IQ4XS` 자동 **`Hybrid PP[0,10) -> TP-4[10,48)`** (**`190.83`** / **`202.68 tok/s`**, `0` misses, `0 mismatches`).

---

## [0.1.4] - 2026-12-01

### Multi-Stage High-Bit Offload OOM Fix & Verified `2.96 → 16.00 bpw` `6× V100` Roofline Sweep

- **Multi-Stage Offload `s3:grow` Margin Fix (`src/offload/engine_track.cuh`)**
  - Raised post-capture multi-stage `s3:grow` VRAM reserve (`96 / 32 MB →` **`192 / 128 MB`**), preventing `check_link()` `probe_alloc` OOM on high-bit offload (`build-volta` `0` warnings, `CTest 9/9`).
  - Unblocked `4× V100 NVLink` RAM-offload inference on **`T6-Q6K-Q80` (`95.02 tok/s`)** and full 16-bit **`BF16` (`32.29 tok/s`, 32K S4 prefill `333.6 tok/s`)**.
  - *Note*: `6×` heavy offload on `Q8_0`/`BF16` remains constrained by shared single-PLX uplink + 6-stage `probe_alloc` headroom; `4× NVLink` is recommended for `8.5–16 bpw`.

- **Verified Full Precision-Spectrum (`2.96 → 16.00 bpw`) Physical `6× Tesla V100-SXM2-16GB` (`96 GB`, `2 PIX x8 + 4 NV2`, `1,053 MHz`, `ECC 0/0/0/0/0/0`) Benchmarks**
  - **`NL3-XXS` (`2.96 bpw`, `46.5 GB`)**: `3× NV2` **`187.24 tok/s`** (32K `3,528.2`) · `4× NV2` **`272.70 tok/s`** (`chain7c0.5`; 32K `5,841.5`).
  - **`NL3-CNY256` (`3.55 bpw`, `55.5 GB`)**: `4× NV2` S4 32K record **`5,850.1 tok/s`** (`5.61 s`, 16K `5,884.3`).
    - `4+1 PIX` DFlash2 `B=16`: Base **`301.56`** / Uncensored **`276.16`** (`commit 0.0065–0.0072 ms`, `poll_nr=0`; dedicated root port `318.64` / `315.47`).
  - **`T4-IQ4XS-IQ4NL` (`4.36 bpw`, `70.6 GB`) & `NL4` (`4.36 bpw`, `71.3 GB`, `5×` `0` misses)**:
    - `T4` `Hybrid 1+4` **`183.22`** (`PIX` `174.15`) / `PP-5` `165.92` / 32K **`4,140.4`**; `NL4` `PP-5` **`173.58`** (`+7.7`) / `Hybrid 1+4` `164.59` / 32K **`3,680.2 tok/s`**.
  - **`T5-Q5K-Q51` (`5.72 bpw`, `90.8 GB`)**: `4× NV2` offload `65.50` (32K `829.6`) → **`6×` (`96 GB`, `99.1%` VRAM) `151.89 tok/s` (`2.32×`)** · 32K **`1,185.5 tok/s`**.
  - **`T6-Q6K-Q80` (`7.21 bpw`, `114.2 GB`)**: `4× NV2` offload **`95.02 tok/s`** · `6×` offload **`87.28 tok/s`** · 32K **`659.9 tok/s`**.
  - **`Q8_0` (`8.50 bpw`, `133.7 GB` sharded)**: `4× NV2` single-PLX **`78.69 tok/s`** (multi-root PCIe x8 `877.5 MHz` baseline: **`88.14 tok/s`**, 32K `742.3`).
  - **Full 16-Bit `BF16` (`16.00 bpw`, `251.5 GB`)**: `vx gpu-kcheck` **`0 failure(s)`** · `4× NV2` offload **`32.29 tok/s`** · S4 `4K/16K/32K` **`171.9 / 271.9 / 333.6 tok/s`** (`98.3 s` for 32K, zero OOM).

### 한국어 요약 (`v0.1.4`)

- **멀티-스테이지 고비트 오프로드 OOM 수정 (`src/offload/engine_track.cuh`)**
  - 멀티-스테이지 `s3:grow` 여유 마진을 `96/32 MB → 192/128 MB`로 상향(`CTest 9/9 PASS`)해 고비트 `4×` 오프로드(`T6 95.02 tok/s`, 원본 16비트 `BF16 32.29 tok/s`)를 안정화.
- **실기 `6× Tesla V100-SXM2-16GB` (`96 GB`, `1,053 MHz`, `ECC 0`) 전 비트폭(`2.96 → 16.00 bpw`) 최종 실측 완료**
  - `NL3-XXS` `272.70`, `NL3-CNY256` 32K **`5,850.1` 신기록**, `T4`/`NL4` `5×` `183.22`/`173.58`, `T5` `6×` **`151.89` (`2.32×`)**, `T6` `4×` **`95.02`** / `6×` `87.28`, `Q8_0` `78.69` (`88.14`), 원본 16비트 **`BF16` `32.29 tok/s` · 32K `333.6 tok/s`** 실측 달성.

---

## [0.1.3] - 2026-11-30

### Full Precision-Spectrum (`1.5–16 bpw`) Volta `sm_70` Optimization & Pure-Volta Documentation Overhaul

- **AVX2 Inline High-Bit Offload Decoders (`src/offload/cpu_kernels.cpp`)**
  - Replaced scalar `quant::dequant_row` fallback in `gu_rows_t` with bit-exact inline AVX2 decoders `dec_q4k`, `dec_q5k`, and `dec_q6k` (`max_abs = 0.000e+00`, 0 ULP vs reference).
  - Single-core EPYC speedups: **`Q4_K` `365.3 → 49.0 μs` (`7.46×`)**, **`Q5_K` `387.3 → 70.7 μs` (`5.48×`)**, **`Q6_K` `704.5 → 58.9 μs` (`11.96×`)**, plus AVX2 `Q8_0` (`4.06 GB/s/core`) & `BF16` (`8.58 GB/s/core`).

- **Volta `sm_70` High-Bit GPU Kernel Coverage (`src/kern/dense_expert.cuh`, `src/arch/volta/arch_pf_gemm_hook.cuh`)**
  - Added **`DN4<T_BF16>`** and **`DN4<T_F16>`** (`GB=256, AL=4, NC=17`, `44.16 KB` SMEM `< 48 KB`) to v4 `expert_down4_kernel`.
  - Extended Volta `sm_70` `T64` shared-unpack dynamic-`NB` MoE prefill hooks to **`Q5_0`, `Q6_K`, `Q8_0`, `BF16`, `F16`, `MXFP4`, `NVFP4`, `NL4_32`, and `NL4_16`**.
  - Verified live V100 `vx gpu-kcheck` (`0 failure(s)`), `-DVX_WERROR=ON` (`0` warnings), `CTest 9/9`, and `vx sim` (`21/21` rigs, `0` violations).

- **Zero-Flag 5-GPU Auto-Hybrid Planner (`src/multi/split_plan.cpp`)**
  - Improved `--parallel auto` Auto-Hybrid split search on 5× V100-16GB (`1 PCIe + 4 NVLink`, `80 GB`).
  - Auto-selects **`Hybrid 1+4`** (`[0,10) + [10,48)`) on `70.6 GB` 4-bit models (`T4-IQ4XS-IQ4NL` / `NL4`) with zero flags.

- **Companion High-Bit Custom Quantizations (`karwin7664`) & Pure-Volta Documentation Audit**
  - Built 300K-calibrated `llama.cpp`-compatible Uncensored quants (`VX-P6-Uncensored-T5-Q5K-Q51`, `VX-P6-Uncensored-T6-Q6K-Q80`, `VX-P6-Uncensored-NL4`, universal `mtp.vxd`).
  - Built sharded `VX-P6-Uncensored-Q8_0` with 2D `F32→BF16` upgrade.
  - Rewrote `README.md`, `docs/ARCHITECTURE.md`, `docs/ARCH_FORK_GUIDE.md`, `CONTRIBUTING.md`, and `profiles/volta/README.md` for pure **Volta (`sm_70`) Linux `x86_64` + CUDA 12.8/12.9** (`1.5–16 bpw`).

### 한국어 요약 (`v0.1.3`)

- **전 비트폭(`1.5–16 bpw`) Volta `sm_70` GPU/CPU 커널 최적화**
  - CPU 오프로드 AVX2 inline `Q4_K` (`7.46×`)·`Q5_K` (`5.48×`)·`Q6_K` (`11.96×`) 디코더(`0.000e+00` bit-exact), `DN4<T_BF16>`/`DN4<T_F16>`, Volta `T64` 프리필 커널(`Q5_0`/`Q6_K`/`Q8_0`/`BF16`/`F16`/`MXFP4`/`NVFP4`/`NL4`) 확장.
- **무플래그 5× V100 `Auto-Hybrid 1+4` 플래너 개선**
  - 4비트(`T4`/`NL4`, `70.6 GB`) 구동 시 별도 플래그 없이 `Hybrid 1+4` 자동 선택.
- **고비트 자체 양자화(`T5-Q5K-Q51`, `T6-Q6K-Q80`, 샤딩 `Q8_0`, `NL4`) 구축 및 순수 Volta(`sm_70`) 전용 문서 전면 개편**
  - 비-Volta 범용 보일러플레이트 및 `3~4 bpw` 한정 문구를 제거하고 `1.5–16 bpw` 전 대역 지원·실측 자료를 반영.

---

## [0.1.2] - 2026-11-30

### Speculative Decoding (`DFlash2` Hybrid Fix) & Companion Model Benchmarks

- **DFlash2 Worker NUMA Affinity Fix (`src/spec/dflash2_cuda.cu`)**
  - Updated `pin_thread_to_device_numa()` to parse full PCIe `local_cpulist` masks (`24-31,88-95`) instead of the first core (`std::atoi`).
  - Prevents single-core RT IRQ threads (e.g., PCIe `aerdrv`) from starving the DFlash2 worker (`avg_main_commit_ms` `125.9 ms -> 0.010 ms`).
  - Enabled `nonblock_handoff = false` by default in `4+1` (`draft_device2 < 0`) hybrid mode unless `VX_DFLASH2_NONBLOCK` is set, eliminating `d=2` poll misses (`+8.5 tok/s`).

- **Verified Base & Uncensored `NL3-CNY256` + Universal `mtp.vxd` + `vx-p6-ko-dflash2-gen3` Benchmarks**
  - `4× V100-SXM2 NVLink @ 1,053 MHz` (`#120` 12-prompt `512t`, `relax 0.30`, `0` verifier mismatches vs S1):
    - **Base `295.50 -> 318.64 tok/s`** (`2.78×`, KO avg `290.7`), **Uncensored `297.48 -> 315.47 tok/s`** (`2.74×`, KO avg `288.0`).

### 한국어 요약 (`v0.1.2`)

- **`dflash2_cuda.cu` 워커 NUMA 전체 코어 마스크 패치 및 `4+1` `nonblock_handoff` 자동 기본값 적용**
  - 단일 코어 IRQ 기아 스톨(`125.9 ms -> 0.010 ms`)을 근본 해결하고 무플래그 `4+1` 하이브리드에서 **Base `318.64 tok/s` · Uncensored `315.47 tok/s`** (`0 mismatches`) 달성.

---

## [0.1.1] - 2026-11-30

### Multi-GPU Serving & Volta 9-Topology Roofline Milestones

- **Async 2-Lane `PP` Concurrent Serving (`VX_PP_LANES`, zero-flag auto-probed)**
  - Enabled `max_lanes() == 2` across `SpecEngine`, `GpuBackend`, and `Scheduler`, overlapping `Stage 0..N-2` & drafter behind `Stage N-1` in `PP` (`N >= 2`).
  - Includes automatic 1L/2L contention probing (`+19%` to `+71%` throughput at unchanged `TTFT`).

- **Variable-bpw Tightest-Stage `PP` Prefill & OOM Guard**
  - Raised `pc_avs` reserve (`0.35 GB`) & `ws_lend` all-VRAM reserve tail (`240 MB`), capped `Prefiller` workspace via `cudaMemGetInfo` (`cur_free - 144 MiB`).
  - Enabled `sub = 512` on tight static-VRAM `PP` stages (`3.99×` 32K recovery on `3×16 GB` `IQ3_XXS`).

- **Single-GPU & `PP` Prefill Acceleration & Exact-Mode Speculative Compatibility**
  - Enabled runtime `libcublas` dense prefill GEMM on single-GPU and `PP` paths, vectorized `L4` staging, balanced chunk splitting, RAII `cudaStreamEndCapture` unwind guards, and `--mode exact` MTP dispatch.

- **Verified 9-Topology Volta `sm_70` Milestones (Stock `877.5 MHz`)**
  - `16+16+32 GB` Pure-PCIe `PP-3`: `N=8` **`192.4 → 329.7 tok/s`** (`+71.4%`, forced 2L `334.7`), 32K `pf_hi` **`2,667 tok/s`**.
  - `2×16 GB` Pure-PCIe `PP-2`: `N=4` **`172.4`** / `N=8` **`160.1 tok/s`**.
  - `3×16 GB` NVLink `IQ3_XXS`: 32K `pf_hi` **`764 → 3,052 tok/s`** (`3.99×`), `N=4` **`209.9`** / `N=8` **`187.5`** (forced 2L `200.0`).
  - `4×16 GB` NVLink `TP-4+EP-4`: 32K `pf_hi` **`5,437 tok/s`** (`IQ3_XXS` `5,611`), `N=8` **`527.8 tok/s`** (`TTFT 324 ms`).

### 한국어 요약 (`v0.1.1`)

- **무플래그 비동기 2-레인 `PP` 동시 서빙 (`VX_PP_LANES`)** 및 **가변 비트폭 최밀 스테이지 `PP` 프리필·OOM 가드** 적용.
- **단일/`PP` `cuBLAS`·L4 벡터화 프리필**, **CUDA 그래프 캡처 RAII 예외 안전성 및 `--mode exact` MTP 호환 수정**, **Volta 9종 토폴로지 루프라인 검증 완료**.

---

## [0.1.0] - 2026-11-29

First public release of **VoltaXceed** — dedicated **NVIDIA Volta (`sm_70`)** 3-tier (`VRAM <-> RAM <-> SSD`) offloading inference engine for **Qwen3.8-Flash-Next**.

### Key Highlights

- **Hand-Tuned Volta `sm_70` Kernels (`src/arch/volta/`)**
  - `mma.sync.aligned.m8n8k4` FP16 Tensor Core kernels (`hc_tc_volta.cuh`, `l1x_tc2_volta.cuh`, `arch_pf_gemm_hook.cuh`, `arch_tc2_table.cuh`).
  - Zero C++ compiler warnings under `-DVX_WERROR=ON` (`-Werror` / `/WX`) and zero `nvcc` warnings/remarks.

- **Zero-Flag Multi-GPU Parallelism (`--stages auto`)**
  - Full-VRAM `TP+EP` (NVLink 2.0 direct P2P & Pure-PCIe Zero-Bounce Host-L3 AllReduce with zero PCIe P2P DMA for strict `AMD-Vi`/`VT-d` IOMMU hosts).
  - Headroom-aware `PP` and `Hybrid` (`PP` + NVLink `TP+EP`).

- **64K Long-Context Chunked Prefill & 3-Tier Offloading**
  - Verified up to `65,561` tokens (`ctx=67584`, `2,904.6 tok/s` on 4× V100-SXM2-16GB) across 30+ GGUF formats (`IQ1_S`/`NL3` through `Q8_0` and `BF16`/`FP16`).
  - OpenAI & Ollama HTTP server (`vx serve`) with loopback security hardening, `CTest 9/9`, `vx sim` (`0` violations), `ASan + UBSan` clean, and `--mode reproducible --check-invariance` (`0` mismatches).

### 한국어 요약 (`v0.1.0`)

- **VoltaXceed** (NVIDIA Volta `sm_70` 전용 3계층 오프로딩 추론 엔진) 최초 정식 릴리스.
- **제로-플래그 `--stages auto`**, **NVLink 2.0 및 순수 PCIe Host-L3 Zero-Bounce AllReduce**, **64K 롱컨텍스트 프리필**, **OpenAI·Ollama 호환 `vx serve` + 루프백 보안** 탑재.
- **`-DVX_WERROR=ON` 경고 0건 · `vx sim` 위반 0건 · `CTest 9/9` · `vx gpu-kcheck` 실패 0건 · 배치 불변성 불일치 0건** 검증 완료.
