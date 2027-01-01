# CUDAXceed v1.1.2 リリースノート — Hopper `sm_90a` `Qwen3-8B-Q8_0` 物理ルーフライン飽和（PR `#34`）、FITQ 2.0 `plain8` Tensor Core プリフィル（`#28`）、Paged KV アドミッション制御および 6 シャード CI OOM 対策

<p align="center">
  <a href="RELEASE_NOTES_v1.1.2.md">English</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.1.2.ko.md">한국어</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.1.2.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <strong>日本語</strong>
</p>

**CUDAXceed v1.1.2** は、**Hopper `sm_90a` `Qwen3-8B-Q8_0` 物理ルーフライン飽和最適化**（PR `#34`）を統合し、`#28` で報告された **FITQ 2.0 `plain8` プリフィル ALU `dp4a` ボトルネック**を追加 VRAM ゼロのストリップ展開 FP16 cuBLAS Tensor Core 経路で解消するとともに、高並列長文バースト時の **Dense 連続バッチング・`OpenAIServer` 信頼性強化**および 16 GB GitHub Runner における 7 アーキテクチャ CUDA 12.9 ビルド OOM（`exit 137`）防止策を収録したパッチリリースです。

---

## 1. 主な変更点

### 1.1 Hopper `sm_90a` `Qwen3-8B-Q8_0` 物理ルーフライン飽和（`1× H100 80GB SXM5`、PR `#34`）

- **ネイティブ Hopper `sm_90a` カーネル（`0 B` スピル、`kcheck 0 failure(s)`）**：
  - Q8S パック Hopper WGMMA（`hopper_q8s_sm90.cuh`）、ワープ特化 FA3 `D=128`（`WS3`、`583.9 TFLOPS = 91.7%` オーバーラップ上限）、および `gemv_v2`（`2,683 GB/s = 87.5%` Atlas HBM3 読出帯域、`lm_head` `96.1%` 飽和）を統合しました。
- **`1× H100 80GB SXM5` `sparkdash` 実測検証（`Qwen3-8B-Q8_0`、`FP16-KV`、`T=0.0`、Best-of-3）**：
  - **単一ストリームデコード（`C=1`）**：純 AR **`252.83–255.48 tok/s`**、無損失 Suffix-Spec 最大 **`396.50 tok/s`**（`E[τ]=1.70`）。
  - **純プリフィル（`vx-prefill`）**：`4K` **`45,308.8 tok/s`** / `16K` **`34,941.7 tok/s`** / `32K` **`26,573.3 tok/s`**。
  - **バッチサービング（`structured_c16`、`C=128`）**：**`13,065.27 tok/s`**（`pure_dec 14,451.03 tok/s`）。

### 1.2 FITQ 2.0 `plain8` ストリップ展開 FP16 cuBLAS Tensor Core プリフィル（`#28`）

- **原因と修正（`src/dense/kern/gpu_fitq2.cu`）**：
  - `@freshminty00` 氏による CMP 170HX（`sm_80`）`Muse-Glimmer-1.5-30B-FITQ2` プロファイリング報告（`layers.39..51.self_attn.o_proj` の `plain8` 重みがプリフィル時も ALU `dp4a` GEMM に留まっていたボトルネック）を受け、`launch_fitq2_plain8_linear` の `R >= 65` 経路（`b_a8 == 128`、`sm_70..sm_120a`、`!exact_mode && !det_mode`、`fitq2_strip_prefill_enabled()`）を `fitq2_unpack_plain8_strip_f16_kernel` + `dynamic_cublas().gemm_f16_tn_f32`（`launch_fitq2_plain8_strip_cublas_prefill`）および融合 `inv_rot128` + `add_to_y` エピローグへルーティングしました。
  - 既存の共有 `Fitq2StripSlab` を再利用するため追加 VRAM は `0` で、`int8_t(u8 ^ 0x80)` から FP16 への重み展開は `0 ULP` 無損失、さらに決定論モード（`det_mode=true`）では厳密な `dp4a` フォールバックを維持します。
  - `vx dense kcheck --fitq2` に `M=16`（`dp4a`）、`M=96/141`（`rot_out=128` の `add_to_y=false/true` および `rot_out=1`）、`M=141`（`det_mode=true`）の回帰検証を追加しました。

### 1.3 高並列長文バースト時の Dense 連続バッチングおよび `OpenAIServer` 信頼性強化

- **Paged KV 残容量認識アドミッション制御（`src/dense/spec/batch_scheduler.{h,cpp}`、`tests/test_axd_host.cpp`）**：
  - `ContinuousBatchScheduler::admit_pending_jobs()` に `paged_kv_decode_reserve_blocks()` と `paged_kv_admission_allows()` を導入し、アクティブスロットの残プリフィル＋デコード予約ブロックが利用可能な `(blocks_free + blocks_cached)` Paged KV ブロックを超える場合は過入場せず `pending_jobs_` で安全待機させ、途中 HTTP 503 KV プリエンプションを回避します（アイドル時 `active_slots == 0` は先頭リクエストを常に許可）。
  - `tests/test_axd_host.cpp` にホスト単体テスト `test_paged_kv_admission_control()` を追加しました。
- **高並列バースト接続上限の拡張（`src/dense/server/openai_server.cpp`）**：
  - `kMaxConcurrentClients` を `128 → 512`、ソケット `::listen` バックログを `32 → 256` へ引き上げ、200+ 並列ストリーミングバーストがスケジューラ到達前に拒否されないようにしました。

### 1.4 6 シャード CUDA 12.9 CI およびコンテナビルド安定化

- `.github/workflows/docker-ghcr.yml` と `.github/workflows/release.yml` の 7 アーキテクチャ CUDA 12.9 コンパイルを 4 シャード（`ninja -j 2`）から **6 シャード（`ninja -j 1`、`-DVX_NVCC_THREADS=2`）**へ拡張し、`scripts/ci_cuda_shard.py` の `hopper_kernels.cu.o` LPT 重みを `950` に更新して 16 GB GitHub Runner での `exit 137` OOM を防止しました。

---

## 2. 検証済みビルド・スピル・テストマトリクス

| 検証対象 | ハードウェア / ツールチェーン | 検証結果 |
| :--- | :--- | :--- |
| **Linux CUDA 12.9（`70-real;90a-real`、`-DVX_WERROR=ON`）** | `epyc-server` GCC 13 + CUDA 12.9 | 0 警告 / 0 エラー；**`39/39` CTest 100% PASS**（新規 `test_paged_kv_admission_control` および `vx-export-fork-selftest` 含む） |
| **`ptxas -v` スピル監査（`gpu_fitq2.cu`）** | `sm_70` + `sm_90a` | `fitq2_unpack_plain8_strip_f16_kernel`：**`sm_70` `13 regs` / `0 B` spill**、**`sm_90a` `15 regs` / `0 B` spill**；`vx-audit-ptxas-spills`・`vx-kernel-stack-ratchet` PASS |
| **実機 Volta `sm_70` FITQ 2.0 カーネル検証** | Tesla V100-SXM2 16GB（`vx dense kcheck --fitq2`） | **`0 failure(s)`** — `plain8`：`M=1` `1.42e-04`、`M=16` `2.27e-04`、`M=141 det` `2.64e-04`、**`M=96/141 TC` `rel_l2` `1.79e-04`**（`rot`/`add`/`nr`）、`argmax=95/95` |
| **PR `#34` Hopper `sm_90a` ルーフラインゲート** | `1× H100 80GB SXM5` + Codex `gpt-6.3-astra`（`-s read-only`） | Round 1→Round 2 **`# READY TO MERGE`（`P0=0 / P1=0`）** 通過後マージ完了（`4f68fd6`） |
