# CUDAXceed v1.2.2 リリースノート — ネイティブ Gemma 4 MoE FITQ 1.0 サービング（`VoltaXceed#83`）および Mistral 5 `vtq_mod` Paged/Hybrid VRAM+RAM KV（`VoltaXceed#84`）

<p align="center">
  <a href="RELEASE_NOTES_v1.2.2.md">English</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.2.ko.md">한국어</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.2.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <strong>日本語</strong>
</p>

**CUDAXceed v1.2.2** は、**`VoltaXceed #83`**（単一 GPU およびマルチ GPU TP+EP でのネイティブ Gemma 4 MoE 26B-A4B FITQ 1.0 `.fitq` サービング）および **`VoltaXceed #84`**（16 GB カードでも短文プリフィル速度やエキスパート VRAM 常駐率を犠牲にせず最大 512K 長文コンテキストを実行する Mistral 5 `vtq_mod` 64 トークン Paged/Hybrid VRAM+RAM KV キャッシュ）に対応する機能追加・実機修正パッチリリースです。恒久ホスト/GPU 回帰ゲート（`163/163` 強化検証）と 3 ラウンド有界 Codex（`gpt-6.3-astra`）レビューおよびストリーム順序修正（`P0=0 · P1=0`）をすべて通過しています。

---

## 1. 主な変更点

### 1.1 ネイティブ Gemma 4 MoE FITQ 1.0（`.fitq`）サービング（`VoltaXceed #83`）

- **正確な MoE / Dense FITQ ディスパッチ（`src/dense/cli/axd_main.cpp`、`src/dense/cli/bundle_hub.cpp`、`src/dense/fitq/fitq_dense_model.cpp`、`src/gguf/gguf.cpp`）**：
  - `is_dense_model_path()` および `bind_dense_fitq()` を更新し、`meta.model`（入れ子 `config.text_config` を含む）、`moe=true`、`num_experts > 1`、エキスパートテンソルの役割/名称を検証することで、Gemma 4 MoE `.fitq` コンテナが Dense バックエンドへ誤ルーティングされず常に MoE エンジンへ進むようにしました。
  - `ModelFiles::open()` を更新し、入れ子 `meta.model.config.text_config` を標準の `general.architecture=gemma4` ハイパーパラメータへ展開するようにしました。
- **Gemma 4 MoE FITQ 1.0 モデルバインディングとバイト集計（`src/model/gemma4.cpp`）**：
  - 非共有 `lm_head.weight` 検出、無視対象ビジョンタワーテンソルのバイト集計（Dense 重み予算から除外しつつコンテナ合計バイトには含め `vx inspect` 誤警告 `0` 件を実現）、必須テンソル欠損検証（`!is_swa && hp.attention_k_eq_v` の場合のみ `v_proj` 省略を許可）を備えた `bind_gemma4_fitq()` を実装しました。
- **ネイティブ単一 GPU・マルチ GPU TP+EP FITQ 1.0 実行（`src/gemma4/gemma4_engine.cu`、`src/gemma4/gemma4_kernels.{cuh,cu}`、`src/mistral5/mistral5_fitq1.cu`）**：
  - `Int8Row` 埋め込み向け GPU カーネル `launch_g4_embed_lookup_fitq1_int8row()` を追加しました（`Exact`、`Int8Row`、非回転 `Plain8` 埋め込みに対応し、未対応形式は初期化・参照時に fail-closed）。
  - 無条件で失敗していたルーティングエキスパートの `vx::fail(...)` プレースホルダーと単一 GPU 制限を撤廃し、完全な FITQ 1.0 ルーティングエキスパート実行（fused `gate_up`・split `gate`+`up` および `down`、Tier 1 静的 VRAM・Tier 2 LRU・Tier 3 CPU フォールバック）およびロード時回転サイズ検証（`rot_out <= 128`、`rot_in <= 4096`）を実装しました。
  - `launch_g4_row_amax_f32()`、`launch_g4_quantize_a8_with_amax()`、およびストリーム順序保証付き `cudaMemcpyAsync(..., rc.stream)` + イベント同期を用いた `run_linear_tp_ksharded()` を追加し、マルチ GPU TP の K 分割 FITQ 1.0 A8 リニア（`o_proj`、`mlp.down_proj`）でランク間行別 `amax` を MAX-AllReduce して単一 GPU A8 と同一の量子化スケールを保つようにしました。

### 1.2 Mistral 5 `vtq_mod` 64 トークン Paged/Hybrid VRAM+RAM KV キャッシュ（`VoltaXceed #84`）

- **ホット VRAM ページ + ゼロコピーマップドピン留めホスト RAM オーバーフロー（`src/mistral5/vtq_mod/{mistral5_engine.h,mistral5_engine_impl.cuh,mistral5_engine_load.cu,mistral5_engine_decode.cu,mistral5_engine_spec.cu,mistral5_engine.cu,mistral5_kernels.{cuh,cu},mistral5_backend.cpp,mistral5_pp_plan.h,mistral5_pp_worker.cu}`）**：
  - 本体 MQA レイヤーおよび Native MTP（`d_kv_k`、`d_kv_v`、スケール、`d_idx_k`、MTP KV ビュー）向けに、ホット VRAM ページと `cudaHostAlloc(Portable|Mapped)` ゼロコピーホスト RAM オーバーフローページからなる 64 トークンページング KV プールを実装しました。短・中規模プロンプトは VRAM 上でフル速度のプリフィルを維持しつつ、256K/512K 長文コンテキストをロスレスでピン留め RAM へ逃がし、節約された VRAM を自動でエキスパート常駐へ還元します。
  - 汎用エンジンと完全互換の CLI・環境変数オプションを追加しました：
    - `--kv-ram[=auto|0|1]` / `VX_KV_RAM`（`auto`: 必要時にハイブリッド VRAM+RAM を自動有効化、`0`: 単一 VRAM 強制、`1`: 軽量ホット VRAM リング＋ハイブリッド強制）
    - `VX_KV_POOL_PAGES`（明示的 VRAM ページ数、`0` で純粋 `[KV-RAM]`）
    - `VX_KV_RAM_PAGES`（明示的ピン留めホスト RAM ページ数）
    - `VX_KV_BUDGET_MB`（明示的 VRAM KV 予算、MiB 単位）
  - 行スライシング（256K 時 `slice=64`、512K 時 `slice=32`）により一時 DSA スコア表 `d_idx_scores` の割り当て上限を `64.0 MiB` に抑え、長文コンテキスト時の数 GB 規模のスクラッチ急増を防ぎました。
- **並行性・投機ロールバック・リモート PP・容量安全性**：
  - `ensure_kv_pages()` と `release_kv_pages()` を直列化する `std::mutex kv_pool_mu`、`kv_pool.init()` 前の `h_bt`/`d_bt` 即時登録（例外時リーク防止）、ローカルおよびリモート PP コミット時の棄却候補末尾 KV ページ（`ceil(sm.pos / 64)` 超過分）即時解放、リモート PP 有効時の `EngineInfo::has_remote_pp` によるスナップショット／基数キャッシュ無効化、`ensure_kv_pages()` の `end_pos <= cfg.max_context` 厳格検証、および割り当て済み VRAM+RAM ページが明示的 `--ctx` やリモート PP 割り当てを満たせない場合の初期化失敗処理を実装しました。

### 1.3 恒久回帰テストと 12 フォークエコシステム整合

- `tests/realworld_hardening_fixture.cpp` にスイート #10（`#83` Gemma 4 MoE FITQ 1.0 ルーティング、正常 Dense FITQ 1.0 バインディング、`Int8Row`/非共有ヘッド、SWA 対グローバル `k_eq_v` の `v_proj` 検証、ビジョンバイト集計）および #11（`#84` `--kv-ram` CLI/環境変数パースとハイブリッド KV VRAM プランナー不変条件）を追加しました（**`163/163` 合格**）。
- `vx gpu-kcheck --synthetic` に `PagedHybridKV` F16・Int8（`VRAM+RAM`、`idx=VRAM/Hybrid`）合成 GPU 検証を追加しました（**`max_rel=0.000e+00`、失敗 `0` 件**）。
- `CMakeLists.txt`、`src/core/version.h`、`scripts/vx_pull.py`、`scripts/export_fork.py`、`.github/workflows/docker-ghcr.yml`、全 12 件の `fork/profiles/*.cmake`、`tests/test_export_fork.py` を `1.2.2` へ同期しました（`12/12` フォーク合格）。

---

## 2. 実機 Tesla V100-SXM2-16GB（`sm_70`）検証結果

以下の実測値はすべて **`Tesla V100-SXM2-16GB`**（`sm_70`、PCIe Gen3 x16 `PIX`、Linux GCC 13 + CUDA 12.9、`-DVX_WERROR=ON`）環境にて、単独 `1× V100` およびデュアル `2× V100 PCIe`（非 NVLink、`TP+EP`）の双方で実測しました。

### 2.1 `#83` — `karwin7664/gemma-4-26B-A4B-it-uncensored-FITQ-4.5bpw/model.fitq`（FITQ 1.0）

| コマンド / モード | 計測条件 | 実測結果 |
| :--- | :--- | :--- |
| `vx inspect model.fitq` | 1× V100 16GB | `12,625` テンソル、unknown `0`、missing `0`、`15.906 GB`、**警告 `0` 件** |
| `vx serve`（`default`） | 1× V100、`--slots 1 --ctx 32768 --mode default --no-relax --opt-in pf_hi` | ロード `11.68 s`、エキスパート VRAM 常駐 **`92.3%`**、TTFT `520.5 ms`、デコード **`42.78 tok/s`** |
| `vx serve`（`exact`） | 1× V100、`--slots 1 --ctx 32768 --mode exact` | デコード **`14.76 tok/s`** — `default` と**ビット完全一致**のグリーディ出力 |
| `vx serve`（`100% LRU`） | 1× V100、`VX_G4_RESIDENT_PCT=0`、`--slots 1 --ctx 32768` | デコード **`6.79 tok/s`** — `default`・`exact` と**ビット完全一致**のグリーディ出力 |
| `vx run` | 1× V100、`--gen 32 --ctx 4096` | エキスパート VRAM 常駐 **`93.8%`**、**`56.81 tok/s`**（`32 tok` / `0.563 s`） |
| `vx-prefill prefill`（4K） | 1× V100、4K プロンプト、Best-of-2 | **`417.8 tok/s`**、失敗 `0` 件 |
| `vx serve`（**2× V100 PCIe `TP+EP`**） | 2× V100 `PIX`（`--stages 0,1`、`--slots 1 --ctx 32768`、共有ホスト GPU `VX_G4_RESIDENT_PCT=65`） | `default`（`63.3%` 常駐、グローバル `amax` A8）および `exact`（`63.2%`、`kv=f32`）：**`2gpu_default == 1gpu_default` かつ `2gpu_default == 2gpu_exact`**（グリーディ出力 **100% ビット完全一致**） |

### 2.2 `#84` — `VX-NemoChonk-Nano-95B-VTQ-3.4bpw` + Native MTP（`vtq_mod`、1× および 2× V100 16GB）

統制サービング比較（`--kv i8 --chunk 4096 --slots 1 --mode default --no-relax --opt-in pf_hi,kv_int8`）：

| 構成・コンテキスト・KV モード | エキスパート VRAM 常駐率 | KV 割り当て（ランク当たり） | ~4K プロンプト TTFT | ~10K–11K プロンプト TTFT | デコード（`tok/s`） | グリーディ / Exact 一致 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1× V100 · 256K** `--kv-ram=0`（単一 VRAM） | `15.9%` `[6.27 / 39.41 GB]` | 単一 VRAM | `2.251 s`（`3,949 tok`） | `5.77 s`（`9,983 tok`） | `71.8` | 基準 |
| **1× V100 · 256K** `auto`（**Paged Hybrid**） | **`20.4%`** `[8.04 / 39.41 GB]`（**`+1.77 GB`**） | VRAM `128` ページ（`8,192` tok、`55.6 MiB`）+ RAM `3,968`（`1,708.9 MiB`）、`d_idx_scores=64.0 MiB` | **`2.228 s`**（`3,949 tok`） | `5.989 s`（`9,983 tok`、RAM スピル） | **`72.05`** | **100% 一致**（両プロンプト） |
| **1× V100 · 256K** `VX_KV_POOL_PAGES=0`（`[KV-RAM]`） | `20.6%` `[8.11 / 39.41 GB]` | VRAM `0` ページ + RAM 専用 | `6.376 s`（Hybrid 比 `2.86×` 低下） | — | — | — |
| **1× V100 · 512K** `auto`（**Paged Hybrid**） | **`20.3%`** `[8.01 / 39.41 GB]` | VRAM `128`（`55.6 MiB`）+ RAM `8,064`（`3,472.9 MiB`）、`d_idx_scores=64.0 MiB (slice=32)` | `2.344 s` | `6.208 s` | `59.16`（4K）/ `70.61`（10K） | **100% 一致**（両プロンプト） |
| **2× V100 PCIe（`PIX`、`--stages 0,1 --parallel tp_ep`、共有 GPU `--vram-margin-gb 2.5`）· 256K** `--kv-ram=0` | `0.0%` `[0.00 / 39.41 GB]` | 単一 VRAM（`p2p=pcie`） | `4.292 s`（`4,395 tok`） | `6.984 s`（`11,145 tok`、`4,096` 基数キャッシュ） | `28.56`（4K）/ `33.28`（11K） | 2× 基準 |
| **2× V100 PCIe（`PIX`）· 256K** `auto`（**Paged Hybrid**） | **`8.1%`** `[3.19 / 39.41 GB]`（**`+3.19 GB`**） | VRAM `128`（`55.6 MiB/rank`）+ RAM `3,968`（`1,708.9 MiB/rank`）、`d_idx_scores=64.0 MiB` | **`4.250 s`**（`4,395 tok`） | `7.080 s`（`11,145 tok`、RAM スピル+基数） | **`30.26`**（4K）/ **`34.87`**（11K） | 下部 `--mode exact` 参照 |
| **2× V100 PCIe（`PIX`）· 256K** `VX_KV_POOL_PAGES=0`（`[KV-RAM]`） | `8.0%` `[3.17 / 39.41 GB]` | VRAM `0` + RAM `4,096`（`1,764.4 MiB/rank`） | `13.660 s`（Hybrid 比 `3.21×` 低下） | — | `20.70` | — |
| **2× V100 PCIe（`PIX`）· 512K** `auto`（**Paged Hybrid**） | **`7.1%`** `[2.79 / 39.41 GB]` | VRAM `128`（`55.6 MiB/rank`）+ RAM `8,064`（`3,472.9 MiB/rank`）、`d_idx_scores=64.0 MiB (slice=32)` | `3.995 s`（`4,395 tok`） | `6.916 s`（`11,145 tok`、基数） | `24.92`（4K）/ `29.90`（11K） | 下部 `--mode exact` 参照 |

- **Exact カーネルおよびプレフィックス再利用一致検証（1× および 2× V100 PCIe）**：
  - 1× V100 実モデル `vx gpu-kcheck "$M5" --device 0 --mode exact`：`bit_diffs=0`、`max_abs_diff=0.0000e+00`、`kl=0.0000e+00`（`auto` Hybrid および `--kv-ram=0` の双方）。
  - 決定論 `--mode exact`（`kv=f32`、`--ctx 8192 --chunk 1024 --no-drafter`）で `p32=2,048` VRAM→RAM スピル境界・DSA `topk=2,048` 境界および `snapshot_slot`/`restore_slot` 基数プレフィックス再利用を検証：
    - **1× V100**：新規（3,949 トークン）・プレフィックス再利用（3,955 トークン）とも `exact_p32 == exact_vram0`（**True**）かつ `exact_p0 == exact_vram0`（**True**）。
    - **2× V100 PCIe（`PIX`、`--stages 0,1 --parallel tp_ep`）**：新規（4,395 トークン）・4,096 トークン基数再利用とも `exact_2gpu_p32 == exact_2gpu_vram0`（**True**）。

---

## 3. 検証済みビルド・監査・Codex レビューゲートマトリクス

| 検証項目 | ハードウェア / ツールチェーン | 検証結果 |
| :--- | :--- | :--- |
| **Codex マージゲートレビュー（`gpt-6.3-astra`、read-only）** | 有界 3 ラウンド（`R1 max` `0d70c89`: P1 9 件 → `ad3a25e`；`R2 high` `resume`: P1 3 件 → `9bd04c7`；`R3 high` クリーン: ストリーム順序 H2D 1 件 → `c40ff49`） | **`c40ff49` にて全指摘解消（`P0=0 · P1=0`）** |
| **Linux GCC 13 Host（`-DVX_CUDA=OFF -DVX_WERROR=ON`）** | `epyc-server` GCC 13 | 警告 `0`、**CTest `41/41` PASS**、`vx-realworld-hardening-fixture` **`163/163` PASS**、`test_export_fork.py` **`12/12` フォーク PASS** |
| **E2E 実運用 Lane A（`tests/e2e_realworld/run_ci_mock.sh`）** | `epyc-server` | **`39 passed, 0 failed`**（`36.50 s`） |
| **Linux マルチアーキテクチャ CUDA 12.9（`70-real;75-real;90a-real`、`-DVX_WERROR=ON`）** | `epyc-server` GCC 13 + CUDA 12.9 + V100 `sm_70` | 警告 `0` / エラー `0`（`c40ff49`）、`ldd` 静的 `libcuda.so`/`libcublas` `0` 件、`vx-kernel-stack-ratchet` PASS、`vx-audit-ptxas-spills` **`0 B`** PASS、`vx-realworld-hardening-fixture` **`163/163`**、V100 `vx gpu-kcheck --synthetic` **失敗 `0` 件** |
| **Windows MSVC `/W4 /WX` + CUDA 12.9（`sm_86`）** | VS 2022 BuildTools | 変更 `.cu`/`.cpp` オブジェクト全件コンパイル合格（`0` エラー）、Windows ホスト `vx-realworld-hardening-fixture`・`axd-host-tests` **失敗 `0` 件** |

---

## 4. クリーンルーム実装およびライセンス表記

`v1.2.2` の全変更は独自実装であり、外部プロジェクトのソースコードは一切コピーしていません。アップストリームのライセンスおよび著作権表記は [LICENSE](../LICENSE) と [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) にそのまま保持されています。
