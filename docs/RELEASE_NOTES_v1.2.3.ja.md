# CUDAXceed v1.2.3 リリースノート — 低 RAM 環境向け部分 PLE ヘッド固定、TP+EP 単一 `PleTier` 共有、TP+EP `KvTier::Ram` 分離（`VoltaXceed#73`）およびコミュニティ PR（`#40`、`#41`）

<p align="center">
  <a href="RELEASE_NOTES_v1.2.3.md">English</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.3.ko.md">한국어</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.3.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <strong>日本語</strong>
</p>

**CUDAXceed v1.2.3** は、低 RAM マルチ GPU ホストで 120B 級 Engram/PLE モデル（例：`4× V100-16GB` + `31 GiB` ホスト RAM 上の `28.80 GB` 16 ヘッド PLE テーブル付き `VX-P6-Uncensored-VTQ-3.4bpw`）を運用するための **`VoltaXceed #73`** 改善を実装し、コミュニティ PR **`CUDAXceed #40`**・**`#41`** を統合するとともに、`tests/close_fixture.cpp` の間欠的な Windows CI フレイクを解消したパッチリリースです。

---

## 1. 主な変更点

### 1.1 部分フラット RAM PLE ヘッド固定とコンパクトフラットハッシュ CLOCK キャッシュ（`VoltaXceed #73`）

- **共通部分 PLE メモリ予算プランナー（`src/tier/ple_budget.h`）**：
  - `vx serve`・`vx run`・`vx-spec` の全エントリポイントへ `--ple-ram-gb <GB|auto>`（`VX_PLE_RAM_GB`）および `--ple-pin-heads <auto|trigram|bigram|none|h0,h1,...>`（`VX_PLE_PIN_HEADS`）を追加しました（`src/serve/cli.cpp`、`src/serve/gpu_backend.cpp`、`src/cli/vx_main.cpp`、`src/cli/vx_gpu_cmd.cpp`、`src/spec/vx_spec_gpu.cpp`、`src/core/env_registry.h`、`docs/CLI_AND_ENV.md`）。
  - フル PLE テーブル未満の部分ホスト RAM 予算を、**ゼロオーバーヘッドのフラット固定ヘッド領域**（`2 MiB` アライン順次 `O_DIRECT` 一括ロード、OS ページキャッシュ汚染ゼロ）と未固定ヘッド向け**コンパクト CLOCK 行キャッシュ**へ分割します。
  - デフォルトの `auto` ポリシーはコールドミス率が最も高く時間再利用性が低い **trigram ヘッドを優先固定**してランダム SSD 読み取りを削減し、時間再利用性の高い bigram ヘッドをコンパクト CLOCK キャッシュで受け止め、ヘッド未満の端数予算もすべて CLOCK キャッシュへ返還して無駄をなくしました。
- **コンパクトオープンアドレス方式フラットハッシュテーブル（`src/tier/ple_tier.{h,cpp}`）**：
  - 90 バイト PLE 行に対するヒープノードオーバーヘッドが大きかった `std::unordered_map<int64_t, uint32_t>` を、連続 2 の冪乗線形探査フラットハッシュ（`ht_key_` + `ht_val_`、Knuth Algorithm R 墓石レス後方シフト削除）へ置換し、行データ・メタデータ・ハッシュバケット全量を算入する `ple_clock_slots_for_budget()` を導入しました。
  - 固定ヘッド行の 100% ロックフリー `gather()`/`prefetch()` 高速経路（`io_report()` に `pinned_hits` を分離表示）を追加し、デフォルト `--ple-qd` を `16` から `32` へ引き上げ、`--ple-ram-gb` 未指定で `--ple-pin-heads none --ple-cache-gb` を渡した際に明示キャッシュ上限を厳格に維持するよう修正しました。
- **TP+EP 全ランク単一 `PleTier` 共有（`src/gpu/engine.{h,api.cuh,impl.cuh}`、`src/multi/multi_engine.{h,cpp}`、`src/tier/engine_track.cuh`、`src/spec/engine_track.cuh`）**：
  - `Engine::Impl::ple_reader` を `std::shared_ptr<tier::PleTier>` 化し、rank 0 の単一固定+CLOCK `PleTier` を TP+EP ピアランクが共有（`PLE mode=shared(rank0)`）することでホスト RAM および SSD IOPS の `K×` 重複消費を排除し、`SpecEngine::ple_prefetch_all()` も `PleTier*` 単位で重複プリフェッチを除去しました。

### 1.2 TP+EP + `KvTier::Ram` エキスパート VRAM 予算分離（`VoltaXceed #73`）

- **ランクあたり 100% エキスパート VRAM 常駐の維持（`src/multi/split_plan.{h,cpp}`、`src/multi/multi_engine.{h,cpp}`、`src/plan/ledger.cpp`、`src/gpu/engine_impl.cuh`、`src/serve/gpu_backend.cpp`）**：
  - 全ランク合計のピン留めマップ `KvTier::Ram` 上限を指定する `--kv-ram-gb <GB|auto|0>`（`VX_KV_RAM_GB`、`0` で無効）を追加しました。
  - `plan_tp_ep_range()` で `KvTier::Ram` とランクあたり `expert_vram` を分離し、`--parallel tp_ep` の `Auto`（実機ホスト）や明示 `--kv-ram=1` / `--kv-ram-gb` 指定時、`--slots >= 3`・`28K–32K` コンテキストでもエキスパート VRAM を削らず全 `K` ランクへロックステップ `(kv_vram_pages, kv_ram_pages)` を割り当てるようにしました。
  - 直接ロード（`!prepare_pipeline`）TP+EP の未構築ピアランクのみ `kv_ram_peer_reserve_bytes` を先行控除（Hybrid 準備経路での二重控除を防止）、非対称 `--gpu-share` エキスパート配分前の共通ロックステップ KV VRAM ページ確保、単一 GPU 固定 `--ctx` での `KvTier::Ram` 不足時起動 fail-closed（`kv_ram_overflow_shortfall()`）、明示 `--ple-pin-heads` 指定時のホスト RAM 上限検査と `stage-plan` `[0, 1e6]` GB 境界検査、`tp_dense_supported()` `kv_div` と整合した `evaluate_startup_budget()` `placement.kv_ram` 合算、`ledger.cpp::evaluate()` の `c.kv_ram > 0` 対応、および `KvTier::Ram` 有効時の `planned_tp_ep` で `gpu_backend.cpp::resolve_kv_budget()` が未分割 `kv_pool_pages` を固定しない保護を実装しました。

### 1.3 メタデータ誤警告除去、コミュニティ PR 統合および CI フレイク修正

- **誤報 QSA/GDN メタデータ通知の抑止（`src/model/qwen4exp.cpp`）**：
  - `has_nonzero_cr` チェックを追加し、`compress_ratios` が空または全ゼロの GGUF（`VX-P6-Uncensored-VTQ-3.4bpw`・`VX-P6-Uncensored-NL4` など）で繰り返されていた誤報 `note: layer N: metadata says GDN, tensors say QSA` を抑止しました（実非ゼロ不一致は引き続き警告）。
- **コミュニティ PR 統合（`wjsghk7664/CUDAXceed`）**：
  - **PR `#40`（`@USSUERNAME`）**：スタンドアロン `hy4` プリフィルベンチマークでの `--chunk` 反映（`993efac`）。
  - **PR `#41`（`@USSUERNAME`）**：Volta QP HC3 プレフィックスキャッシュの VTQ Direct モード別分離（`4033849`）。
- **決定論的 CI 修正（`tests/close_fixture.cpp`）**：
  - `TypedFaultBackend` に `ac_no_share.temperature = 0.0f` を設定し、デフォルト `temperature=1.0` で 1 トークン目に確率的 EOS がサンプルされ `decode()` がスキップされていた間欠的 `check 1002` 失敗を恒久解消しました。

---

## 2. 実機 Tesla V100-SXM2-16GB（`sm_70`）検証

以下の実測はすべて **`1× Tesla V100-SXM2-16GB`**（`sm_70`、GPU 0、Linux GCC 13 + CUDA 12.9、`-DVX_WERROR=ON`）上で **`VX-P6-Uncensored-VTQ-3.4bpw`**（`83.845 GB`、ルーティングエキスパート `49.703 GB`、`/dev/sdc4` SSD `O_DIRECT` 上の `28.80 GB` 16 ヘッド PLE テーブル）を用いて実施しました。

### 2.1 統制 6 条件 PLE 部分常駐 A/B（`sparkDash` `structured` + `code` + `prose`、各 `256` トークン生成）

条件：`vx run --device 0 --gen 256 --kv f16 --max-context 1024 --max-requests 4 --expert-vram-gb 8.0 --vram-margin-gb 2.0 --load-threads 8`（`909` ウィンドウ、`14,608` PLE 行参照、全構成で誤報 QSA 通知 `0` 件）：

| 構成 | PLE RAM（`total_ram`） | 固定ヘッド（`0 SSD`） | CLOCK キャッシュ | SSD QD | 総 PLE ヒット率 | SSD 直接読込（バイト） | ウィンドウあたり PLE gather | プロセス RSS（`anon` + `file`） | デコード（`tok/s`） |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A. ベースライン**（`--ple-cache-gb 2.0 --ple-pin-heads none --ple-qd 16`） | `2.00 GB` | `0/16` | `1,438 MB`（`16.0M` 行） | `16` | `31.5%` | `11,440`（`47.90 MB`） | `725.4 µs`（`690.2 µs/read`） | `53.04 GB`（`52.89 + 0.14`） | `13.04` |
| **B. QD=32**（`--ple-cache-gb 2.0 --ple-pin-heads none --ple-qd 32`） | `2.00 GB` | `0/16` | `1,438 MB`（`16.0M` 行） | `32` | `36.1%` | `10,744`（`44.97 MB`） | `500.3 µs`（`-31.0%`） | `53.04 GB`（`52.89 + 0.14`） | `17.80` |
| **E. 14 GB 純 CLOCK**（`--ple-ram-gb 14 --ple-pin-heads none --ple-qd 32`） | `14.00 GB` | `0/16` | `9,701 MB`（`107.8M` 行） | `32` | `31.7%` | `11,383`（`47.69 MB`） | `477.3 µs`（`-34.2%`） | `65.04 GB`（`64.89 + 0.14`） | `24.78` |
| **D. 14 GB Bigram 優先**（`--ple-ram-gb 14 --ple-pin-heads bigram --ple-qd 32`） | `14.00 GB` | `6/16`（`10.80 GB`） | `2,155 MB`（`23.9M` 行） | `32` | `52.3%`（固定 `37.5%` + CLOCK `14.8%`） | `7,903`（`-30.9%`、`33.11 MB`） | `403.0 µs`（`-44.4%`） | `65.04 GB`（`64.89 + 0.14`） | `25.33` |
| **C. 14 GB Trigram 優先（`auto` 既定）**（`--ple-ram-gb 14 --ple-pin-heads trigram --ple-qd 32`） | **`14.00 GB`** | **`6/16`（`10.80 GB`）** | **`2,155 MB`（`23.9M` 行）** | **`32`** | **`62.0%`**（固定 `37.5%` + CLOCK `24.5%`） | **`6,352`**（`-44.5%`、`26.57 MB`） | **`268.1 µs`**（**`-63.0%` / `2.71×`**） | **`65.04 GB`**（`64.89 + 0.14`） | **`25.53`** |
| **F. 全表マップ参照**（`--ple-map`） | `28.80 GB`（OS ページキャッシュ） | マップ | `0 MB` | — | ページキャッシュ | — | マップ | `79.83 GB`（`50.89 + 28.93`） | `23.74` |

- 同一 `14.00 GB` PLE RAM 予算（`RSS 65.04 GB`、`2.00 GB` 比で正確に `+12.00 GB`）において、**Trigram 優先固定（`C`、`auto` 既定）**はベースライン `A` 比で PLE gather 遅延を **`63.0%`（`2.71×`）**、同容量純 CLOCK キャッシュ `E` 比で **`43.8%`（`1.78×`）** 短縮し、SSD 直接読み取りを **`44.5%`** 削減しつつ `--ple-map`（`F`）比で **`14.79 GB` RSS** を節約しました。

### 2.2 実機ビット完全一致再現性、`vx serve` HTTP および `vx inspect` 検証

- **100% ビット完全一致グリーディ整合（`--mode reproducible`）**：`sparkDash` `code_c1.json`（`--device 0 --mode reproducible --gen 16`、`83` ウィンドウ / `1,392` PLE 行）で `--ple-map`、`--ple-ram-gb 14 --ple-pin-heads trigram`、`--ple-ram-gb 14 --ple-pin-heads bigram`、`--ple-cache-gb 2.0 --ple-pin-heads none` の 4 条件すべてが **100% ビット完全一致**しました。
- **実機 `vx serve` HTTP サービング（1× V100 GPU 0）**：`vx serve --device 0 --storage ssd --no-drafter --slots 3 --ctx 28672 --kv f16 --kv-ram-gb 8 --expert-vram-gb 8.0 --vram-margin-gb 2.0 --ple-direct 1 --ple-ram-gb 14 --ple-pin-heads trigram` で `[KV-RAM]`（`12` VRAM ページ `18.0 MB` + `756` ピン留めマップ RAM ページ `1,134.0 MB`）、`PLE mode=partial-ram`（`6/16` 固定 `10.80 GB` + `2,155 MB` CLOCK = `14.00 GB`、`self-check 64/64`）、誤報 QSA 通知 `0` 件、`HTTP 200`（`17.72 tok/s`）応答を確認しました。
- **`vx inspect`**：`VX-P6-Uncensored-VTQ-3.4bpw`（`1,224` テンソル、unknown `0`、missing `0`、誤報 QSA 通知 `0` 件）および `VX-P6-Uncensored-NL4`（誤報 QSA 通知 `0` 件）を確認しました。
- **4× V100 TP+EP 検証範囲**：4× V100-16GB + `31 GiB` ホスト RAM での TP+EP ロックステップ `KvTier::Ram` 分離（`ForceOff`、`Auto`、`--kv-ram-gb 12`、`--kv-ram-gb 0.1`）と rank 0 `PleTier` 共有経路は `tests/realworld_hardening_fixture.cpp` スイート #12 で自動検証済みです。本リリース検証時点で `epyc-server` GPUs 1–5 が他並行ワークロードに使用中だったため、4 GPU 実機サービング実測は未実施です。

---

## 3. ビルドおよび回帰検証マトリクス

| 検証対象 | ハードウェア / ツールチェーン | 検証結果 |
| :--- | :--- | :--- |
| **Linux GCC 13 Host（`-DVX_CUDA=OFF -DVX_WERROR=ON`）** | `epyc-server` GCC 13 | 警告 `0`、**CTest `41/41` PASS**、`vx-realworld-hardening-fixture` スイート #12（**`197/197`** 項目）PASS、`test_export_fork.py` **`12/12` フォーク PASS** |
| **Windows MSVC 19.44 Host（`-DVX_CUDA=OFF -DVX_WERROR=ON`）** | Windows x64 MSVC 19.44 `/W4 /WX` | 警告 `0`、`vx-realworld-hardening-fixture`（**`197/197`** 項目、Windows `NO_BUFFERING`/IOCP `PleTier` 固定 + CLOCK 負荷）、`vx-plan-fixture`、`vx-close-fixture`（`1,803/1,803`）PASS |
| **Volta CUDA 12.9（`-DVX_CUDA=ON -DVX_WERROR=ON -DCMAKE_CUDA_ARCHITECTURES=70`）** | `epyc-server` CUDA 12.9 + 1× V100-SXM2-16GB | 警告 `0` ビルド、`vx-realworld-hardening-fixture`（`197/197`）、実機 `VX-P6` 6 条件 PLE A/B + 4 条件 `--mode reproducible` ビット一致 + 実機 `vx serve` HTTP PASS |
| **3 ラウンド上限 Codex レビューゲート** | `gpt-6.3-astra`（`read-only`、R1 `max` + R2 `resume` + R3 クリーンセッション） | R1 7 件（`P0=1, P1=6`）、R2 残余 2 件、R3 クリーンセッション境界不具合 5 件をすべて修正しスイート #12 回帰アサーションを追加（`197/197`） |
| **12 フォークバージョン整合** | `scripts/export_fork.py` + `tests/test_export_fork.py` | `CMakeLists.txt`、`src/core/version.h`、`scripts/{vx_pull,export_fork}.py`、`docker-ghcr.yml`、全 12 `fork/profiles/*.cmake` を `1.2.3` に統一 |
