# CUDAXceed v1.2.0 リリースノート — CUDA 12.5+ Green Contexts SM パーティショニング、Persistent `ATXQ`/`VXQ` デコードメガカーネル、`CpuLane` 世代キャッシュ（`VoltaXceed#77`）および実機修正（`#37`、`VoltaXceed#78–#82`）

<p align="center">
  <a href="RELEASE_NOTES_v1.2.0.md">English</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.0.ko.md">한국어</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.0.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <strong>日本語</strong>
</p>

**CUDAXceed v1.2.0** は、静的 `libcuda` 依存ゼロのクリーンルーム **CUDA 12.5+ Green Contexts SM パーティショニング**と、VRAM 常駐 `M=1` `ATXQ`/`VXQ` モデル向け **SM 単位単一起動 Persistent FFN デコードメガカーネル**の 2 つのアーキテクチャ機能を導入し、さらに **`VoltaXceed` PR `#77`** ワーカー専用 `CpuLane` 世代キャッシュ（＋並行性修正 2 件）および実機マルチ GPU・Volta `sm_70`・オフロード・`vx serve` の 6 件の修正（**`CUDAXceed #37`**、**`VoltaXceed #78–#82`**）を統合したマイナーリリースです。

---

## 1. リリースハイライト

### 1.1 CUDA 12.5+ Green Contexts SM パーティショニング（`src/gpu/green_ctx.cuh`、`tests/green_ctx_fixture.cu`、`ds41_expert_pool.cu`、`hybrid_engine.cu`）

- `cudaGetDriverEntryPointByVersion` を用いて `cuDevSmResourceSplitByCount`、`cuDevResourceGenerateDesc`、`cuGreenCtxCreate`、`cuGreenCtxStreamCreate`、`cuGreenCtxDestroy` を実行時解決するクリーンルーム動的 Driver API ラッパー（`src/gpu/green_ctx.cuh`）を追加しました（最小ドライバ `12050` / CUDA 12.5+、`libcuda.so` / `nvcuda.dll` 静的リンク 0 件）。
- 旧ドライバ（`< 12.5`）や非対応 GPU では起動エラーなしで通常の non-blocking CUDA ストリームへ自動フォールバックします。
- `src/ds41/ds41_expert_pool.cu` と `src/dense/engine/hybrid_engine.cu` に `VX_GREEN_CTX`（`0` / `1` / `auto`）および `VX_GREEN_CTX_AUX_SMS` を配線し、`scripts/export_fork.py` へ `gpu/green_ctx.cuh` を追加することで全 12 フォークの自己完結ビルドを維持しました。
- **`RTX 3060 12GB` 実機検証（`sm_86`、28 SMs、ドライバ 13.3、CUDA 12.9 ランタイム、`vx-green-ctx-fixture`）**：
  - `24+4`、`22+6`、`20+8` 分割すべてでハードウェア `%smid` 重複 **`0` 件**を確認しました。
  - 飽和コンピュート下での A/B 補助カーネル遅延（15 回、`24+4` SMs）：

| ストリーム構成 | 補助カーネル p50 | 補助カーネル p95 | 補助カーネル平均 | 隔離倍率 |
| :--- | ---: | ---: | ---: | ---: |
| 通常 Non-Blocking ストリーム | `11.721 ms` | `12.079 ms` | `11.810 ms` | `1.0×` |
| **Green Context 分割（`24+4` SMs）** | **`0.055 ms`** | **`0.116 ms`** | **`0.063 ms`** | **`p50 212.0×` / `p95 104.5×`** |

### 1.2 `M=1` `ATXQ`/`VXQ` FFN デコード向け SM 単位単一起動 Persistent メガカーネル（`src/dense/kern/gpu_persistent_decode.cuh`、`tests/persistent_decode_bench.cu`、`hybrid_engine.cu`、`axd_kcheck.cu`）

- VRAM 常駐 `M=1` `ATXQ`/`VXQ` FFN デコード用のクリーンルーム単一起動 Persistent メガカーネル（`VX_PERSISTENT_DECODE=auto|1|det|0`）を追加しました。
- acquire-release デバイスアトミック（`atom.acq_rel.gpu.global.add.u32`）を使用し、`--mode reproducible` / `EngineConfig::deterministic` および有効な Green Context SM サブセットに対応します。
- `sm_70`/`sm_86`/`sm_90a` 全アーキテクチャで **`0 B` ローカルスピル**（`vx-audit-ptxas-spills` PASS）および `VX_GREEN_CTX=1 VX_PERSISTENT_DECODE=1` 下の `vx dense kcheck` **失敗 `0` 件**（`gc_sm4_diff=0.0`、`replay_diff=0.0`）を確認しました。

### 1.3 `VoltaXceed` PR `#77` アップストリーム統合（`CpuLane` ワーカー専用世代キャッシュ）＋ 並行性修正 2 件（`src/offload/cpu_lane.{h,cpp}`、`tests/cpu_lane_cache_fixture.cpp`）

- ワーカー専用の世代キャッシュ付き `xbuf`/`e2` ホストオフロードバッファ（`src/offload/cpu_lane.{h,cpp}`）を移植し、`tests/cpu_lane_cache_fixture.cpp` を追加しました。
- アップストリーム監査で発見した並行性バグ 2 件（`try_dq()` 再利用時の `w->xbuf_gen` 無効化漏れ P0、`stop()/start()` 時の世代リセット漏れ P1）を同時修正しました。
- `vx-cpu-lane-cache-fixture` で **`50/50` マルチスレッドストレステスト PASS** を確認しました。

### 1.4 実機マルチ GPU・Volta `sm_70`・オフロード・`vx serve` 修正（`CUDAXceed #37`、`VoltaXceed #78–#82`）

- **`CUDAXceed #37`（TP=2 `--max-slots >= 2` + DFlash-2）**：マルチスロット GPU サンプラーライフサイクル、スロット索引付き SWA KV コミット（`Tp2TreeCommitPlan32::swa_slot_id`）、バッチツリールーティング、`prefill_slot > 0` タップ取得、DFlash アテンション位置、および `release_slot_kv()` 後のアイドル SWA プレフィックス保持を修正しました（`tp2_engine.cu`、`dflash_drafter.cu`、`batch_scheduler.cpp`）。
- **`VoltaXceed #78`（`sm_70` Qwen4-35B VTQ デコード回帰）**：Volta `sm_70` 正規 VTQ HC3 + `vtq_direct` 融合 route-prep 経路を復旧し（正規 VTQ タイプ ID `64..69` の 64 ビットマスクシフト溢れを解消）、`VtqWarpCb` を K ループ外へホイストしました。また Default モードの `VX_TP_HOST_FP16=auto` 対称 FP16 ホストメールボックスリダクション（Exact/Reproducible/verify は FP32 維持）と `H=2048` DFlash-2 `gamma`/`gamma_relax` 既定値を復元しました。
- **`VoltaXceed #79`（P6-Flash + `mtp.vxd` greedy 決定性 / 早期 EOS / `--mtp-resident > n_expert`）**：`s3_tail_skip`（`tail-skip-r7`）、`s3_tail_depth_r6`、`shadow_tail` を OptIn へ降格して `--mode default` でルーティング済みエキスパートを 0 件ドロップとしドラフト対ルート整合性を維持しました（`--mode fast` と S5 window-tail opt-in では明示的 `--disable` を尊重しつつ `tail-skip-r7` を自動バンドル）。また `--mtp-resident > n_expert` は警告を出して安全クランプします。
- **`VoltaXceed #80`（P6-Flash MTP ドラフタ 448/512 自動 LRU 常駐）**：自動 MTP LRU のホストピンが `VX_MMAP_OFFLOAD=auto` の RAM 余裕を圧迫しないようガードし、`>= 15 GB` GPU に空き VRAM がある場合は `<= 2.0 GB` MTP エキスパート表を全量（`E/E`）VRAM 常駐として起動レポートに `MTP residency:` 行を追加しました。
- **`VoltaXceed #81`（P6-Flash 28.8 GB PLE 常駐）**：Linux `MappedFile::lock_range()`（`mlock()`）および `--ple-lock` / `VX_PLE_LOCK=1`（`std::optional<bool>` により CLI フラグが環境変数に優先）を追加し、`vx`・`vx-prefill` へ `--ple-direct` / `--ple-map` / `--ple-lock` と構造化 PLE モード／フォールバックログを配線しました。
- **`VoltaXceed #82`（Mistral 5 `vtq_mod` プリフィル分割 & `vx serve` オプション）**：`mistral5/vtq_mod` のワークロード認識自動プリフィルチャンク設定を復旧し、`vx serve` から Mistral 5・Gemma 4・DeepSeek-V4.1・サービングスケジューラ `--chunk-max` へ `--chunk <rows>` を伝播しました。また `vtq_mod` ネイティブ `--lora` / `--lang-guard` を有効化し、プライマリ `mistral5`/`gemma4` バックエンドでは `--lang-guard auto` / `--lang-profile` を警告付きで無効化（`force` / `--ban-mask` は fail-closed 維持）しました。

---

## 2. ビルド・スピル・Codex マージゲートおよびクロスプラットフォーム検証マトリクス

| 検証項目 | ハードウェア / ツールチェーン | 検証結果 |
| :--- | :--- | :--- |
| **Codex マージゲートレビュー（`gpt-6.3-astra`）** | PR `#38` 最大 3 ラウンド（`R1 max` → `R2 high resume` → `R3 high clean`） | R1 で P1 9 件検出（全件 `136a181` で修正）→ R2 で 8/9 解消・回帰 0 件確認（残り S5 結合を `86db4f9` で修正）→ R3 で既出 P1 全件解消を確認（`P0=0`）し最終 P1 1 件（`cuGreenCtxStreamCreate` 最小ドライバ `12050` / CUDA 12.5+）を検出、`5e4ef03` で修正・再検証完了 |
| **Linux GCC 13 Host（`-DVX_CUDA=OFF`）** | `epyc-server` GCC 13（`86db4f9`） | `175/175` ターゲット（警告 `0` 件）、**CTest `39/39` PASS**、`vx sim` 違反 `0` 件、`vx-export-fork-selftest` **`12/12` フォーク PASS**、`vx-loss-policy-fixture` **`71/71` チェック PASS** |
| **Linux CUDA 12.9（`70-real;90a-real`、`-DVX_WERROR=ON`）** | `epyc-server` GCC 13 + CUDA 12.9 | `261/261` ターゲット（警告 `0` 件）、`vx-kernel-stack-ratchet` PASS、`vx-audit-ptxas-spills` PASS（`0 B` スピル）、`ldd` にて `libcuda.so` 静的依存 0 件を確認 |
| **Windows MSVC + CUDA 12.9（`sm_86`、RTX 3060）および CUDA 13.5** | VS 2022 BuildTools + CUDA 12.9 & 13.5（`5e4ef03`） | `vx-green-ctx-fixture` PASS（`p50 212.0×` / `p95 104.5×`、SM 重複 `0`）、`vx-plan-fixture` `ALL_PLAN_FIXTURE_PASS`、`vx-cpu-lane-cache-fixture` `50/50` PASS、`vx dense kcheck`（`VX_GREEN_CTX=1 VX_PERSISTENT_DECODE=1`）失敗 `0` 件、CUDA 13.5 `nvcc.exe /W4 /WX` PASS、`dumpbin /IMPORTS` にて `nvcuda`/`cublas` 静的インポート 0 件を確認 |

---

## 3. クリーンルームおよびライセンス表記

`src/gpu/green_ctx.cuh` および `src/dense/kern/gpu_persistent_decode.cuh` は独自のクリーンルーム実装であり、外部サードパーティのソースコードは一切複製していません。アップストリームのライセンスおよびサードパーティ表記は [LICENSE](../LICENSE) および [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) にそのまま維持されています。
