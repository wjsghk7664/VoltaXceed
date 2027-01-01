# CUDAXceed v1.2.1 リリースノート — 実運用エンドツーエンド強化（サービング/API・マルチスロット/マルチGPU・オフロード/ディスパッチ/投機デコード）および恒久 CI 回帰ゲート

<p align="center">
  <a href="RELEASE_NOTES_v1.2.1.md">English</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.1.ko.md">한국어</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.1.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <strong>日本語</strong>
</p>

**CUDAXceed v1.2.1** は、実運用における信頼性を全面強化するパッチリリースです。サービング/API/CLI、マルチスロット/マルチGPU キャッシュ、オフロード/量子化ディスパッチ、CI 盲点の 4 領域にわたるソースコード全数監査に基づき、**実運用 P0 12 件・P1 17 件**および **Codex マージゲート P1 指摘 7 件**をすべて修正し、CTest・UBSan・E2E プロトコル CI・実機 GPU `kcheck` にまたがる**恒久的な回帰防止ゲート**を導入しました。

---

## 1. 主な変更点

### 1.1 サービング・プロトコル・トークナイザー・CLI 強化

- **Dense `<tool_call>` 特殊トークン保持（`src/dense/server/openai_server.{h,cpp}`）**：`TagOutputStreamParser::push_token()` を更新し、単一特殊トークンの `<tool_call>`/`</tool_call>` 区切りが `skip_special=true` で消失して生 JSON が `content` へ漏洩する不具合を解消し、構造化 `tool_calls` へ正しく分離しました。
- **`vx::json_escape()` の UTF-8 検証（`src/core/json.cpp`）**：マルチバイト UTF-8 シーケンスを検証して不完全な部分バイトトークンを `U+FFFD` へ置換し、日本語・韓国語・CJK・絵文字のバイト単位 BPE トークンで `logprobs: true` 指定時も常に有効な UTF-8 JSON を出力するようにしました。
- **Dense ストリーミング対数確率同期とエラーフレーミング（`src/dense/server/openai_server.{h,cpp}`）**：
  - `TokenIdTracker` と `LogprobTrackerT` を `StopSequenceFilter` と連動させ、UTF-8 分割トークンでも `delta_token_ids` と `logprobs` を同一タイミングで確定・送出し、`/v1/completions` および `/v1/chat/completions` の最終 SSE チャンクにも残余対数確率を含めました。
  - ストリーム途中のスケジューラ/CUDA エラー時にソケットを即切断せず、構造化 SSE エラーフレーム・`[DONE]`・chunked 終端（`0\r\n\r\n`）を正しく送信します。
- **統合 `serve::Tokenizer` 事前分割規則と HF `tokenizer.json` 強化（`src/serve/tokenizer.cpp`）**：
  - `qwen3`/`qwen2`/`deepseek-r1-qwen` を `PreKind::Qwen35`、`llama-bpe`/`llama3`/`smaug-bpe` を `PreKind::LlamaBpe`（`\p{N}{1,3}`）、`deepseek-v3` を 3 段階分離の `PreKind::HyV4` へ接続し、OpenAI 原則に準拠した `PreKind::Gpt2`（`split_gpt2`：連続 `\p{N}+` と任意先頭スペース）を新規実装しました。未実装の事前分割器は暗黙の誤トークン化を避けるため明示的拒否（fail-closed）します。
  - 重複する空文字 `""` パディングトークン、欠損マージ規則、HF `tokenizer.json` の欠番 ID（`<SPECIAL_N>`）を安全に処理します。
- **ストリームキャンセル・CLI 優先順位・バックエンド整合性（`src/serve/{anthropic,ollama,http_server,openai,cli,gpu_backend,dense_backend}.cpp`、`src/dense/cli/axd_main.cpp`、`src/dense/plan/dense_planner.h`、`src/hy4/hy4_backend.cpp`、`src/gpu/qwen4_fitq2_engine.cu`）**：
  - キャンセルされたストリームが Anthropic `/v1/messages` で偽の `end_turn` になったり Ollama `/api/*` で NDJSON が途切れたりしないよう明示的エラーフレームを送出し、`openai.cpp` に `hy4` `<tool_calls:opensource>` 分割タグ保留を追加しました。
  - 環境変数に対する CLI 優先順位（`AXD_EXACT_FP32`、`AXD_NO_RELAX`、`VX_COMMIT_SYNC`）を修正し、`vx dense run --prefill-chunk` 接続、`cmd_bench_serve` 全ブールオプションの `parse_dense_bool_arg()`（`=false`）統一、`parse_parallel_pref()` への `--parallel split` 別名追加、複数トラック `--track-opt "s5:...|s3:..."` の `|` 分割、`--models-dir` カタログ `/v1/models/swap` 時の `drafter-auto=1` 維持、および `VX_KV_DTYPE` 解決後の Dense exact FP16 KV 最終強制を実装しました。
  - `Hy4ServeBackend`（`"stages"`・UUID/PCI デバイス解決、`--draft auto`、`--chunk`/`--mode`、`RequestError` 隔離による恒久 503 防止）および `Qwen4Fitq2ServeBackend`（`open_slot()`/`forward_tokens()` 入口での `cudaSetDevice`、文法マスク空分布時の fail-closed `RequestError`、`"slots"`/`"max-slots"`、UUID/PCI デバイス解決）を修正しました。

### 1.2 マルチスロット・マルチGPU・プレフィックスキャッシュ・Hopper 強化

- **DS4.1 共有 GPU KV スラブ所有権保護とマルチモーダルサービング（`src/ds41/{ds41_engine.h,ds41_engine.cu,ds41_fitq2_engine.cu}`、`src/serve/{backend.h,sched.h,sched.cpp,openai.cpp,ds41_backend.cpp}`）**：
  - `clear_preserving_gpu_slabs()` および `ensure_ds41_gpu_kv_slab()` に `use_count() == 1` ガードを追加し、共有スナップショットスラブをインプレース初期化せず分離割り当てするよう修正しました。
  - `--device >= 1` 対応のため `Ds41Fitq2Engine` の `step_one_token()`/`forward_tokens()` 入口に `cudaSetDevice(cfg.device)` を追加しました。
  - DS4.1 `--vision` リクエストを `openai.cpp`/`sched.cpp`（`prepare_multimodal_prompt`、`chunk_start_pos`、`vision_key`）へ正式配線し、`Ds41Backend::prefix_compat_hash()` を補完しました。
- **Dense Paged-KV SWA 再利用・`truncate_slot_kv()` 同期・GPU COW（`src/dense/engine/{paged_kv.h,hybrid_engine.{h,cu},fitq1_engine_backend.cu,fitq1_tp2_backend.cu}`）**：
  - SWA ブロックトリム基準を `max_swa_win` に修正（混在ウィンドウ層の早期切り捨て防止）、SWA サフィックス基数キャッシュ再利用の保持、`truncate_slot_kv()` と `PagedKvManager` の同期、共有/確定ブロック書き込み前の `prepare_write_range()` GPU D2D COW 複製、HTTP 503 アドミッション制御用の `paged_glob`/`paged_swa` 保守的統計統合、および `HybridDenseEngine::raw_backend()` への直接委譲簡素化を行いました。
- **TP 語彙整列・Hopper Split-KV プール・マルチスロット投機デコード（`src/dense/engine/tp2_engine.cu`、`src/arch/hopper/hopper_kernels.cu`、`src/dense/kern/gpu_dense_ops.cuh`、`src/dense/spec/{dflash_drafter.cu,batch_scheduler.cpp}`、`src/spec/dflash2_cuda.cu`、`src/serve/sched.cpp`）**：
  - TP2/TP4 の `vocab_shard` 境界を 64 トークン整列し、64 ビット GPU 文法ビットマスクのシャード跨ぎずれを解消しました。
  - Hopper `sm_90a` の静的 Split-KV スクラッチをデバイス・ストリーム別有界プール（CUDA Graph キャプチャ外での事前確保・解放）へ置き換え、`hopper_compute_paged_decode_gqa_splits()` とグラフキーを一致させました。
  - `DFlashDrafter::propose_chained_continuation()` の状態整合（`slot_max_written_end[0]`・共有活性状態・`adapair_s8`・実効 SWA 境界）、スロット別 `on_slot_prefill_tap_chunk(slot_id, ...)`、`DFlash2` 単一スロット巻き戻し（`kv_ring_covers` + `ctx_len`）、および `Scheduler::deliver()` の早期停止/`think_cap` KV 汚染ガードを修正しました。

### 1.3 オフロード・量子化ディスパッチ（`0..127`）・WDDM メモリ強化

- **128 ビット `GgmlTypeBitset` とエイリアシング解消（`src/kern/type_bitset.h`、`src/kern/hc3_expert_impl.cuh`、`src/gpu/engine_hc3_expert.cu`、`src/offload/{cpu_lane.h,cpu_lane.cpp,moe_stage_window.cuh,sched.cpp}`）**：
  - 64 ビット型マスクと `[64]` テレメトリ配列を境界検証付き `0..127` `GgmlTypeBitset` および `CpuLaneStats::kMaxTypes = 128` へ全面移行し、未定義シフトおよび `VXQ`/`VTQ` の mod-64 衝突（`VXQ_T3(85)` 対 `IQ3_S(21)`）を排除、`launch_gu_to_hbuf` に Volta VTQ サポートを追加しました。
- **暗黙非可逆ゼロ方針および RAM/WDDM ガード（`src/offload/{s3_registry.cpp,engine_track.cuh,moe_stage_host.cuh}`、`src/gpu/engine_impl.cuh`、`src/spec/{spec_engine.h,spec_env_config.cuh}`、`src/gemma4/*`、`src/mistral5/*`、`cmake/arch_pack.cmake`、`scripts/export_fork.py`、`src/kern/registry.h`）**：
  - `s3_q2_live_r7` と `moe_cpu_act` を `OptIn` へ降格（`--mode fast` にバンドル）、`out.fitq` ゲート修正および `e.pick` 後への `[ROOFLINE-EST]` 出力順是正を実施しました。
  - `dmtp_diet` の自動常駐ヒント伝播（`mtp_resident_auto_hint`）、`spec_env_config.cuh` の循環 `eff_pool` RAM 判定、極限 RAM 圧迫時の `moe_stage_host.cuh` `usable_mm_b` 反転条件、Gemma 4/Mistral 5 の Windows WDDM 利用可能 VRAM 上限と `--ctx auto`、`CardMatch::matches()` の `cc_minor` 判定、`cmake/arch_pack.cmake`・`scripts/export_fork.py` への `CX_ARCH_HAS_SM80_PLUS` 統合に加え、`src/dense/kern/gpu_persistent_decode.cuh` の Turing `sm_75` `persistent_min_ctas_per_sm()` を `<= 4` CTAs/SM（`1024` スレッド/SM）へクランプして Linux 7 アーキテクチャ `-DVX_WERROR=ON` `ptxas` ビルドを正常化しました。

### 1.4 恒久回帰防止 CI・GPU ゲート（Wave 3）

- **`tests/realworld_hardening_fixture.cpp`** を新設し CTest へ登録（9 スイート計 `144/144` 項目：UTF-8 `json_escape`、Dense `<tool_call>` 分離、基準事前分割トークン ID、`--mode default` `Lossy::DefaultOn` ホワイトリスト、`GgmlTypeBitset` 0..127、`Ds41GpuKvSlab`、`PagedKvManager` SWA/truncate/COW、`CardMatch`/`CpuLaneStats`、UTF-8 ストリーミング logprob 一致、`--parallel split`）。
- **`.github/workflows/ci.yml`** へ **`tests/e2e_realworld/run_ci_mock.sh`**（実 TCP/HTTP/SSE/Anthropic/Ollama/Router 39 テスト）を統合し、**`CMakeLists.txt`** へ **`tests/test_staged_converters.py`** を登録しました。
- `plan_fixture.cpp`、`silicon_atlas_policy_fixture.cpp`、`green_ctx_fixture.cu` に **`VX_REQUIRE_GPU=1`** 暗黙スキップ禁止ガードを追加し、`src/dense/cli/axd_kcheck.cu` に 1-GPU `slot=1` + `truncate_slot_kv(1, 20)` + GPU COW + `release_slot_kv()` 検証を追加しました。

---

## 2. ビルド・監査・Codex マージゲート検証マトリクス

| 検証対象 | ハードウェア / ツールチェーン | 検証結果 |
| :--- | :--- | :--- |
| **Codex マージゲートレビュー（`gpt-6.3-astra`、read-only）** | 2 ラウンド収束（`R1 max` → `R2 high` 範囲限定 `resume`） | **`# READY TO MERGE`** — **`P0=0 · P1=0`**（`75e1d9f` で R1 P1 7/7 全件解消、`HybridDenseEngine` P2 簡素化、`vx.exe` CLI パーサー 8/8 独立検証通過） |
| **Linux GCC 13 Host（`-DVX_CUDA=OFF -DVX_WERROR=ON`）** | `epyc-server` GCC 13 | `177/177` ターゲット（警告 `0`）、**CTest `41/41` PASS**、`vx sim` 違反 `0`、`vx-realworld-hardening-fixture` **`144/144` PASS**、`vx-export-fork-selftest` **`12/12` フォーク PASS** |
| **UBSan（`-fsanitize=undefined -fno-sanitize-recover=all`）** | `epyc-server` GCC 13 | `vx-realworld-hardening-fixture` **`144/144` PASS、`0` UB** |
| **E2E Real-World Lane A（`tests/e2e_realworld/run_ci_mock.sh`）** | `epyc-server` | **`39 passed, 0 failed`**（`43.10s`） |
| **Linux CUDA 12.9（`70-real;90a-real` + `75-real`、`-DVX_WERROR=ON`）** | `epyc-server` GCC 13 + CUDA 12.9 + V100 `sm_70` | `263/263` ターゲット（警告 `0`）+ `sm_75` `hybrid_engine.cu`/`axd_kcheck.cu` `ptxas --warning-as-error` PASS（エラー・警告 `0`）、`ldd` 静的 `libcuda.so`/`libcublas` 0 件、`vx-kernel-stack-ratchet` PASS、`vx-audit-ptxas-spills` PASS（`0 B`）、V100 `vx-realworld-hardening-fixture` **`144/144`**、V100 `vx dense kcheck` **`0 failure(s)`** |
| **Windows MSVC `/W4 /WX` + CUDA 12.9（`sm_86`）** | VS 2022 BuildTools + RTX 3060 12GB | エラー `0`、`dumpbin /IMPORTS vx.exe` 静的 `nvcuda`/`cublas` 0 件、`vx-realworld-hardening-fixture` **`144/144`**、`vx-serve-protocol-fixture` **`3,517`**、`axd-host-tests` **`0 failures`**、`vx-plan-fixture` **PASS 32**、`vx-green-ctx-fixture` **PASS（`p50 224.1×` / `p95 171.0×`）**、`vx dense kcheck` **`0 failure(s)`** |

---

## 3. クリーンルームおよびライセンス表記

`v1.2.1` のすべての変更（`src/kern/type_bitset.h`、`split_gpt2`、`LogprobTrackerT`、`tests/realworld_hardening_fixture.cpp` を含む）は独自実装であり、外部プロジェクトのソースコードは一切コピーしていません。アップストリームのライセンスおよびサードパーティ帰属表記は [LICENSE](../LICENSE) および [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) にそのまま維持されています。
