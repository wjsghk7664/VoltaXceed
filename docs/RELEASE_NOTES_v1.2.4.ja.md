# CUDAXceed v1.2.4 リリースノート — 5 領域実使用バグ 51 件一括修正（P0 6・P1 26・P2 19）

<p align="center">
  <a href="RELEASE_NOTES_v1.2.4.md">English</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.4.ko.md">한국어</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.4.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <strong>日本語</strong>
</p>

**CUDAXceed v1.2.4** は、`v1.2.3` に対する 5 領域コード監査でソース交差検証された **51 件の実使用不具合（P0 6 件・P1 26 件・P2 19 件）**を、コア GPU・プリフィル・PLE/KV-RAM・サービング/HTTP/CLI・DeepSeek 4.1・Gemma 4・Mistral 5・HY4・Dense/VLM および全 12 エクスポートフォークにわたって一括修正した安定化リリースです。

---

## 1. 致命不具合の修正（P0 — 6 件）

1. **マルチ GPU TP+EP `--mode exact`（`w.exp_tp`）プリフィル GPU 範囲外アクセスおよび FITQ クラッシュ（`src/prefill/pf_engine.cuh`）**：
   - Gate/Up・SiLU/prep・Down・`pf_kcheck` 全経路へ `eff_ff = (w.exp_ff > 0) ? w.exp_ff : D.ff` および `ep_slice_lo(l)`/`ep_slice_hi(l)` を適用し、`all_layers_fitq()` に `!lw.exp_tp` ガードを追加してマルチ GPU TP+EP `--mode exact` / `VX_TP_EXPERT_TP=1` での `tp_world×` GPU OOB と FITQ IMMA ワークスペースクラッシュを解消しました。
2. **DeepSeek 4.1 Serial-PP 分割 `lm_head`（`pp_sharded_head_`）GPU OOB（`src/ds41/ds41_engine.cu`）**：
   - `forward_single_node()`（`try_gpu_verify_cb` ガード含む）および `run_super_chunk_prefill()` に `run_pp_sharded_lm_head_eval()` 分岐を追加し、分割確保された `term.d_lm_head`/`term.d_logits` に対する全語彙範囲外アクセスを防止しました。
3. **DeepSeek 4.1 FITQ 2.0 `k_ds41f2_mhc_pre` マルチブロックグローバルメモリ競合（`src/ds41/ds41_fitq2_engine.cu`）**：
   - 20 反復の 4×4 Sinkhorn 正規化をスレッドローカルレジスタへ移行し、グローバル `post_out`/`comb_out` 書き込みを `blockIdx.x == 0 && threadIdx.x == 0` のみに限定しました。
4. **DeepSeek 4.1 FITQ 2.0 `k_ds41f2_mhc_pre` 必須 `rsqrt(mean(h^2)+eps)` 正規化欠落（`src/ds41/ds41_fitq2_engine.cu`）**：
   - 全 `4 * dim` 要素に対する単一 CTA `k_ds41f2_mhc_rsqrt` を追加し、正規 `ds41_kernels.cu` と同一の `hc_mix[i] * rsqrt_val * sc + hc_base[i]` を適用しました。
5. **Dense `JsonSchemaGrammar::allowed_bitset()` ヒープ Use-After-Free（`src/dense/spec/json_grammar.{h,cpp}`、`speculative.cpp`、`batch_scheduler.cpp`）**：
   - `mask_cache_` を `std::shared_ptr<const std::vector<uint64_t>>` 化し `allowed_bitset_shared()` を追加することで、4,096 エントリ到達時の `mask_cache_.clear()` 後も投機検証中のビットセット所有権を維持するよう修正しました。
6. **Dense GGUF TP=2/4（`tp2_engine.cu`）マルチモーダル Vision KV `mm_tag=0` 上書き汚染（`src/dense/engine/tp2_engine.cu`）**：
   - `slot_had_mm != 0` 時に `commit_slot_kv_tokens()` が `<image_pad>` ブロックを `mm_tag=0` で封印・重複排除しないよう修正し、SWA・非 SWA VLM の双方で `prepare_slot_prefix()`/`can_reuse_slot_kv_prefix()` を強化しました。

---

## 2. 高影響不具合の修正（P1 — 26 件）

### 2.1 `v1.2.3` PLE・`KvTier::Ram`・マルチ GPU・コアプリフィル/デコード
- **マルチスロット `vx serve` 固定 `--ctx` + `KvTier::Ram` RAM 0 ページ修正（`src/gpu/kv_page_pool.h`、`src/gpu/engine_impl.cuh`）**：純粋数学プランナー `plan_kv_ram_overflow()` を追加し、`usable_pages` を単一スロット `D.max_pages` ではなくマルチスロット `target_total_pages` と比較することで `fit.slots * fit.vram_ctx >= ctx` 下でもオーバーフロー RAM ページ割当てを復元しつつ、単一スロット不足時の fail-closed を維持しました。
- **Windows IOCP `PleTier` 短命プリフィルスレッド恒久 `-995`（`ERROR_OPERATION_ABORTED`）修正（`src/tier/ssd_io.{h,cpp}`、`src/tier/ple_tier.{h,cpp}`）**：Windows IOCP の背景 `wanted_`/`qbg_` `ReadFile` 投入を常駐 `PleTier::loop()` スレッドに限定し、短命スレッド終了時の `IoCancelThreadIo()` による進行中プリフェッチ強制キャンセルを防止しました。
- **TP+EP rank 0 `mapped(auto)` + `--ple-lock` ピア伝播（`src/gpu/engine.{h,api.cuh}`、`src/multi/multi_engine.cpp`）**：rank 0 がマップ常駐を選択した際にピアランクへも伝播させ、`mlock()` による `MemAvailable` 減少で `K-1` 個の非共有 `PleTier` が重複生成される問題を解消しました。
- **`vx-spec` 単独 `--kv-ram` 3 値パース（`src/spec/vx_spec_main.cpp`）**：`vx::cli::norm_tri_auto01` により `vx serve`/`vx run` と整合させました。
- **既定 `--kv q4` 1-bit QJL プリフィル QSA バイパス修正（`src/prefill/pf_engine.cuh`）**：全非 QJL プリフィル分岐を `!has_q4_qjl` でガードしプリフィル・デコード間の QJL 補正整合性を確保しました。
- **Ampere+ デコード LoRA 高速経路ガード（`src/gpu/engine_impl.cuh`）**：`step_moe_shared_combine()`（`ffn_down_shexp`）と `hc_q4k_up_mix`（Q4_K `hc_*_up`）へ `lora_slot < 0` を追加しました。
- **`--opt-in gdn-fp16` `tier::state_out`/`state_in` 同期（`src/tier/engine_track.cuh`）**：スナップショット退避・復元前後で `P.gdn_state_f16 <-> P.gdn_state` 変換を実行するようにしました。
- **`VX_PF_MOE_ZEROSYNC=0` 短プロンプト FITQ プリフィルクラッシュ（`src/prefill/host_plan.h`、`src/prefill/tpep_pf_ops.cu`）**：`fitq_imma_ws` と `pf_ampere_fitq_imma_env_enabled()` を `VX_PF_MOE_ZEROSYNC != 0` に連動させました。

### 2.2 サービング HTTP・セキュリティ・プロトコル・CLI
- **Chunked HTTP リモート画像 `size_t` オーバーフロー DoS 防止（`src/serve/remote_image.cpp`）**：`read_exact()`・chunked 復号・EOF 読込ループの全加算上限検査をオーバーフロー安全な減算判定へ置換しました。
- **動的 `POST /v1/lora` 後のホットスワップロールバック恒久 503 修正（`src/serve/cli.cpp`）**：失敗時ロールバックで `prev_lora` から `rollback_args.opt["lora"]` を直接再構築するようにしました。
- **`HttpServer::acquire_api_for_request` 深さ未検証 JSON パース対策（`src/serve/http_server.cpp`）**：単一モデルモード（`catalog.empty()`）では本体パースを省略し、ルーターモードでは `check_json_nesting_depth()` と有界 SAX `"model"` 抽出を適用しました。
- **DS4.1・HY4 CLI オプション登録（`src/serve/cli.cpp`、`src/cli/vx_main.cpp`、`src/hy4/hy4_backend.cpp`）**：`--vision`、`--ced-min`、`--tail-skip`、`--tail-skip-renorm`、`--w2-q8`、`--engram`、`--no-engram`、`--dfly`、`--no-draft`、`--draft-depth`、`--gpus`、`--cpu-threads`、`--max-tokens`、`--n` を登録し、HY4 `vx run` で `--raw` / `--no-think` を反映しました。

### 2.3 Gemma 4・Mistral 5・HY4・ローダー・Dense/VLM
- **Gemma 4 MoE（`src/gemma4/gemma4_engine.cu`）**：GGUF MoE マルチウェーブ固定メタデータ H2D イベント同期を追加し、マルチ GPU ビジョン（`world > 1`）で各ランク固有のデバイス・ストリームに `rc.h2d_img_done` を記録・待機するよう修正しました。
- **Mistral 5 `vtq_mod`（`src/mistral5/vtq_mod/`）**：DSA `scores_stride`（`cfg.max_context`）をフラット `kv_view.max_ctx` から分離して `d_idx_scores` GPU OOB を解消し、`ensure_kv_pages` と MTP 実行完了後にのみ `SlotMeta::mtp_draft_pos`/`mtp_kv_pos` を更新、`allocate_all_ranks_kv_cache()` へ `--kv-ram-gb`/`VX_KV_RAM_GB` 上限を接続しました。
- **HY4（`src/hy4/hy4_engine.{h,cu}`、`src/hy4/hy4_backend.cpp`）**：マルチ GPU V100 `sharded_lm_head_ok_` 時に GPU 温度検証を無効化し、共有 `last_h_t_dev_` をスロット別 `slot_last_h_t_dev_[slot]` へ変更、DFly `want_k` を `hard_max_draft`・`max_tokens_rem - 1`・`max_context - start_pos - 1` でクランプしました。
- **DS4.1 ローダー（`src/ds41/vxds_format.cpp`）**：`.vxds`/`.gguf`/`.safetensors` 全オフセット・サイズ・形状計算へ `u64_add_in_bounds` と `u64_mul_checked` を適用しました。
- **Dense/VLM（`src/dense/`）**：`Tokenizer::encode()` を `std::optional<bool> add_bos_override` 化し明示 `false` で `<bos>` を抑止、`PipelineEngineBackend::extract_embedding()` の `max_batch`/`max_context` と `ensure_capacity()` 失敗検査を修正、`fitq_dense_model.cpp` の全 `.value()` を null 安全 JSON ヘルパーへ置換、GGUF TP=2/4（`tp2_engine.cu`）へ Gemma 4 双方向ビジョン注意（`d_vision_block_id`）およびチャンク境界整列を移植しました。

---

## 3. 境界強化およびフォークパッケージ修正（P2 — 19 件）

- `MoeStage::before_launch` 対 `pre_loop` `Scheduler::rb_` データ競合（`PreJob::baked_rb`）、`vx stage-plan` `--ple-map`/`VX_PLE_RAM_GB`/`--kv-ram` 競合検査、`VX_PLE_DIRECT`/`--ple-ram-gb auto`/`--kv-ram-gb auto` CLI > Env 優先順位、`PleTier::ht_find()` `-1` 番兵順序および `MultiEngine::io_report()` 共有 PLE 統計を修正しました。
- `vx run` Dense 自動ルーティングフラグ解析、`vx plan` `--devices`/`--kv-mode`/`--max-slots`、`POST /v1/models/swap`・`vx ctl swap` ディレクトリ/バンドル検出および `--ctx auto`、`DenseBackend::lora_json()`・`--paged-kv-tokens`、Qwen4 XML `strict:true` ツール `const` と生テキストフォールバック、`vx bench <dir>` バンドル検出、リモート `vx chat --url` ペナルティ・推論予算転送を修正しました。
- Mistral 5 `run_trunk_chunk` 非エントリ `pp_multi` ステージの null `d_emb` ガード、HY4 `io_uring` `intra` オフセット短読込判定、`ModelFiles::open` 直接 `fitq_manifest.json` パス対応、Gemma 4/Mistral 5/DS4.1 `--dsampler 0` 接続を修正しました。
- `TuringXceed-Dense` `arch-matrix` の Turing `sm_75` 個別表示、`scripts/export_fork.py` MoE `docs/CLI_AND_ENV.md`・`docs/RELEASE_NOTES_v*.md`・48 フォーク README バージョン同期、`scripts/install.ps1` User-Agent（`1.2.4`）、Linux CUDA リリース `-DCMAKE_SHARED_LINKER_FLAGS="-static-libstdc++ -static-libgcc"` および `lib*.so` ポータビリティ検証、Dense `vision::decode_image_bytes()` の展開爆弾サイズ上限チェックを実装しました。

---

## 4. ビルドおよび回帰検証マトリクス

| 検証対象 | ハードウェア / ツールチェーン | 検証結果 |
| :--- | :--- | :--- |
| **Linux GCC 13 Host（`-DVX_CUDA=OFF -DVX_WERROR=ON`）** | `epyc-server` GCC 13 | 警告 `0`、**CTest `41/41` PASS**、`vx-realworld-hardening-fixture` スイート #1–#13（**`209/209`** 項目）PASS、`test_export_fork.py` **`12/12` フォーク PASS** |
| **Windows MSVC 19.44 Host（`-DVX_CUDA=OFF -DVX_WERROR=ON`）** | Windows x64 MSVC 19.44 `/W4 /WX` | 警告 `0`、`vx-realworld-hardening-fixture`（**`209/209`**）、`vx-plan-fixture`、`vx-close-fixture`（`1,803/1,803`）、`vx-serve-protocol-fixture`、`axd-host-tests` PASS |
| **Volta CUDA 12.9（`-DVX_CUDA=ON -DVX_WERROR=ON -DCMAKE_CUDA_ARCHITECTURES=70`）** | `epyc-server` CUDA 12.9 | 警告 `0` ビルド、`vx` + `vx-realworld-hardening-fixture`（**`209/209`**）PASS |
| **12 フォークバージョン整合** | `scripts/export_fork.py` + `tests/test_export_fork.py` | `CMakeLists.txt`、`src/core/version.h`、`scripts/{vx_pull,export_fork}.py`、`scripts/install.ps1`、`docker-ghcr.yml`、全 12 `fork/profiles/*.cmake` を `1.2.4` に統一 |
