# CUDAXceed v1.2.4 Release Notes — Comprehensive 5-Domain Bug Hardening (51 Verified Fixes: 6 P0, 26 P1, 19 P2)

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.4.ko.md">한국어</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.4.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.4.ja.md">日本語</a>
</p>

**CUDAXceed v1.2.4** is a comprehensive stability and correctness release resolving **51 source-verified real-world bugs** (**6 P0**, **26 P1**, **19 P2**) uncovered by a 5-domain audit of `v1.2.3` across Core GPU/Prefill/PLE/KV-RAM, Serving/HTTP/CLI, DeepSeek 4.1, Gemma 4, Mistral 5, HY4, Dense/VLM, and all 12 exported architecture forks.

---

## 1. Critical Fixes (P0 — 6 Fixed)

1. **Multi-GPU TP+EP `--mode exact` (`w.exp_tp`) Prefill GPU OOB & FITQ Crash (`src/prefill/pf_engine.cuh`)**:
   - Computed `eff_ff = (w.exp_ff > 0) ? w.exp_ff : D.ff` and slice bounds `ep_slice_lo(l)`/`ep_slice_hi(l)` across Gate/Up, SiLU/prep, Down, and `pf_kcheck`, and gated `all_layers_fitq()` on `!lw.exp_tp`, eliminating `tp_world×` GPU OOB reads and FITQ IMMA workspace crashes under multi-GPU TP+EP `--mode exact` / `VX_TP_EXPERT_TP=1`.
2. **DeepSeek 4.1 Serial-PP Sharded `lm_head` (`pp_sharded_head_`) GPU OOB (`src/ds41/ds41_engine.cu`)**:
   - Added `pp_sharded_head_` dispatch to `forward_single_node()` (gating `try_gpu_verify_cb`) and `run_super_chunk_prefill()` via `run_pp_sharded_lm_head_eval()`, preventing full-vocab reads/writes past sharded `term.d_lm_head`/`term.d_logits`.
3. **DeepSeek 4.1 FITQ 2.0 `k_ds41f2_mhc_pre` Multi-Block Global Memory Data Race (`src/ds41/ds41_fitq2_engine.cu`)**:
   - Moved the 20-iteration 4×4 Sinkhorn projection into thread-local registers and restricted writes to global `post_out`/`comb_out` to `blockIdx.x == 0 && threadIdx.x == 0`.
4. **DeepSeek 4.1 FITQ 2.0 `k_ds41f2_mhc_pre` Missing `rsqrt(mean(h^2)+eps)` Normalization (`src/ds41/ds41_fitq2_engine.cu`)**:
   - Added 1-CTA `k_ds41f2_mhc_rsqrt` over all `4 * dim` elements and applied `hc_mix[i] * rsqrt_val * sc + hc_base[i]` matching canonical `ds41_kernels.cu`.
5. **Dense `JsonSchemaGrammar::allowed_bitset()` Heap Use-After-Free (`src/dense/spec/json_grammar.{h,cpp}`, `speculative.cpp`, `batch_scheduler.cpp`)**:
   - Converted `mask_cache_` to `std::shared_ptr<const std::vector<uint64_t>>` and added `allowed_bitset_shared()` so multi-node speculative GPU verification holds owning references that survive `mask_cache_.clear()` at 4,096 entries.
6. **Dense GGUF TP=2/4 (`tp2_engine.cu`) Multimodal Vision KV `mm_tag=0` Overwrite (`src/dense/engine/tp2_engine.cu`)**:
   - Prevented `commit_slot_kv_tokens()` from sealing/deduplicating `<image_pad>` blocks when `slot_had_mm != 0` and hardened `prepare_slot_prefix()`/`can_reuse_slot_kv_prefix()` for both SWA and non-SWA VLMs.

---

## 2. High-Impact Fixes (P1 — 26 Fixed)

### 2.1 `v1.2.3` PLE, `KvTier::Ram`, Multi-GPU & Core Prefill/Decode
- **Multi-Slot `vx serve` Pinned `--ctx` + `KvTier::Ram` 0-RAM-Page Fix (`src/gpu/kv_page_pool.h`, `src/gpu/engine_impl.cuh`)**: Added pure-math `plan_kv_ram_overflow()` comparing `usable_pages` against multi-slot `target_total_pages` instead of single-slot `D.max_pages`, restoring overflow RAM page allocation when `fit.slots * fit.vram_ctx >= ctx` while preserving single-slot fail-closed shortfall checks.
- **Windows IOCP `PleTier` Permanent `-995` (`ERROR_OPERATION_ABORTED`) Fix (`src/tier/ssd_io.{h,cpp}`, `src/tier/ple_tier.{h,cpp}`)**: Restricted background `wanted_`/`qbg_` `ReadFile` submission on Windows IOCP to the persistent `PleTier::loop()` thread so exiting short-lived prefill threads never trigger `IoCancelThreadIo()` on in-flight background prefetches.
- **TP+EP Rank-0 `mapped(auto)` + `--ple-lock` Peer Propagation (`src/gpu/engine.{h,api.cuh}`, `src/multi/multi_engine.cpp`)**: Propagated rank-0 mapped residency to TP+EP peer ranks so `mlock()` reducing `MemAvailable` never spawns `K-1` duplicate unshared `PleTier`s.
- **`vx-spec` Bare `--kv-ram` Tri-State Parsing (`src/spec/vx_spec_main.cpp`)**: Aligned `--kv-ram` parsing with `vx serve` and `vx run` via `vx::cli::norm_tri_auto01`.
- **Default `--kv q4` 1-Bit QJL Prefill QSA Dispatch (`src/prefill/pf_engine.cuh`)**: Gated non-QJL QSA prefill kernels on `!has_q4_qjl` so 1-bit QJL correction is preserved in prefill as well as decode.
- **Ampere+ Decode LoRA Fast-Path Guards (`src/gpu/engine_impl.cuh`)**: Added `lora_slot < 0` guards to `step_moe_shared_combine()` (`ffn_down_shexp`) and `hc_q4k_up_mix` (Q4_K `hc_*_up`).
- **`--opt-in gdn-fp16` `tier::state_out`/`state_in` Sync (`src/tier/engine_track.cuh`)**: Synced `P.gdn_state_f16 <-> P.gdn_state` around state snapshot save/restore.
- **`VX_PF_MOE_ZEROSYNC=0` Short-Prompt FITQ Prefill Crash (`src/prefill/host_plan.h`, `src/prefill/tpep_pf_ops.cu`)**: Gated `fitq_imma_ws` and `pf_ampere_fitq_imma_env_enabled()` on `VX_PF_MOE_ZEROSYNC != 0`.

### 2.2 Serving HTTP, Security, Protocol & CLI
- **Chunked HTTP Remote Image `size_t` Overflow DoS (`src/serve/remote_image.cpp`)**: Replaced additive `out.size() + n > max_total` checks with overflow-safe subtraction guards across `read_exact()`, chunked decoding, and EOF reads.
- **Hot-Swap Rollback After Dynamic `POST /v1/lora` (`src/serve/cli.cpp`)**: Rebuilt `rollback_args.opt["lora"]` directly from `prev_lora` on failed swaps instead of crashing with `NotFound` and leaving the server unloaded (HTTP 503).
- **Pre-Depth-Check JSON Parsing in `HttpServer::acquire_api_for_request` (`src/serve/http_server.cpp`)**: Skipped JSON parsing completely in single-model mode (`catalog.empty()`) and added `check_json_nesting_depth()` + bounded SAX `"model"` extraction in Router Mode.
- **DS4.1 & HY4 CLI Flag Registration (`src/serve/cli.cpp`, `src/cli/vx_main.cpp`, `src/hy4/hy4_backend.cpp`)**: Registered `--vision`, `--ced-min`, `--tail-skip`, `--tail-skip-renorm`, `--w2-q8`, `--engram`, `--no-engram`, `--dfly`, `--no-draft`, `--draft-depth`, `--gpus`, `--cpu-threads`, `--max-tokens`, `--n`, and honored `--raw` / `--no-think` in HY4 `vx run`.

### 2.3 Gemma 4, Mistral 5, HY4, Loaders & Dense/VLM
- **Gemma 4 MoE (`src/gemma4/gemma4_engine.cu`)**: Added per-rank event sync on GGUF MoE multi-wave pinned metadata H2D copies, and recorded/synchronized per-rank `rc.h2d_img_done` on each rank's own device/stream for multi-GPU vision (`world > 1`).
- **Mistral 5 `vtq_mod` (`src/mistral5/vtq_mod/`)**: Decoupled DSA `scores_stride` (`cfg.max_context`) from flat `kv_view.max_ctx` to prevent `d_idx_scores` GPU OOB; deferred `SlotMeta::mtp_draft_pos`/`mtp_kv_pos` updates until after `ensure_kv_pages` and MTP execution; wired `--kv-ram-gb` / `VX_KV_RAM_GB` budget capping in `allocate_all_ranks_kv_cache()`.
- **HY4 (`src/hy4/hy4_engine.{h,cu}`, `src/hy4/hy4_backend.cpp`)**: Disabled GPU temp verify when `sharded_lm_head_ok_` is active on multi-GPU V100; replaced shared `last_h_t_dev_` with per-slot `slot_last_h_t_dev_[slot]`; clamped DFly `want_k` to `hard_max_draft`, `max_tokens_rem - 1`, and `max_context - start_pos - 1`.
- **DS4.1 Loaders (`src/ds41/vxds_format.cpp`)**: Guarded all `.vxds`, `.gguf`, and `.safetensors` offset/size/shape calculations with `u64_add_in_bounds` and `u64_mul_checked`.
- **Dense/VLM (`src/dense/`)**: Fixed `Tokenizer::encode()` `std::optional<bool> add_bos_override` so explicit `false` suppresses `<bos>`; fixed `PipelineEngineBackend::extract_embedding()` `max_batch`/`max_context` chunking and `ensure_capacity()` error checks; replaced all unguarded `.value()` calls in `fitq_dense_model.cpp` with null-safe JSON helpers; ported Gemma 4 bidirectional vision attention (`d_vision_block_id`) and vision-span chunk alignment into GGUF TP=2/4 (`tp2_engine.cu`).

---

## 3. Targeted Hardening & Packaging Fixes (P2 — 19 Fixed)

- Fixed `MoeStage::before_launch` vs `pre_loop` `Scheduler::rb_` data race (`PreJob::baked_rb`), `vx stage-plan` `--ple-map`/`VX_PLE_RAM_GB`/`--kv-ram` conflict checks, CLI-over-Env precedence for `VX_PLE_DIRECT`/`--ple-ram-gb auto`/`--kv-ram-gb auto`, `PleTier::ht_find()` `-1` sentinel ordering & `MultiEngine::io_report()` shared PLE telemetry.
- Fixed `vx run` Dense auto-routing flag pre-scanner, `vx plan` `--devices`/`--kv-mode`/`--max-slots`, `POST /v1/models/swap` & `vx ctl swap` directory/bundle discovery & `--ctx auto`, `DenseBackend::lora_json()` & `--paged-kv-tokens`, Qwen4 XML `strict:true` tool `const` & raw fallback, `vx bench <dir>` bundle discovery, and remote `vx chat --url` penalty/reasoning-budget forwarding.
- Fixed Mistral 5 `run_trunk_chunk` null `d_emb` on non-entry `pp_multi` stages, HY4 `io_uring` `intra`-offset short-read check, `ModelFiles::open` direct `fitq_manifest.json` path support, and `--dsampler 0` wiring in Gemma 4 / Mistral 5 / DS4.1.
- Fixed `TuringXceed-Dense` `arch-matrix` Turing `sm_75` reporting, `scripts/export_fork.py` MoE `docs/CLI_AND_ENV.md` + `docs/RELEASE_NOTES_v*.md` + 48 fork README version sync, `scripts/install.ps1` User-Agent (`1.2.4`), Linux CUDA release `-DCMAKE_SHARED_LINKER_FLAGS="-static-libstdc++ -static-libgcc"` + `lib*.so` portability checks, and Dense `vision::decode_image_bytes()` `stbi_info_from_memory()` decompression-bomb dimension/pixel cap.

---

## 4. Verified Build & Regression Gate Matrix

| Verification Target | Hardware / Toolchain | Verified Result |
| :--- | :--- | :--- |
| **Linux GCC 13 Host (`-DVX_CUDA=OFF -DVX_WERROR=ON`)** | `epyc-server` GCC 13 | `0` warnings, **CTest `41/41` PASS**, `vx-realworld-hardening-fixture` Suite #1–#13 (**`209/209`** checks) PASS, `test_export_fork.py` **`12/12` forks PASS** |
| **Windows MSVC 19.44 Host (`-DVX_CUDA=OFF -DVX_WERROR=ON`)** | Windows x64 MSVC 19.44 `/W4 /WX` | `0` warnings, `vx-realworld-hardening-fixture` (**`209/209`**), `vx-plan-fixture`, `vx-close-fixture` (`1,803/1,803`), `vx-serve-protocol-fixture`, `axd-host-tests` PASS |
| **Volta CUDA 12.9 (`-DVX_CUDA=ON -DVX_WERROR=ON -DCMAKE_CUDA_ARCHITECTURES=70`)** | `epyc-server` CUDA 12.9 | Clean build (`0` warnings), `vx` + `vx-realworld-hardening-fixture` (**`209/209`**) PASS |
| **12-Fork Version Alignment** | `scripts/export_fork.py` + `tests/test_export_fork.py` | Synchronized `1.2.4` across `CMakeLists.txt`, `src/core/version.h`, `scripts/{vx_pull,export_fork}.py`, `scripts/install.ps1`, `docker-ghcr.yml`, all 12 `fork/profiles/*.cmake` |
