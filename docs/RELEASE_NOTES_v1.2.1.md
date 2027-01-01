# CUDAXceed v1.2.1 Release Notes — End-to-End Real-World Hardening (Serving/API, Multi-Slot & Multi-GPU, Offload/Dispatch/SpecDec) & Permanent CI Regression Gates

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.1.ko.md">한국어</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.1.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.1.ja.md">日本語</a>
</p>

**CUDAXceed v1.2.1** is a comprehensive real-world reliability and hardening patch release. Following a 4-domain forensic audit of production failure modes across serving/API/CLI, multi-slot/multi-GPU caching, offload/quantization dispatch, and CI blind spots, this release resolves **12 P0 and 17 P1 real-world bugs** plus **7 Codex merge-gate P1 findings**, and establishes **permanent structural anti-regression gates** across CTest, UBSan, E2E wire/resilience CI, and live GPU `kcheck`.

---

## 1. Release Highlights

### 1.1 Serving, Wire Protocol, Tokenizer & CLI Hardening

- **Dense `<tool_call>` Special-Token Preservation (`src/dense/server/openai_server.{h,cpp}`)**: Updated `TagOutputStreamParser::push_token()` so single-token special `<tool_call>`/`</tool_call>` delimiters are routed into structured `tool_calls` instead of being stripped by `skip_special=true` and leaked as raw JSON into `content`.
- **UTF-8 Validation in `vx::json_escape()` (`src/core/json.cpp`)**: Validated all multi-byte UTF-8 sequences and replaced ill-formed partial byte tokens with `U+FFFD` so `logprobs: true` responses on Korean/CJK/emoji byte-level BPE tokens always emit valid UTF-8 JSON.
- **Dense Streaming Logprobs & Error Framing (`src/dense/server/openai_server.{h,cpp}`)**:
  - Exposed `TokenIdTracker` and `LogprobTrackerT` for lockstep tracking with `StopSequenceFilter`, synchronizing `delta_token_ids` and `logprobs` across multi-byte UTF-8 split tokens and emitting unrouted tail logprobs in final SSE chunks for both `/v1/completions` and `/v1/chat/completions`.
  - Emitted structured SSE error frames, `[DONE]`, and chunked terminators (`0\r\n\r\n`) on mid-stream scheduler/CUDA failures instead of abruptly closing the socket.
- **Unified `serve::Tokenizer` Pre-Tokenizers & HF `tokenizer.json` Hardening (`src/serve/tokenizer.cpp`)**:
  - Routed `qwen3`/`qwen2`/`deepseek-r1-qwen` to `PreKind::Qwen35`, `llama-bpe`/`llama3`/`smaug-bpe` to `PreKind::LlamaBpe` (`\p{N}{1,3}`), `deepseek-v3` to the 3-stage isolated `PreKind::HyV4` splitter, and added native OpenAI `PreKind::Gpt2` (`split_gpt2`, unbounded `\p{N}+` + optional leading space). Unimplemented pre-tokenizers fail closed instead of silently mis-tokenizing.
  - Handled duplicate empty `""` padding tokens, missing/dangling merge rules, and HF `tokenizer.json` gap IDs (`<SPECIAL_N>`).
- **Stream Cancellation, CLI Precedence & Backend Parity (`src/serve/{anthropic,ollama,http_server,openai,cli,gpu_backend,dense_backend}.cpp`, `src/dense/cli/axd_main.cpp`, `src/dense/plan/dense_planner.h`, `src/hy4/hy4_backend.cpp`, `src/gpu/qwen4_fitq2_engine.cu`)**:
  - Emitted explicit cancellation error events on Anthropic `/v1/messages` and Ollama `/api/*` streams instead of fake `end_turn` or truncated NDJSON; added `hy4` `<tool_calls:opensource>` partial-tag holdback in `openai.cpp`.
  - Fixed CLI-over-env precedence (`AXD_EXACT_FP32`, `AXD_NO_RELAX`, `VX_COMMIT_SYNC`), wired `vx dense run --prefill-chunk`, unified `cmd_bench_serve` boolean options onto `parse_dense_bool_arg()` for `=false` overrides, added `--parallel split` alias to `parse_parallel_pref()`, split multi-track `--track-opt "s5:...|s3:..."` on `|`, preserved `drafter-auto=1` on `--models-dir` catalog `/v1/models/swap`, and applied Dense exact FP16 KV policy after `VX_KV_DTYPE` resolution.
  - Fixed `Hy4ServeBackend` (`"stages"`, UUID/PCI device resolution, `--draft auto`, `--chunk`/`--mode`, `RequestError` isolation preventing permanent 503) and `Qwen4Fitq2ServeBackend` (`cudaSetDevice` on `open_slot()`/`forward_tokens()`, fail-closed `RequestError` on empty grammar distribution, `"slots"`/`"max-slots"`, UUID/PCI device resolution).

### 1.2 Multi-Slot, Multi-GPU, Prefix Cache & Hopper Hardening

- **DS4.1 Shared GPU KV Slab Ownership & Multimodal Serving (`src/ds41/{ds41_engine.h,ds41_engine.cu,ds41_fitq2_engine.cu}`, `src/serve/{backend.h,sched.h,sched.cpp,openai.cpp,ds41_backend.cpp}`)**:
  - Guarded `clear_preserving_gpu_slabs()` and `ensure_ds41_gpu_kv_slab()` with `use_count() == 1` so shared snapshot slabs are detached rather than zeroed in place.
  - Added `cudaSetDevice(cfg.device)` at `Ds41Fitq2Engine` `step_one_token()`/`forward_tokens()` entry for `--device >= 1`.
  - Wired DS4.1 `--vision` requests through `openai.cpp`/`sched.cpp` (`prepare_multimodal_prompt`, `chunk_start_pos`, `vision_key`) and completed `Ds41Backend::prefix_compat_hash()`.
- **Dense Paged-KV SWA Reuse, `truncate_slot_kv()` Sync & GPU COW (`src/dense/engine/{paged_kv.h,hybrid_engine.{h,cu},fitq1_engine_backend.cu,fitq1_tp2_backend.cu}`)**:
  - Changed SWA block trimming to `max_swa_win` (preventing premature truncation on mixed-window layers), preserved SWA suffix radix reuse, synchronized `truncate_slot_kv()` with `PagedKvManager`, added `prepare_write_range()` GPU D2D COW cloning before writing into shared/sealed blocks, combined `paged_glob`/`paged_swa` stats conservatively for HTTP 503 admission control, and simplified slot-indexed prefill tap delegation via direct `HybridDenseEngine::raw_backend()`.
- **TP Vocab Alignment, Hopper Split-KV Pool & Multi-Slot SpecDec (`src/dense/engine/tp2_engine.cu`, `src/arch/hopper/hopper_kernels.cu`, `src/dense/kern/gpu_dense_ops.cuh`, `src/dense/spec/{dflash_drafter.cu,batch_scheduler.cpp}`, `src/spec/dflash2_cuda.cu`, `src/serve/sched.cpp`)**:
  - Aligned TP2/TP4 `vocab_shard` boundaries to 64 tokens so 64-bit GPU grammar bitmasks never shift across shard boundaries.
  - Replaced Hopper `sm_90a` static Split-KV scratch with a bounded per-device, per-stream pool preallocated outside CUDA Graph capture and aligned graph keys with `hopper_compute_paged_decode_gqa_splits()`.
  - Fixed `DFlashDrafter::propose_chained_continuation()` state parity (`slot_max_written_end[0]`, shared activation state, `adapair_s8`, effective SWA window), slot-indexed `on_slot_prefill_tap_chunk(slot_id, ...)`, `DFlash2` single-slot rewind (`kv_ring_covers` + `ctx_len`), and `Scheduler::deliver()` speculative `think_cap`/early-stop KV contamination guards.

### 1.3 Offload, Quantization Dispatch (`0..127`) & WDDM Memory Hardening

- **128-Bit `GgmlTypeBitset` & Anti-Aliasing (`src/kern/type_bitset.h`, `src/kern/hc3_expert_impl.cuh`, `src/gpu/engine_hc3_expert.cu`, `src/offload/{cpu_lane.h,cpu_lane.cpp,moe_stage_window.cuh,sched.cpp}`)**:
  - Replaced 64-bit type masks and `[64]` telemetry arrays with bounds-checked `0..127` `GgmlTypeBitset` and `CpuLaneStats::kMaxTypes = 128`, eliminating undefined shift behavior and `VXQ`/`VTQ` mod-64 aliasing (`VXQ_T3(85)` vs `IQ3_S(21)`). Added Volta VTQ support to `launch_gu_to_hbuf`.
- **Zero-Silent-Loss Defaults & RAM/WDDM Guards (`src/offload/{s3_registry.cpp,engine_track.cuh,moe_stage_host.cuh}`, `src/gpu/engine_impl.cuh`, `src/spec/{spec_engine.h,spec_env_config.cuh}`, `src/gemma4/*`, `src/mistral5/*`, `cmake/arch_pack.cmake`, `scripts/export_fork.py`, `src/kern/registry.h`)**:
  - Demoted `s3_q2_live_r7` and `moe_cpu_act` to `OptIn` (bundled in `--mode fast`), fixed `out.fitq` gating and deferred `[ROOFLINE-EST]` after `e.pick`.
  - Fixed `dmtp_diet` auto-residency hint propagation (`mtp_resident_auto_hint`), fixed circular `eff_pool` RAM check in `spec_env_config.cuh`, fixed inverted `usable_mm_b` guard under extreme RAM pressure in `moe_stage_host.cuh`, applied Windows WDDM usable-VRAM caps and `--ctx auto` in Gemma 4 and Mistral 5, fixed `CardMatch::matches()` `cc_minor` check, added `CX_ARCH_HAS_SM80_PLUS` across `cmake/arch_pack.cmake` and `scripts/export_fork.py`, and clamped Turing `sm_75` `persistent_min_ctas_per_sm()` in `src/dense/kern/gpu_persistent_decode.cuh` to `<= 4` CTAs/SM (`1024` threads/SM) so Linux 7-arch `-DVX_WERROR=ON` `ptxas` compiles cleanly.

### 1.4 Permanent Anti-Regression CI & GPU Gates (Wave 3)

- Added **`tests/realworld_hardening_fixture.cpp`** (`144/144` checks across 9 suites covering UTF-8 `json_escape`, Dense `<tool_call>` isolation, golden pre-tokenizer token IDs, `--mode default` `Lossy::DefaultOn` allowlist gate, `GgmlTypeBitset` 0..127, `Ds41GpuKvSlab`, `PagedKvManager` SWA/truncate/COW, `CardMatch`/`CpuLaneStats`, UTF-8 streaming logprob parity, and `--parallel split`).
- Wired **`tests/e2e_realworld/run_ci_mock.sh`** (39 real TCP/HTTP/SSE/Anthropic/Ollama/Router wire tests) into `.github/workflows/ci.yml` and **`tests/test_staged_converters.py`** into `CMakeLists.txt`.
- Added **`VX_REQUIRE_GPU=1`** non-silent skip guards to `plan_fixture.cpp`, `silicon_atlas_policy_fixture.cpp`, and `green_ctx_fixture.cu`, and added 1-GPU `slot=1` + `truncate_slot_kv(1, 20)` + GPU COW + `release_slot_kv()` verification to `src/dense/cli/axd_kcheck.cu`.

---

## 2. Verified Build, Audit & Codex Merge-Gate Matrix

| Verification Target | Hardware / Toolchain | Verified Result |
| :--- | :--- | :--- |
| **Codex Merge-Gate Review (`gpt-6.3-astra`, read-only)** | Bounded 2 rounds (`R1 max` → `R2 high` scope-locked `resume`) | **`# READY TO MERGE`** — **`P0=0 · P1=0`** (all 7 R1 P1s resolved in `75e1d9f`, `HybridDenseEngine` P2 simplified, independent `vx.exe` CLI parser 8/8 verified) |
| **Linux GCC 13 Host (`-DVX_CUDA=OFF -DVX_WERROR=ON`)** | `epyc-server` GCC 13 | `177/177` targets (`0` warnings), **CTest `41/41` PASS**, `vx sim` `0` violations, `vx-realworld-hardening-fixture` **`144/144` PASS**, `vx-export-fork-selftest` **`12/12` forks PASS** |
| **UBSan (`-fsanitize=undefined -fno-sanitize-recover=all`)** | `epyc-server` GCC 13 | `vx-realworld-hardening-fixture` **`144/144` PASS, `0` UB** |
| **E2E Real-World Lane A (`tests/e2e_realworld/run_ci_mock.sh`)** | `epyc-server` | **`39 passed, 0 failed`** (`43.10s`) |
| **Linux CUDA 12.9 (`70-real;90a-real` + `75-real`, `-DVX_WERROR=ON`)** | `epyc-server` GCC 13 + CUDA 12.9 + V100 `sm_70` | `263/263` targets (`0` warnings) + `sm_75` `hybrid_engine.cu`/`axd_kcheck.cu` `ptxas --warning-as-error` PASS (`0` errors/warnings), `ldd` zero static `libcuda.so`/`libcublas`, `vx-kernel-stack-ratchet` PASS, `vx-audit-ptxas-spills` PASS (`0 B`), V100 `vx-realworld-hardening-fixture` **`144/144`**, V100 `vx dense kcheck` **`0 failure(s)`** |
| **Windows MSVC `/W4 /WX` + CUDA 12.9 (`sm_86`)** | VS 2022 BuildTools + RTX 3060 12GB | `0` errors, `dumpbin /IMPORTS vx.exe` zero static `nvcuda`/`cublas`, `vx-realworld-hardening-fixture` **`144/144`**, `vx-serve-protocol-fixture` **`3,517`**, `axd-host-tests` **`0 failures`**, `vx-plan-fixture` **PASS 32**, `vx-green-ctx-fixture` **PASS (`224.1×` p50 / `171.0×` p95)**, `vx dense kcheck` **`0 failure(s)`** |

---

## 3. Clean-Room & License Notice

All changes in `v1.2.1` (including `src/kern/type_bitset.h`, `split_gpt2`, `LogprobTrackerT`, and `tests/realworld_hardening_fixture.cpp`) are original implementations; zero third-party source code was copied. Upstream licenses and attributions remain intact in [LICENSE](../LICENSE) and [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
