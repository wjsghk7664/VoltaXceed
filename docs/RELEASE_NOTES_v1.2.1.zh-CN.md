# CUDAXceed v1.2.1 发布说明 — 端到端真实场景加固（服务/API、多槽位/多卡、卸载/分发/投机解码）与永久 CI 防回归门禁

<p align="center">
  <a href="RELEASE_NOTES_v1.2.1.md">English</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.1.ko.md">한국어</a> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.1.ja.md">日本語</a>
</p>

**CUDAXceed v1.2.1** 是一次全面的真实场景稳定性与加固补丁发布。围绕服务/API/CLI、多槽位与多卡缓存、卸载/量化分发及 CI 盲区四大领域开展源码级排查后，本版本共修复 **12 项 P0 与 17 项 P1 真实场景缺陷**及 **7 项 Codex 合并门禁 P1 发现**，并在 CTest、UBSan、E2E 协议 CI 与实机 GPU `kcheck` 中建立**永久结构性防回归门禁**。

---

## 1. 发布亮点

### 1.1 服务、线协议、分词器与 CLI 加固

- **Dense `<tool_call>` 特殊词元保留（`src/dense/server/openai_server.{h,cpp}`）**：改进 `TagOutputStreamParser::push_token()`，使单词元特殊分隔符 `<tool_call>`/`</tool_call>` 正确路由至结构化 `tool_calls`，不再被 `skip_special=true` 丢弃并把原始 JSON 泄露到 `content`。
- **`vx::json_escape()` UTF-8 合法性校验（`src/core/json.cpp`）**：校验所有多字节 UTF-8 序列并将不完整字节词元替换为 `U+FFFD`，确保中文/韩文/Emoji 字节级 BPE 词元开启 `logprobs: true` 时始终输出合法 UTF-8 JSON。
- **Dense 流式对数概率一致性与错误帧处理（`src/dense/server/openai_server.{h,cpp}`）**：
  - 将 `TokenIdTracker` 与 `LogprobTrackerT` 与 `StopSequenceFilter` 联动，在多字节 UTF-8 拆分词元下保持 `delta_token_ids` 与 `logprobs` 同拍确认与发送，并在 `/v1/completions` 和 `/v1/chat/completions` 的最终 SSE 帧中输出尾部剩余对数概率。
  - 流式生成中途发生调度器/CUDA 错误时不再直接断开连接，而是规范发送 SSE 错误帧、`[DONE]` 与 chunked 结束符（`0\r\n\r\n`）。
- **统一 `serve::Tokenizer` 预分词规则与 HF `tokenizer.json` 加固（`src/serve/tokenizer.cpp`）**：
  - 将 `qwen3`/`qwen2`/`deepseek-r1-qwen` 映射至 `PreKind::Qwen35`，`llama-bpe`/`llama3`/`smaug-bpe` 映射至 `PreKind::LlamaBpe`（`\p{N}{1,3}`），`deepseek-v3` 映射至三阶段隔离规则 `PreKind::HyV4`，并新增 OpenAI 原始规则 `PreKind::Gpt2`（`split_gpt2`，连续 `\p{N}+` 与可选前导空格）。未实现的预分词类型采用显式拒绝（fail-closed）以防静默误分词。
  - 安全处理重复空字符串 `""` 填充词元、缺失/悬空 merge 规则以及 HF `tokenizer.json` 空洞 ID（`<SPECIAL_N>`）。
- **流取消、CLI 优先级与后端一致性（`src/serve/{anthropic,ollama,http_server,openai,cli,gpu_backend,dense_backend}.cpp`、`src/dense/cli/axd_main.cpp`、`src/dense/plan/dense_planner.h`、`src/hy4/hy4_backend.cpp`、`src/gpu/qwen4_fitq2_engine.cu`）**：
  - 被取消的流在 Anthropic `/v1/messages` 与 Ollama `/api/*` 中返回显式错误帧而非伪造 `end_turn` 或截断 NDJSON；在 `openai.cpp` 中增加 `hy4` `<tool_calls:opensource>` 拆分标签暂存。
  - 修正 CLI 高于环境变量的优先级（`AXD_EXACT_FP32`、`AXD_NO_RELAX`、`VX_COMMIT_SYNC`），接通 `vx dense run --prefill-chunk`，将 `cmd_bench_serve` 全部布尔参数统一至 `parse_dense_bool_arg()`（支持 `=false`），在 `parse_parallel_pref()` 中新增 `--parallel split` 别名，支持多轨道 `--track-opt "s5:...|s3:..."` 按 `|` 拆分，在 `--models-dir` 目录热切换 `/v1/models/swap` 时保留 `drafter-auto=1`，并在 `VX_KV_DTYPE` 解析之后最终强制执行 Dense exact FP16 KV 策略。
  - 修复 `Hy4ServeBackend`（`"stages"`、UUID/PCI 设备解析、`--draft auto`、`--chunk`/`--mode`、`RequestError` 隔离防止永久 503）及 `Qwen4Fitq2ServeBackend`（`open_slot()`/`forward_tokens()` 入口调用 `cudaSetDevice`、语法掩码空分布 fail-closed `RequestError`、`"slots"`/`"max-slots"`、UUID/PCI 设备解析）。

### 1.2 多槽位、多卡、前缀缓存与 Hopper 加固

- **DS4.1 共享 GPU KV Slab 所有权保护与多模态服务（`src/ds41/{ds41_engine.h,ds41_engine.cu,ds41_fitq2_engine.cu}`、`src/serve/{backend.h,sched.h,sched.cpp,openai.cpp,ds41_backend.cpp}`）**：
  - 在 `clear_preserving_gpu_slabs()` 与 `ensure_ds41_gpu_kv_slab()` 中增加 `use_count() == 1` 保护，共享快照 slab 时执行分离而非原地清零。
  - 在 `Ds41Fitq2Engine` `step_one_token()`/`forward_tokens()` 入口补充 `cudaSetDevice(cfg.device)` 以支持 `--device >= 1`。
  - 通过 `openai.cpp`/`sched.cpp` 完整打通 DS4.1 `--vision` 请求（`prepare_multimodal_prompt`、`chunk_start_pos`、`vision_key`）并补全 `Ds41Backend::prefix_compat_hash()`。
- **Dense Paged-KV SWA 复用、`truncate_slot_kv()` 同步与 GPU COW（`src/dense/engine/{paged_kv.h,hybrid_engine.{h,cu},fitq1_engine_backend.cu,fitq1_tp2_backend.cu}`）**：
  - 将 SWA 块裁剪基准修正为 `max_swa_win`（防止混合窗口层提前截断），保留 SWA 后缀基数前缀复用，使 `truncate_slot_kv()` 与 `PagedKvManager` 同步，在写入共享/已封存块前通过 `prepare_write_range()` 执行 GPU D2D COW 克隆，保守合并 `paged_glob`/`paged_swa` 统计用于 HTTP 503 准入控制，并通过 `HybridDenseEngine::raw_backend()` 直接委托简化按槽位 prefill tap 路由。
- **TP 词表对齐、Hopper Split-KV 缓冲池与多槽位投机解码（`src/dense/engine/tp2_engine.cu`、`src/arch/hopper/hopper_kernels.cu`、`src/dense/kern/gpu_dense_ops.cuh`、`src/dense/spec/{dflash_drafter.cu,batch_scheduler.cpp}`、`src/spec/dflash2_cuda.cu`、`src/serve/sched.cpp`）**：
  - 将 TP2/TP4 `vocab_shard` 边界按 64 词元对齐，避免 64 位 GPU 语法位掩码跨分片错位。
  - 将 Hopper `sm_90a` 静态 Split-KV 暂存区替换为按设备/按流的有界池（CUDA Graph 捕获外预分配并在析构时释放），并使图键与 `hopper_compute_paged_decode_gqa_splits()` 对齐。
  - 修复 `DFlashDrafter::propose_chained_continuation()` 状态一致性（`slot_max_written_end[0]`、共享激活状态、`adapair_s8`、有效 SWA 窗口）、按槽位 `on_slot_prefill_tap_chunk(slot_id, ...)`、`DFlash2` 单槽回退（`kv_ring_covers` + `ctx_len`）以及 `Scheduler::deliver()` 投机早停/`think_cap` KV 污染防护。

### 1.3 卸载、量化分发（`0..127`）与 WDDM 内存加固

- **128 位 `GgmlTypeBitset` 与反别名冲突（`src/kern/type_bitset.h`、`src/kern/hc3_expert_impl.cuh`、`src/gpu/engine_hc3_expert.cu`、`src/offload/{cpu_lane.h,cpu_lane.cpp,moe_stage_window.cuh,sched.cpp}`）**：
  - 用带边界检查的 `0..127` `GgmlTypeBitset` 与 `CpuLaneStats::kMaxTypes = 128` 全面替换 64 位掩码和 `[64]` 遥测数组，消除未定义移位及 `VXQ`/`VTQ` 模 64 冲突（`VXQ_T3(85)` 与 `IQ3_S(21)`），并在 `launch_gu_to_hbuf` 中补充 Volta VTQ 支持。
- **默认零静默有损策略与 RAM/WDDM 防护（`src/offload/{s3_registry.cpp,engine_track.cuh,moe_stage_host.cuh}`、`src/gpu/engine_impl.cuh`、`src/spec/{spec_engine.h,spec_env_config.cuh}`、`src/gemma4/*`、`src/mistral5/*`、`cmake/arch_pack.cmake`、`scripts/export_fork.py`、`src/kern/registry.h`）**：
  - 将 `s3_q2_live_r7` 与 `moe_cpu_act` 下调为 `OptIn`（打包进 `--mode fast`），修正 `out.fitq` 门控并将 `[ROOFLINE-EST]` 推迟至 `e.pick` 之后。
  - 修复 `dmtp_diet` 自动常驻提示传递（`mtp_resident_auto_hint`）、`spec_env_config.cuh` 中循环 `eff_pool` RAM 检查、`moe_stage_host.cuh` 在极端 RAM 压力下反向关闭 `mmap` 的缺陷，为 Gemma 4 与 Mistral 5 统一应用 Windows WDDM 可用显存上限及 `--ctx auto`，修复 `CardMatch::matches()` 的 `cc_minor` 检查，在 `cmake/arch_pack.cmake` 与 `scripts/export_fork.py` 中统一引入 `CX_ARCH_HAS_SM80_PLUS`，并在 `src/dense/kern/gpu_persistent_decode.cuh` 中将 Turing `sm_75` `persistent_min_ctas_per_sm()` 限制在 `<= 4` CTAs/SM（`1024` 线程/SM）以确保 Linux 7 架构 `-DVX_WERROR=ON` `ptxas` 零错误通过。

### 1.4 永久防回归 CI 与 GPU 门禁（Wave 3）

- 新增 **`tests/realworld_hardening_fixture.cpp`** 并注册至 CTest（9 组共 `144/144` 项校验：UTF-8 `json_escape`、Dense `<tool_call>` 隔离、基准预分词词元 ID、`--mode default` `Lossy::DefaultOn` 白名单、`GgmlTypeBitset` 0..127、`Ds41GpuKvSlab`、`PagedKvManager` SWA/truncate/COW、`CardMatch`/`CpuLaneStats`、UTF-8 流式 logprob 一致性与 `--parallel split`）。
- 将 **`tests/e2e_realworld/run_ci_mock.sh`**（39 项真实 TCP/HTTP/SSE/Anthropic/Ollama/Router 测试）接入 `.github/workflows/ci.yml`，并将 **`tests/test_staged_converters.py`** 注册至 `CMakeLists.txt`。
- 为 `plan_fixture.cpp`、`silicon_atlas_policy_fixture.cpp`、`green_ctx_fixture.cu` 添加 **`VX_REQUIRE_GPU=1`** 禁止静默跳过保护，并在 `src/dense/cli/axd_kcheck.cu` 中新增单卡 `slot=1` + `truncate_slot_kv(1, 20)` + GPU COW + `release_slot_kv()` 验证。

---

## 2. 构建、审计与 Codex 合并门禁验证矩阵

| 验证项目 | 硬件 / 工具链 | 验证结果 |
| :--- | :--- | :--- |
| **Codex 合并门禁审查（`gpt-6.3-astra`，只读）** | 2 轮收敛（`R1 max` → `R2 high` 范围锁定 `resume`） | **`# READY TO MERGE`** — **`P0=0 · P1=0`**（`75e1d9f` 全部解决 R1 7 项 P1，简化 `HybridDenseEngine` P2，独立验证 `vx.exe` CLI 解析 8/8） |
| **Linux GCC 13 Host（`-DVX_CUDA=OFF -DVX_WERROR=ON`）** | `epyc-server` GCC 13 | `177/177` 目标（`0` 警告），**CTest `41/41` PASS**，`vx sim` `0` 违规，`vx-realworld-hardening-fixture` **`144/144` PASS**，`vx-export-fork-selftest` **`12/12` 分支 PASS** |
| **UBSan（`-fsanitize=undefined -fno-sanitize-recover=all`）** | `epyc-server` GCC 13 | `vx-realworld-hardening-fixture` **`144/144` PASS，`0` UB** |
| **E2E Real-World Lane A（`tests/e2e_realworld/run_ci_mock.sh`）** | `epyc-server` | **`39 passed, 0 failed`**（`43.10s`） |
| **Linux CUDA 12.9（`70-real;90a-real` + `75-real`，`-DVX_WERROR=ON`）** | `epyc-server` GCC 13 + CUDA 12.9 + V100 `sm_70` | `263/263` 目标（`0` 警告）+ `sm_75` `hybrid_engine.cu`/`axd_kcheck.cu` `ptxas --warning-as-error` PASS（`0` 错误/警告），`ldd` 零静态 `libcuda.so`/`libcublas`，`vx-kernel-stack-ratchet` PASS，`vx-audit-ptxas-spills` PASS（`0 B`），V100 `vx-realworld-hardening-fixture` **`144/144`**，V100 `vx dense kcheck` **`0 failure(s)`** |
| **Windows MSVC `/W4 /WX` + CUDA 12.9（`sm_86`）** | VS 2022 BuildTools + RTX 3060 12GB | `0` 错误，`dumpbin /IMPORTS vx.exe` 零静态 `nvcuda`/`cublas`，`vx-realworld-hardening-fixture` **`144/144`**，`vx-serve-protocol-fixture` **`3,517`**，`axd-host-tests` **`0 failures`**，`vx-plan-fixture` **PASS 32**，`vx-green-ctx-fixture` **PASS（`p50 224.1×` / `p95 171.0×`）**，`vx dense kcheck` **`0 failure(s)`** |

---

## 3. 纯净室与许可证声明

`v1.2.1` 中的全部改动（含 `src/kern/type_bitset.h`、`split_gpt2`、`LogprobTrackerT` 与 `tests/realworld_hardening_fixture.cpp`）均为原创实现，未复制任何第三方源代码。上游许可证与第三方归属声明完整保留于 [LICENSE](../LICENSE) 与 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)。
