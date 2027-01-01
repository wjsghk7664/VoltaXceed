# CUDAXceed v1.2.4 发布说明 — 五大领域 51 项实测验证缺陷全面加固（P0 6 · P1 26 · P2 19）

<p align="center">
  <a href="RELEASE_NOTES_v1.2.4.md">English</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.4.ko.md">한국어</a> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.4.ja.md">日本語</a>
</p>

**CUDAXceed v1.2.4** 是一次全面稳定性与正确性加固版本，一次性修复了针对 `v1.2.3` 的五大领域代码级审计中源码交叉验证的 **51 项真实场景缺陷（P0 6 项 · P1 26 项 · P2 19 项）**，覆盖核心 GPU/预填充/PLE/KV-RAM、服务/HTTP/CLI、DeepSeek 4.1、Gemma 4、Mistral 5、HY4、Dense/VLM 以及全部 12 个导出架构分支。

---

## 1. 严重缺陷修复（P0 — 6 项）

1. **多卡 TP+EP `--mode exact`（`w.exp_tp`）预填充 GPU 越界与 FITQ 崩溃（`src/prefill/pf_engine.cuh`）**：
   - 在 Gate/Up、SiLU/prep、Down 与 `pf_kcheck` 全路径统一改用 `eff_ff = (w.exp_ff > 0) ? w.exp_ff : D.ff` 与 `ep_slice_lo(l)`/`ep_slice_hi(l)`，并在 `all_layers_fitq()` 增加 `!lw.exp_tp` 守卫，根除多卡 TP+EP `--mode exact` / `VX_TP_EXPERT_TP=1` 下的 `tp_world×` GPU 越界读写及 FITQ IMMA 工作区崩溃。
2. **DeepSeek 4.1 Serial-PP 分片 `lm_head`（`pp_sharded_head_`）GPU 越界（`src/ds41/ds41_engine.cu`）**：
   - 在 `forward_single_node()`（含 `try_gpu_verify_cb` 守卫）与 `run_super_chunk_prefill()` 补全 `run_pp_sharded_lm_head_eval()` 分支，防止对分片 `term.d_lm_head`/`term.d_logits` 执行全词表越界读写。
3. **DeepSeek 4.1 FITQ 2.0 `k_ds41f2_mhc_pre` 多块全局内存数据竞争（`src/ds41/ds41_fitq2_engine.cu`）**：
   - 将 20 轮 4×4 Sinkhorn 归一化移至线程局部寄存器计算，仅在 `blockIdx.x == 0 && threadIdx.x == 0` 写入全局 `post_out`/`comb_out`。
4. **DeepSeek 4.1 FITQ 2.0 `k_ds41f2_mhc_pre` 缺失 `rsqrt(mean(h^2)+eps)` 归一化（`src/ds41/ds41_fitq2_engine.cu`）**：
   - 新增单 CTA `k_ds41f2_mhc_rsqrt` 计算 `4 * dim` 全量 `rsqrt`，按标准 `ds41_kernels.cu` 应用 `hc_mix[i] * rsqrt_val * sc + hc_base[i]`。
5. **Dense `JsonSchemaGrammar::allowed_bitset()` 堆释放后使用（UAF）（`src/dense/spec/json_grammar.{h,cpp}`、`speculative.cpp`、`batch_scheduler.cpp`）**：
   - 将 `mask_cache_` 改为 `std::shared_ptr<const std::vector<uint64_t>>` 并提供 `allowed_bitset_shared()`，确保多节点投机 GPU 验证在缓存达 4,096 项触发 `mask_cache_.clear()` 时仍持有有效位图所有权。
6. **Dense GGUF TP=2/4（`tp2_engine.cu`）多模态视觉 KV `mm_tag=0` 跨图覆盖（`src/dense/engine/tp2_engine.cu`）**：
   - 当 `slot_had_mm != 0` 时阻止 `commit_slot_kv_tokens()` 以 `mm_tag=0` 封存/去重 `<image_pad>` 块，并加固 SWA 与非 SWA VLM 的 `prepare_slot_prefix()`/`can_reuse_slot_kv_prefix()` 隔离。

---

## 2. 高影响缺陷修复（P1 — 26 项）

### 2.1 `v1.2.3` PLE、`KvTier::Ram`、多卡与核心预填充/解码
- **多槽 `vx serve` 固定 `--ctx` + `KvTier::Ram` 分配 0 内存页修复（`src/gpu/kv_page_pool.h`、`src/gpu/engine_impl.cuh`）**：新增纯数学规划函数 `plan_kv_ram_overflow()` 将 `usable_pages` 与多槽 `target_total_pages` 比较而非单槽 `D.max_pages`，恢复 `fit.slots * fit.vram_ctx >= ctx` 下的主机内存页分配并保持单槽不足 fail-closed。
- **Windows IOCP `PleTier` 短生命周期预填充线程永久 `-995`（`ERROR_OPERATION_ABORTED`）修复（`src/tier/ssd_io.{h,cpp}`、`src/tier/ple_tier.{h,cpp}`）**：在 Windows IOCP 下将后台 `wanted_`/`qbg_` `ReadFile` 提交限定于常驻 `PleTier::loop()` 线程，避免短命预填充线程退出触发 `IoCancelThreadIo()` 取消在途预取。
- **TP+EP rank 0 `mapped(auto)` + `--ple-lock` 对端传播（`src/gpu/engine.{h,api.cuh}`、`src/multi/multi_engine.cpp`）**：rank 0 选择内存映射后同步传播给其余 rank，防止 `mlock()` 降低 `MemAvailable` 后其余 rank 重复创建 `K-1` 个未共享 `PleTier`。
- **`vx-spec` 独立 `--kv-ram` 三态解析（`src/spec/vx_spec_main.cpp`）**：使用 `vx::cli::norm_tri_auto01` 与 `vx serve`/`vx run` 对齐。
- **默认 `--kv q4` 1-bit QJL 预填充 QSA 绕过修复（`src/prefill/pf_engine.cuh`）**：全部非 QJL 预填充分支增加 `!has_q4_qjl` 守卫，保证预填充与解码 QJL 残差校正一致。
- **Ampere+ 解码 LoRA 快速路径守卫（`src/gpu/engine_impl.cuh`）**：为 `step_moe_shared_combine()`（`ffn_down_shexp`）与 `hc_q4k_up_mix`（Q4_K `hc_*_up`）补齐 `lora_slot < 0`。
- **`--opt-in gdn-fp16` `tier::state_out`/`state_in` 同步（`src/tier/engine_track.cuh`）**：在状态快照保存/恢复前后同步 `P.gdn_state_f16 <-> P.gdn_state`。
- **`VX_PF_MOE_ZEROSYNC=0` 短提示词 FITQ 预填充崩溃（`src/prefill/host_plan.h`、`src/prefill/tpep_pf_ops.cu`）**：使 `fitq_imma_ws` 与 `pf_ampere_fitq_imma_env_enabled()` 联动 `VX_PF_MOE_ZEROSYNC != 0`。

### 2.2 服务 HTTP、安全、协议与 CLI
- **Chunked HTTP 远程图片 `size_t` 溢出 DoS 防护（`src/serve/remote_image.cpp`）**：在 `read_exact()`、chunked 解码与 EOF 读取全路径改用防溢出减法边界检查。
- **动态 `POST /v1/lora` 后热切换回滚永久 503 修复（`src/serve/cli.cpp`）**：切换失败回滚时直接从 `prev_lora` 重建 `rollback_args.opt["lora"]`。
- **`HttpServer::acquire_api_for_request` 未限深 JSON 解析防护（`src/serve/http_server.cpp`）**：单模型模式（`catalog.empty()`）完全跳过解析，路由模式启用 `check_json_nesting_depth()` + 有界 SAX `"model"` 提取。
- **DS4.1 与 HY4 CLI 参数补全（`src/serve/cli.cpp`、`src/cli/vx_main.cpp`、`src/hy4/hy4_backend.cpp`）**：注册 `--vision`、`--ced-min`、`--tail-skip`、`--tail-skip-renorm`、`--w2-q8`、`--engram`、`--no-engram`、`--dfly`、`--no-draft`、`--draft-depth`、`--gpus`、`--cpu-threads`、`--max-tokens`、`--n`，并在 HY4 `vx run` 遵循 `--raw` / `--no-think`。

### 2.3 Gemma 4、Mistral 5、HY4、加载器与 Dense/VLM
- **Gemma 4 MoE（`src/gemma4/gemma4_engine.cu`）**：为 GGUF MoE 多波次锁定元数据 H2D 增加事件同步，并在多卡视觉（`world > 1`）中按各 rank 自身设备与流记录/等待 `rc.h2d_img_done`。
- **Mistral 5 `vtq_mod`（`src/mistral5/vtq_mod/`）**：将 DSA `scores_stride`（`cfg.max_context`）与平铺 `kv_view.max_ctx` 解耦以消除 `d_idx_scores` GPU 越界；延后至 `ensure_kv_pages` 与 MTP 执行成功后再更新 `SlotMeta::mtp_draft_pos`/`mtp_kv_pos`；在 `allocate_all_ranks_kv_cache()` 落地 `--kv-ram-gb`/`VX_KV_RAM_GB` 上限。
- **HY4（`src/hy4/hy4_engine.{h,cu}`、`src/hy4/hy4_backend.cpp`）**：多卡 V100 `sharded_lm_head_ok_` 时禁用 GPU 温度验证；将全局 `last_h_t_dev_` 改为按槽位隔离的 `slot_last_h_t_dev_[slot]`；对 DFly `want_k` 施加 `hard_max_draft`、`max_tokens_rem - 1` 与 `max_context - start_pos - 1` 上限截断。
- **DS4.1 加载器（`src/ds41/vxds_format.cpp`）**：为 `.vxds`/`.gguf`/`.safetensors` 全部偏移、尺寸与张量维度计算接入 `u64_add_in_bounds` 与 `u64_mul_checked`。
- **Dense/VLM（`src/dense/`）**：将 `Tokenizer::encode()` 改为 `std::optional<bool> add_bos_override` 使显式 `false` 正确抑制 `<bos>`；修复 `PipelineEngineBackend::extract_embedding()` `max_batch`/`max_context` 与 `ensure_capacity()` 失败处理；将 `fitq_dense_model.cpp` 全部 `.value()` 替换为 null 安全 JSON 助手；向 GGUF TP=2/4（`tp2_engine.cu`）补全 Gemma 4 双向视觉注意力（`d_vision_block_id`）及视觉分块边界对齐。

---

## 3. 边界加固与分支打包修复（P2 — 19 项）

- 修复 `MoeStage::before_launch` 与 `pre_loop` `Scheduler::rb_` 数据竞争（`PreJob::baked_rb`）、`vx stage-plan` `--ple-map`/`VX_PLE_RAM_GB`/`--kv-ram` 冲突校验、`VX_PLE_DIRECT`/`--ple-ram-gb auto`/`--kv-ram-gb auto` CLI 优先于环境变量、`PleTier::ht_find()` `-1` 哨兵顺序与 `MultiEngine::io_report()` 共享 PLE 统计。
- 修复 `vx run` Dense 自动路由布尔/三态选项扫描、`vx plan` `--devices`/`--kv-mode`/`--max-slots`、`POST /v1/models/swap` 与 `vx ctl swap` 目录/组合发现与 `--ctx auto`、`DenseBackend::lora_json()` 与 `--paged-kv-tokens`、Qwen4 XML `strict:true` 工具 `const` 及原始文本回退、`vx bench <dir>` 组合发现、远程 `vx chat --url` 惩罚项与推理预算透传。
- 修复 Mistral 5 `run_trunk_chunk` 非入口 `pp_multi` 空 `d_emb` 守卫、HY4 `io_uring` `intra` 偏移短读判定、`ModelFiles::open` 直接传入 `fitq_manifest.json` 路径、Gemma 4/Mistral 5/DS4.1 `--dsampler 0` 生效。
- 修复 `TuringXceed-Dense` `arch-matrix` Turing `sm_75` 独立显示、`scripts/export_fork.py` MoE `docs/CLI_AND_ENV.md` + `docs/RELEASE_NOTES_v*.md` + 48 份分支 README 版本自动同步、`scripts/install.ps1` User-Agent（`1.2.4`）、Linux CUDA 发布 `-DCMAKE_SHARED_LINKER_FLAGS="-static-libstdc++ -static-libgcc"` 与 `lib*.so` 可移植性校验、Dense `vision::decode_image_bytes()` 解压炸弹分辨率/像素上限防护。

---

## 4. 构建与回归门禁验证矩阵

| 验证目标 | 硬件 / 工具链 | 验证结果 |
| :--- | :--- | :--- |
| **Linux GCC 13 Host（`-DVX_CUDA=OFF -DVX_WERROR=ON`）** | `epyc-server` GCC 13 | `0` 警告，**CTest `41/41` PASS**，`vx-realworld-hardening-fixture` 套件 #1–#13（**`209/209`** 项）PASS，`test_export_fork.py` **`12/12` 分支 PASS** |
| **Windows MSVC 19.44 Host（`-DVX_CUDA=OFF -DVX_WERROR=ON`）** | Windows x64 MSVC 19.44 `/W4 /WX` | `0` 警告，`vx-realworld-hardening-fixture`（**`209/209`**）、`vx-plan-fixture`、`vx-close-fixture`（`1,803/1,803`）、`vx-serve-protocol-fixture`、`axd-host-tests` PASS |
| **Volta CUDA 12.9（`-DVX_CUDA=ON -DVX_WERROR=ON -DCMAKE_CUDA_ARCHITECTURES=70`）** | `epyc-server` CUDA 12.9 | 零警告编译，`vx` + `vx-realworld-hardening-fixture`（**`209/209`**）PASS |
| **12 分支版本对齐** | `scripts/export_fork.py` + `tests/test_export_fork.py` | 同步 `1.2.4` 至 `CMakeLists.txt`、`src/core/version.h`、`scripts/{vx_pull,export_fork}.py`、`scripts/install.ps1`、`docker-ghcr.yml` 及全部 12 个 `fork/profiles/*.cmake` |
