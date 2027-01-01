# CUDAXceed v1.1.2 发布说明 — Hopper `sm_90a` `Qwen3-8B-Q8_0` 物理屋顶线饱和（PR `#34`）、FITQ 2.0 `plain8` Tensor Core 预填充（`#28`）、Paged KV 准入控制与 6 分片 CI 防 OOM 加固

<p align="center">
  <a href="RELEASE_NOTES_v1.1.2.md">English</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.1.2.ko.md">한국어</a> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.1.2.ja.md">日本語</a>
</p>

**CUDAXceed v1.1.2** 正式汇入 **Hopper `sm_90a` `Qwen3-8B-Q8_0` 物理屋顶线饱和优化**（PR `#34`），通过零额外显存的条带解包 FP16 cuBLAS Tensor Core 路径解决 `#28` 反馈的 **FITQ 2.0 `plain8` 预填充 ALU `dp4a` 瓶颈**，加固高并发长上下文突发下的 **Dense 连续批处理与 `OpenAIServer`** 可靠性，并防止 7 架构 CUDA 12.9 发布/容器构建在 16 GB GitHub Runner 上触发 `exit 137` OOM。

---

## 1. 核心变更

### 1.1 Hopper `sm_90a` `Qwen3-8B-Q8_0` 物理屋顶线饱和（`1× H100 80GB SXM5`，PR `#34`）

- **原生 Hopper `sm_90a` 内核（`0 B` 溢出，`kcheck 0 failure(s)`）**：
  - 集成 Q8S 打包 Hopper WGMMA（`hopper_q8s_sm90.cuh`）、Warp 特化 FA3 `D=128`（`WS3`，`583.9 TFLOPS = 91.7%` 重叠上限）及 `gemv_v2`（`2,683 GB/s = 87.5%` Atlas HBM3 读带宽，`lm_head` `96.1%` 饱和）。
- **`1× H100 80GB SXM5` `sparkdash` 实测验证（`Qwen3-8B-Q8_0`，`FP16-KV`，`T=0.0`，Best-of-3）**：
  - **单流解码（`C=1`）**：纯 AR **`252.83–255.48 tok/s`**；无损 Suffix-Spec 最高 **`396.50 tok/s`**（`E[τ]=1.70`）。
  - **纯预填充（`vx-prefill`）**：`4K` **`45,308.8 tok/s`** / `16K` **`34,941.7 tok/s`** / `32K` **`26,573.3 tok/s`**。
  - **批处理服务（`structured_c16`，`C=128`）**：**`13,065.27 tok/s`**（`pure_dec 14,451.03 tok/s`）。

### 1.2 FITQ 2.0 `plain8` 条带解包 FP16 cuBLAS Tensor Core 预填充（`#28`）

- **根因与修复（`src/dense/kern/gpu_fitq2.cu`）**：
  - 针对 `@freshminty00` 在 CMP 170HX（`sm_80`）上运行 `Muse-Glimmer-1.5-30B-FITQ2` 反馈的剖析结果（`layers.39..51.self_attn.o_proj` 使用 `plain8` 权重并在预填充时停留在 ALU `dp4a` GEMM），`launch_fitq2_plain8_linear` 现将 `R >= 65`（`b_a8 == 128`、`sm_70..sm_120a`、`!exact_mode && !det_mode`、`fitq2_strip_prefill_enabled()`）接入 `fitq2_unpack_plain8_strip_f16_kernel` + `dynamic_cublas().gemm_f16_tn_f32`（`launch_fitq2_plain8_strip_cublas_prefill`）与融合 `inv_rot128` + `add_to_y` 尾声。
  - 复用现有共享 `Fitq2StripSlab`（零额外显存），`int8_t(u8 ^ 0x80)` 至 FP16 权重转换保持 `0 ULP` 无损，同时保留 `det_mode=true` 精确 `dp4a` 确定性回退。
  - 在 `vx dense kcheck --fitq2` 中补充了 `M=16`（`dp4a`）、`M=96/141`（`rot_out=128` `add_to_y=false/true` 及 `rot_out=1`）和 `M=141`（`det_mode=true`）回归测试。

### 1.3 高并发长上下文突发下的 Dense 连续批处理与 `OpenAIServer` 加固

- **感知 Paged KV 容量的准入控制（`src/dense/spec/batch_scheduler.{h,cpp}`、`tests/test_axd_host.cpp`）**：
  - 在 `ContinuousBatchScheduler::admit_pending_jobs()` 中加入 `paged_kv_decode_reserve_blocks()` 与 `paged_kv_admission_allows()`：当活动槽位剩余预填充与解码预留块超过可用 `(blocks_free + blocks_cached)` Paged KV 块预算时，新增请求在 `pending_jobs_` 中安全排队，避免超额准入触发中途 HTTP 503 KV 抢占；空闲时（`active_slots == 0`）始终放行队首请求。
  - 在 `tests/test_axd_host.cpp` 中新增主机单元测试 `test_paged_kv_admission_control()`。
- **高并发突发连接余量提升（`src/dense/server/openai_server.cpp`）**：
  - 将 `kMaxConcurrentClients` 从 `128` 提升至 `512`，并将套接字 `::listen` 监听队列从 `32` 提升至 `256`，确保 200+ 并发流式突发请求能够平稳进入调度器而不在接入层被拒。

### 1.4 6 分片 CUDA 12.9 CI 与容器构建稳定性

- 将 `.github/workflows/docker-ghcr.yml` 和 `.github/workflows/release.yml` 的 7 架构 CUDA 12.9 编译从 4 分片（`ninja -j 2`）扩展为 **6 分片（`ninja -j 1`、`-DVX_NVCC_THREADS=2`）**，并在 `scripts/ci_cuda_shard.py` 中将 `hopper_kernels.cu.o` LPT 权重更新为 `950`，避免 16 GB GitHub Runner 触发 `exit 137` OOM。

---

## 2. 已验证的构建、溢出与测试矩阵

| 验证项目 | 硬件 / 工具链 | 实测结果 |
| :--- | :--- | :--- |
| **Linux CUDA 12.9（`70-real;90a-real`，`-DVX_WERROR=ON`）** | `epyc-server` GCC 13 + CUDA 12.9 | 0 警告 / 0 错误；**`39/39` CTest 100% PASS**（含新增 `test_paged_kv_admission_control` 与 `vx-export-fork-selftest`） |
| **`ptxas -v` 溢出审计（`gpu_fitq2.cu`）** | `sm_70` + `sm_90a` | `fitq2_unpack_plain8_strip_f16_kernel`：**`sm_70` `13 regs` / `0 B` spill**、**`sm_90a` `15 regs` / `0 B` spill**；`vx-audit-ptxas-spills` 与 `vx-kernel-stack-ratchet` PASS |
| **实机 Volta `sm_70` FITQ 2.0 内核验证** | Tesla V100-SXM2 16GB（`vx dense kcheck --fitq2`） | **`0 failure(s)`** — `plain8`：`M=1` `1.42e-04`、`M=16` `2.27e-04`、`M=141 det` `2.64e-04`、**`M=96/141 TC` `rel_l2` `1.79e-04`**（`rot`/`add`/`nr`）、`argmax=95/95` |
| **PR `#34` Hopper `sm_90a` 屋顶线门禁** | `1× H100 80GB SXM5` + Codex `gpt-6.3-astra`（`-s read-only`） | Round 1→Round 2 通过 **`# READY TO MERGE`（`P0=0 / P1=0`）** 后合入（`4f68fd6`） |
