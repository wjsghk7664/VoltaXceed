# CUDAXceed v1.2.2 发布说明 — 原生 Gemma 4 MoE FITQ 1.0 服务（`VoltaXceed#83`）与 Mistral 5 `vtq_mod` 分页/混合 VRAM+RAM KV（`VoltaXceed#84`）

<p align="center">
  <a href="RELEASE_NOTES_v1.2.2.md">English</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.2.ko.md">한국어</a> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.2.ja.md">日本語</a>
</p>

**CUDAXceed v1.2.2** 是一次面向实机问题的功能与稳定性补丁发布，重点解决 **`VoltaXceed #83`**（单卡与多卡 TP+EP 端到端原生 Gemma 4 MoE 26B-A4B FITQ 1.0 `.fitq` 服务）与 **`VoltaXceed #84`**（面向 Mistral 5 `vtq_mod` 的 64 词元分页/混合 VRAM+RAM KV 缓存，在 16 GB 显卡上支持高达 512K 长上下文且不损失短提示预填充速度与专家显存常驻率）。本版本同步新增永久主机/GPU 防回归门禁（`163/163` 项加固测试），并完成 3 轮有界 Codex（`gpt-6.3-astra`）审查与流顺序加固（`P0=0 · P1=0`）。

---

## 1. 版本亮点

### 1.1 原生 Gemma 4 MoE FITQ 1.0（`.fitq`）服务（`VoltaXceed #83`）

- **精确的 MoE 与 Dense FITQ 分发路由（`src/dense/cli/axd_main.cpp`、`src/dense/cli/bundle_hub.cpp`、`src/dense/fitq/fitq_dense_model.cpp`、`src/gguf/gguf.cpp`）**：
  - 更新 `is_dense_model_path()` 与 `bind_dense_fitq()`，深入检查 `meta.model`（含嵌套 `config.text_config`）、`moe=true`、`num_experts > 1` 及专家张量角色/名称，确保 Gemma 4 MoE `.fitq` 容器始终路由至 MoE 引擎而非静默误入 Dense 后端。
  - 更新 `ModelFiles::open()`，将嵌套 `meta.model.config.text_config` 清晰展开为标准 `general.architecture=gemma4` 超参数。
- **完整的 Gemma 4 MoE FITQ 1.0 模型绑定与字节核算（`src/model/gemma4.cpp`）**：
  - 实现 `bind_gemma4_fitq()`，支持非共享 `lm_head.weight` 检测、被忽略视觉塔张量的字节核算（不计入稠密权重预算但计入总容器字节，消除 `vx inspect` 误报警告）以及必需张量缺失校验（仅在 `!is_swa && hp.attention_k_eq_v` 时允许省略 `v_proj`）。
- **原生单卡与多卡 TP+EP FITQ 1.0 执行（`src/gemma4/gemma4_engine.cu`、`src/gemma4/gemma4_kernels.{cuh,cu}`、`src/mistral5/mistral5_fitq1.cu`）**：
  - 新增 GPU 内核 `launch_g4_embed_lookup_fitq1_int8row()` 以支持 `Int8Row` 词嵌入（支持 `Exact`、`Int8Row` 与非旋转 `Plain8` 嵌入，不支持的存储格式在初始化与查询阶段均 fail-closed）。
  - 移除原先无条件报错的路由专家 `vx::fail(...)` 占位与单卡限制，实现完整的 FITQ 1.0 路由专家执行路径（兼容融合 `gate_up` 与拆分 `gate`+`up` 及 `down`，支持 Tier 1 静态显存、Tier 2 LRU 缓存与 Tier 3 CPU 回退），并在加载时校验旋转维度边界（`rot_out <= 128`、`rot_in <= 4096`）。
  - 新增 `launch_g4_row_amax_f32()`、`launch_g4_quantize_a8_with_amax()` 及基于流有序 `cudaMemcpyAsync(..., rc.stream)` + 事件同步的 `run_linear_tp_ksharded()`，使多卡 TP K 轴切分的 FITQ 1.0 A8 线性层（`o_proj`、`mlp.down_proj`）在各卡间对逐行 `amax` 做 MAX-AllReduce，与单卡 A8 量化缩放严格一致。

### 1.2 Mistral 5 `vtq_mod` 64 词元分页/混合 VRAM+RAM KV 缓存（`VoltaXceed #84`）

- **热显存页 + 零拷贝映射锁页主机内存溢出（`src/mistral5/vtq_mod/{mistral5_engine.h,mistral5_engine_impl.cuh,mistral5_engine_load.cu,mistral5_engine_decode.cu,mistral5_engine_spec.cu,mistral5_engine.cu,mistral5_kernels.{cuh,cu},mistral5_backend.cpp,mistral5_pp_plan.h,mistral5_pp_worker.cu}`）**：
  - 为主干 MQA 层与原生 MTP（`d_kv_k`、`d_kv_v`、缩放因子、`d_idx_k` 与 MTP KV 视图）统一实现由显存热页与 `cudaHostAlloc(Portable|Mapped)` 零拷贝主机内存溢出页组成的 64 词元分页 KV 池；中短提示在热显存页中保持全速预填充，256K/512K 长上下文无损溢出至锁页内存，并将释放出的显存自动交由专家常驻分配器利用。
  - 提供与通用引擎完全对等的 CLI 与环境变量控制：
    - `--kv-ram[=auto|0|1]` / `VX_KV_RAM`（`auto` 按需自动启用混合 VRAM+RAM；`0` 强制单片显存；`1` 强制精简热显存环 + 混合溢出）
    - `VX_KV_POOL_PAGES`（显式指定显存页数；设为 `0` 即纯 `[KV-RAM]`）
    - `VX_KV_RAM_PAGES`（显式指定锁页主机内存页数）
    - `VX_KV_BUDGET_MB`（显式指定显存 KV 预算，单位 MiB）
  - 通过行切片（256K 下 `slice=64`、512K 下 `slice=32`）将临时 DSA 评分表 `d_idx_scores` 显存上限锁定在 `64.0 MiB`，避免长上下文下的数 GB 临时缓冲区峰值。
- **并发、推测回滚、远程 PP 与容量安全**：
  - 增加 `std::mutex kv_pool_mu` 串行化 `ensure_kv_pages()` 与 `release_kv_pages()`；在 `kv_pool.init()` 之前即时登记 `h_bt`/`d_bt` 防止异常泄漏；在本地及远程 PP 提交时立即释放被拒候选尾部超出 `ceil(sm.pos / 64)` 的 KV 页；在远程 PP 激活时通过 `EngineInfo::has_remote_pp` 禁用快照与基数缓存；在 `ensure_kv_pages()` 中严格校验 `end_pos <= cfg.max_context`；当实际分配的 VRAM+RAM 页数无法满足显式 `--ctx` 或远程 PP 分配容量时在初始化阶段即明确失败。

### 1.3 永久防回归测试与 12 分支生态对齐

- 在 `tests/realworld_hardening_fixture.cpp` 新增测试套件 #10（`#83` Gemma 4 MoE FITQ 1.0 路由、正常 Dense FITQ 1.0 绑定、`Int8Row`/非共享头、SWA 与全局 `k_eq_v` 的 `v_proj` 校验以及视觉字节核算）和 #11（`#84` `--kv-ram` CLI/环境变量解析与混合 KV 显存规划器不变量）（**`163/163` 全部通过**）。
- 在 `vx gpu-kcheck --synthetic` 新增 `PagedHybridKV` F16 与 Int8（`VRAM+RAM`，`idx=VRAM/Hybrid`）合成 GPU 校验（**`max_rel=0.000e+00`，`0` 失败**）。
- 将 `1.2.2` 版本号同步至 `CMakeLists.txt`、`src/core/version.h`、`scripts/vx_pull.py`、`scripts/export_fork.py`、`.github/workflows/docker-ghcr.yml`、全部 12 个 `fork/profiles/*.cmake` 与 `tests/test_export_fork.py`（`12/12` 分支通过）。

---

## 2. 真机 Tesla V100-SXM2-16GB（`sm_70`）实测验证

以下所有实测数据均在 **`Tesla V100-SXM2-16GB`**（`sm_70`，PCIe Gen3 x16 `PIX`，Linux GCC 13 + CUDA 12.9，`-DVX_WERROR=ON`）环境下完成，覆盖独占 `1× V100` 与双卡 `2× V100 PCIe`（无 NVLink，`TP+EP`）。

### 2.1 `#83` — `karwin7664/gemma-4-26B-A4B-it-uncensored-FITQ-4.5bpw/model.fitq`（FITQ 1.0）

| 命令 / 模式 | 测试条件 | 实测结果 |
| :--- | :--- | :--- |
| `vx inspect model.fitq` | 1× V100 16GB | `12,625` 个张量，`0` 未知，`0` 缺失，`15.906 GB`，**`0` 条警告** |
| `vx serve`（`default`） | 1× V100，`--slots 1 --ctx 32768 --mode default --no-relax --opt-in pf_hi` | 加载 `11.68 s`，专家显存常驻 **`92.3%`**，TTFT `520.5 ms`，解码 **`42.78 tok/s`** |
| `vx serve`（`exact`） | 1× V100，`--slots 1 --ctx 32768 --mode exact` | 解码 **`14.76 tok/s`** —— 与 `default` 贪心输出**逐比特一致** |
| `vx serve`（`100% LRU`） | 1× V100，`VX_G4_RESIDENT_PCT=0`，`--slots 1 --ctx 32768` | 解码 **`6.79 tok/s`** —— 与 `default`/`exact` 贪心输出**逐比特一致** |
| `vx run` | 1× V100，`--gen 32 --ctx 4096` | 专家显存常驻 **`93.8%`**，**`56.81 tok/s`**（`0.563 s` 生成 `32 tok`） |
| `vx-prefill prefill`（4K） | 1× V100，4K 提示，Best-of-2 | **`417.8 tok/s`**，`0` 失败 |
| `vx serve`（**2× V100 PCIe `TP+EP`**） | 2× V100 `PIX`（`--stages 0,1`，`--slots 1 --ctx 32768`，共享主机 GPU 下 `VX_G4_RESIDENT_PCT=65`） | `default`（`63.3%` 常驻，全局 `amax` A8）与 `exact`（`63.2%`，`kv=f32`）：**`2gpu_default == 1gpu_default` 且 `2gpu_default == 2gpu_exact`**（贪心输出 **100% 逐比特一致**） |

### 2.2 `#84` — `VX-NemoChonk-Nano-95B-VTQ-3.4bpw` + Native MTP（`vtq_mod`，1× 与 2× V100 16GB）

受控服务对比（`--kv i8 --chunk 4096 --slots 1 --mode default --no-relax --opt-in pf_hi,kv_int8`）：

| 配置 · 上下文 · KV 模式 | 专家显存常驻率 | KV 分配（每 Rank） | ~4K 提示 TTFT | ~10K–11K 提示 TTFT | 解码（`tok/s`） | 贪心 / Exact 一致性 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1× V100 · 256K** `--kv-ram=0`（单片显存） | `15.9%` `[6.27 / 39.41 GB]` | 单片显存 | `2.251 s`（`3,949 tok`） | `5.77 s`（`9,983 tok`） | `71.8` | 基线 |
| **1× V100 · 256K** `auto`（**分页混合**） | **`20.4%`** `[8.04 / 39.41 GB]`（**`+1.77 GB`**） | `128` 显存页（`8,192` tok，`55.6 MiB`）+ `3,968` 内存（`1,708.9 MiB`），`d_idx_scores=64.0 MiB` | **`2.228 s`**（`3,949 tok`） | `5.989 s`（`9,983 tok`，RAM 溢出） | **`72.05`** | **100% 一致**（两提示） |
| **1× V100 · 256K** `VX_KV_POOL_PAGES=0`（`[KV-RAM]`） | `20.6%` `[8.11 / 39.41 GB]` | `0` 显存页 + 纯内存 | `6.376 s`（较混合慢 `2.86×`） | — | — | — |
| **1× V100 · 512K** `auto`（**分页混合**） | **`20.3%`** `[8.01 / 39.41 GB]` | `128` 显存（`55.6 MiB`）+ `8,064` 内存（`3,472.9 MiB`），`d_idx_scores=64.0 MiB (slice=32)` | `2.344 s` | `6.208 s` | `59.16`（4K）/ `70.61`（10K） | **100% 一致**（两提示） |
| **2× V100 PCIe（`PIX`，`--stages 0,1 --parallel tp_ep`，共享 GPU `--vram-margin-gb 2.5`）· 256K** `--kv-ram=0` | `0.0%` `[0.00 / 39.41 GB]` | 单片显存（`p2p=pcie`） | `4.292 s`（`4,395 tok`） | `6.984 s`（`11,145 tok`，`4,096` 基数缓存） | `28.56`（4K）/ `33.28`（11K） | 2× 基线 |
| **2× V100 PCIe（`PIX`）· 256K** `auto`（**分页混合**） | **`8.1%`** `[3.19 / 39.41 GB]`（**`+3.19 GB`**） | `128` 显存（`55.6 MiB/rank`）+ `3,968` 内存（`1,708.9 MiB/rank`），`d_idx_scores=64.0 MiB` | **`4.250 s`**（`4,395 tok`） | `7.080 s`（`11,145 tok`，RAM 溢出+基数） | **`30.26`**（4K）/ **`34.87`**（11K） | 见下方 `--mode exact` |
| **2× V100 PCIe（`PIX`）· 256K** `VX_KV_POOL_PAGES=0`（`[KV-RAM]`） | `8.0%` `[3.17 / 39.41 GB]` | `0` 显存 + `4,096` 内存（`1,764.4 MiB/rank`） | `13.660 s`（较混合慢 `3.21×`） | — | `20.70` | — |
| **2× V100 PCIe（`PIX`）· 512K** `auto`（**分页混合**） | **`7.1%`** `[2.79 / 39.41 GB]` | `128` 显存（`55.6 MiB/rank`）+ `8,064` 内存（`3,472.9 MiB/rank`），`d_idx_scores=64.0 MiB (slice=32)` | `3.995 s`（`4,395 tok`） | `6.916 s`（`11,145 tok`，基数） | `24.92`（4K）/ `29.90`（11K） | 见下方 `--mode exact` |

- **Exact 内核与前缀复用一致性（1× 与 2× V100 PCIe）**：
  - 1× V100 真机模型 `vx gpu-kcheck "$M5" --device 0 --mode exact`：`bit_diffs=0`，`max_abs_diff=0.0000e+00`，`kl=0.0000e+00`（`auto` 混合与 `--kv-ram=0` 均通过）。
  - 确定性 `--mode exact`（`kv=f32`，`--ctx 8192 --chunk 1024 --no-drafter`）同时跨越 `p32=2,048` VRAM→RAM 溢出边界与 DSA `topk=2,048` 边界 + `snapshot_slot`/`restore_slot` 基数前缀复用：
    - **1× V100**：新请求（3,949 词元）与前缀复用（3,955 词元）下 `exact_p32 == exact_vram0`（**True**）且 `exact_p0 == exact_vram0`（**True**）。
    - **2× V100 PCIe（`PIX`，`--stages 0,1 --parallel tp_ep`）**：新请求（4,395 词元）与 4,096 词元基数复用下 `exact_2gpu_p32 == exact_2gpu_vram0`（**True**）。

---

## 3. 已验证的构建、审计与 Codex 审查门禁矩阵

| 验证项 | 硬件 / 工具链 | 已验证结果 |
| :--- | :--- | :--- |
| **Codex 合并门禁审查（`gpt-6.3-astra`，只读）** | 有界 3 轮（`R1 max` `0d70c89`：9 项 P1 → `ad3a25e`；`R2 high` `resume`：3 项 P1 → `9bd04c7`；`R3 high` 全新会话：1 项流顺序 H2D 修复 → `c40ff49`） | **`c40ff49` 全部问题已关闭（`P0=0 · P1=0`）** |
| **Linux GCC 13 Host（`-DVX_CUDA=OFF -DVX_WERROR=ON`）** | `epyc-server` GCC 13 | `0` 警告，**CTest `41/41` PASS**，`vx-realworld-hardening-fixture` **`163/163` PASS**，`test_export_fork.py` **`12/12` 分支 PASS** |
| **E2E 真实场景 Lane A（`tests/e2e_realworld/run_ci_mock.sh`）** | `epyc-server` | **`39 passed, 0 failed`**（`36.50 s`） |
| **Linux 多架构 CUDA 12.9（`70-real;75-real;90a-real`，`-DVX_WERROR=ON`）** | `epyc-server` GCC 13 + CUDA 12.9 + V100 `sm_70` | `0` 警告 / `0` 错误（`c40ff49`），`ldd` 零静态 `libcuda.so`/`libcublas`，`vx-kernel-stack-ratchet` PASS，`vx-audit-ptxas-spills` **`0 B`** PASS，`vx-realworld-hardening-fixture` **`163/163`**，V100 `vx gpu-kcheck --synthetic` **`0` 失败** |
| **Windows MSVC `/W4 /WX` + CUDA 12.9（`sm_86`）** | VS 2022 BuildTools | 全部修改的 `.cu`/`.cpp` 目标文件编译通过（`0` 错误），Windows 主机 `vx-realworld-hardening-fixture` 与 `axd-host-tests` **`0` 失败** |

---

## 4. 纯净室实现与许可证声明

`v1.2.2` 中的所有改动均为原创实现，未复制任何第三方源代码。上游许可证与归属声明完整保留于 [LICENSE](../LICENSE) 与 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)。
