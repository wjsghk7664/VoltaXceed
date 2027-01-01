# CUDAXceed v1.2.0 发布说明 — CUDA 12.5+ Green Contexts SM 分区、Persistent `ATXQ`/`VXQ` 解码巨核、`CpuLane` 代际缓存（`VoltaXceed#77`）与实机修复（`#37`、`VoltaXceed#78–#82`）

<p align="center">
  <a href="RELEASE_NOTES_v1.2.0.md">English</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.0.ko.md">한국어</a> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.0.ja.md">日本語</a>
</p>

**CUDAXceed v1.2.0** 引入两条纯净室架构特性——零静态 `libcuda` 依赖的 **CUDA 12.5+ Green Contexts SM 分区**，以及面向显存常驻 `M=1` `ATXQ`/`VXQ` 模型的 **SM 级单次启动 Persistent FFN 解码巨核**——同时合入 **`VoltaXceed` PR `#77`** 工作线程私有 `CpuLane` 代际缓存（+2 项并发修复），并带来 6 项面向实机多卡、Volta `sm_70`、卸载与 `vx serve` 的关键修复（**`CUDAXceed #37`**、**`VoltaXceed #78–#82`**）。

---

## 1. 版本亮点

### 1.1 CUDA 12.5+ Green Contexts SM 分区（`src/gpu/green_ctx.cuh`、`tests/green_ctx_fixture.cu`、`ds41_expert_pool.cu`、`hybrid_engine.cu`）

- 新增纯净室动态 Driver API 封装（`src/gpu/green_ctx.cuh`），在运行时通过 `cudaGetDriverEntryPointByVersion` 解析 `cuDevSmResourceSplitByCount`、`cuDevResourceGenerateDesc`、`cuGreenCtxCreate`、`cuGreenCtxStreamCreate` 和 `cuGreenCtxDestroy`（最低驱动版本 `12050` / CUDA 12.5+，零 `libcuda.so` / `nvcuda.dll` 静态链接）。
- 在旧版驱动（`< 12.5`）或不支持的 GPU 上自动安全回退至标准 non-blocking CUDA stream，零启动报错。
- 已接入 `src/ds41/ds41_expert_pool.cu` 与 `src/dense/engine/hybrid_engine.cu`（`VX_GREEN_CTX=0|1|auto`、`VX_GREEN_CTX_AUX_SMS`），并在 `scripts/export_fork.py` 中纳入 `gpu/green_ctx.cuh`，确保全部 12 个派生分支仓库保持独立可构建。
- **`RTX 3060 12GB` 实测验证（`sm_86`、28 SMs、驱动 13.3、CUDA 12.9 运行时、`vx-green-ctx-fixture`）**：
  - 在 `24+4`、`22+6`、`20+8` 三组分区下通过硬件 `%smid` 验证 SM 重叠数为 **`0`**。
  - 满载计算下的 A/B 辅助核延迟（15 次、`24+4` SMs）：

| 流配置 | 辅助核 p50 | 辅助核 p95 | 辅助核均值 | 隔离倍数 |
| :--- | ---: | ---: | ---: | ---: |
| 常规 Non-Blocking Stream | `11.721 ms` | `12.079 ms` | `11.810 ms` | `1.0×` |
| **Green Context 分区（`24+4` SMs）** | **`0.055 ms`** | **`0.116 ms`** | **`0.063 ms`** | **`p50 212.0×` / `p95 104.5×`** |

### 1.2 面向 `M=1` `ATXQ`/`VXQ` FFN 解码的 SM 级单次启动 Persistent Megakernel（`src/dense/kern/gpu_persistent_decode.cuh`、`tests/persistent_decode_bench.cu`、`hybrid_engine.cu`、`axd_kcheck.cu`）

- 新增面向显存常驻 `M=1` `ATXQ`/`VXQ` FFN 解码的纯净室单次启动持久化巨核（`VX_PERSISTENT_DECODE=auto|1|det|0`）。
- 使用 acquire-release 设备级原子操作（`atom.acq_rel.gpu.global.add.u32`），完整遵循 `--mode reproducible` / `EngineConfig::deterministic`，并与已启用的 Green Context SM 子集协同工作。
- 验证 `sm_70`/`sm_86`/`sm_90a` 全架构 **`0 B` 本地溢出**（`vx-audit-ptxas-spills` 通过），并在 `VX_GREEN_CTX=1 VX_PERSISTENT_DECODE=1` 下通过 `vx dense kcheck`（**`0` 失败**，`gc_sm4_diff=0.0`、`replay_diff=0.0`）。

### 1.3 合入 `VoltaXceed` PR `#77`（`CpuLane` 工作线程私有代际缓存）并修复 2 项并发缺陷（`src/offload/cpu_lane.{h,cpp}`、`tests/cpu_lane_cache_fixture.cpp`）

- 移植工作线程私有代际缓存 `xbuf`/`e2` 主机卸载缓冲区（`src/offload/cpu_lane.{h,cpp}`）并新增 `tests/cpu_lane_cache_fixture.cpp`。
- 修复上游审查发现的 2 个并发问题：`try_dq()` 复用时缺少 `w->xbuf_gen` 失效（P0）与 `stop()/start()` 缺少代际计数重置（P1）。
- 在 `vx-cpu-lane-cache-fixture` 中通过 **`50/50` 多线程压力测试**。

### 1.4 实机多卡、Volta `sm_70`、卸载与 `vx serve` 修复（`CUDAXceed #37`、`VoltaXceed #78–#82`）

- **`CUDAXceed #37`（TP=2 `--max-slots >= 2` + DFlash-2）**：修复多槽位 GPU 采样器生命周期、按槽位索引的滑动窗口 KV 提交（`Tp2TreeCommitPlan32::swa_slot_id`）、批处理树路由、`prefill_slot > 0` tap 捕获、DFlash 注意力位置及 `release_slot_kv()` 后的空闲 SWA 前缀保留（`tp2_engine.cu`、`dflash_drafter.cu`、`batch_scheduler.cpp`）。
- **`VoltaXceed #78`（`sm_70` Qwen4-35B VTQ 解码回归）**：恢复 Volta `sm_70` 规范 VTQ HC3 + `vtq_direct` 融合 route-prep 路径（消除规范 VTQ 类型 ID `64..69` 的 64 位掩码移位溢出），将 `VtqWarpCb` 移出 K 循环，恢复默认模式下的 `VX_TP_HOST_FP16=auto` 对称 FP16 主机邮箱归约（Exact/Reproducible/verify 保持 FP32），并恢复 `H=2048` DFlash-2 的 `gamma`/`gamma_relax` 默认值。
- **`VoltaXceed #79`（P6-Flash + `mtp.vxd` 贪婪确定性 / 提前 EOS / `--mtp-resident > n_expert`）**：将 `s3_tail_skip`（`tail-skip-r7`）、`s3_tail_depth_r6` 和 `shadow_tail` 下调为 OptIn，确保 `--mode default` 丢弃 0 个路由专家并维持草稿与主模型一致（`--mode fast` 与 S5 window-tail opt-in 自动附带 `tail-skip-r7` 且遵循显式 `--disable`），并对 `--mtp-resident > n_expert` 发出告警并安全钳制。
- **`VoltaXceed #80`（P6-Flash MTP 草稿模型 448/512 自动 LRU 常驻）**：保护自动 MTP LRU 锁页不触发 `VX_MMAP_OFFLOAD=auto` 内存余量级联回退，在 `>= 15 GB` 显存且余量充足时保持 `<= 2.0 GB` MTP 专家表全量显存常驻（`E/E`），并在启动报告中新增独立的 `MTP residency:` 行。
- **`VoltaXceed #81`（P6-Flash 28.8 GB PLE 常驻）**：新增 Linux `MappedFile::lock_range()`（`mlock()`），由 `--ple-lock` / `VX_PLE_LOCK=1` 控制（通过 `std::optional<bool>` 确保显式 CLI 参数优先于环境变量），在 `vx` 与 `vx-prefill` 中打通 `--ple-direct` / `--ple-map` / `--ple-lock`，并增加结构化 PLE 模式与回退日志。
- **`VoltaXceed #82`（Mistral 5 `vtq_mod` 预填充分块与 `vx serve` 参数）**：恢复 `mistral5/vtq_mod` 的工作负载感知自动预填充分块，在 `vx serve` 中透传 `--chunk <rows>`（覆盖 Mistral 5、Gemma 4、DeepSeek-V4.1 与服务调度器 `--chunk-max`），开放 `vtq_mod` 原生 `--lora` / `--lang-guard`，并将主 `mistral5`/`gemma4` 后端的 `--lang-guard auto` / `--lang-profile` 改为告警降级（`force` / `--ban-mask` 保持 fail-closed）。

---

## 2. 验证构建、溢出、Codex 合并门禁与跨平台矩阵

| 验证项目 | 硬件 / 工具链 | 验证结果 |
| :--- | :--- | :--- |
| **Codex 合并门禁审查（`gpt-6.3-astra`）** | PR `#38` 上限 3 轮（`R1 max` → `R2 high resume` → `R3 high clean`） | R1 检出 9 项 P1（全部修复于 `136a181`）；R2 验证 8/9 关闭且 0 回归（剩余 S5 耦合修复于 `86db4f9`）；R3 确认全部既有 P1 已关闭（`P0=0`）并检出最后 1 项 P1（`cuGreenCtxStreamCreate` 最低驱动 `12050` / CUDA 12.5+），已在 `5e4ef03` 中修复并复测通过 |
| **Linux GCC 13 Host（`-DVX_CUDA=OFF`）** | `epyc-server` GCC 13（`86db4f9`） | `175/175` 目标（`0` 警告），**CTest `39/39` 全部通过**，`vx sim` `0` 违规，`vx-export-fork-selftest` **`12/12` 分支通过**，`vx-loss-policy-fixture` **`71/71` 检查通过** |
| **Linux CUDA 12.9（`70-real;90a-real`，`-DVX_WERROR=ON`）** | `epyc-server` GCC 13 + CUDA 12.9 | `261/261` 目标（`0` 警告），`vx-kernel-stack-ratchet` 通过，`vx-audit-ptxas-spills` 通过（`0 B` 溢出），`ldd` 验证零静态 `libcuda.so` 依赖 |
| **Windows MSVC + CUDA 12.9（`sm_86`，RTX 3060）与 CUDA 13.5** | VS 2022 BuildTools + CUDA 12.9 & 13.5（`5e4ef03`） | `vx-green-ctx-fixture` 通过（`p50 212.0×` / `p95 104.5×`，`0` SM 重叠），`vx-plan-fixture` `ALL_PLAN_FIXTURE_PASS`，`vx-cpu-lane-cache-fixture` `50/50` 通过，`vx dense kcheck`（`VX_GREEN_CTX=1 VX_PERSISTENT_DECODE=1`）`0` 失败，CUDA 13.5 `nvcc.exe /W4 /WX` 通过，`dumpbin /IMPORTS` 零 `nvcuda`/`cublas` 静态导入 |

---

## 3. 纯净室与许可证声明

`src/gpu/green_ctx.cuh` 与 `src/dense/kern/gpu_persistent_decode.cuh` 均为原创纯净室实现，未复制任何第三方源代码。上游许可证与第三方声明完整保留于 [LICENSE](../LICENSE) 和 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)。
