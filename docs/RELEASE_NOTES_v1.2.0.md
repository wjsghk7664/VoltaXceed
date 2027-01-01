# CUDAXceed v1.2.0 Release Notes — CUDA 12.5+ Green Contexts SM Partitioning, Persistent `ATXQ`/`VXQ` Decode Megakernel, `CpuLane` Generation Cache (`VoltaXceed#77`) & Real-Silicon Fixes (`#37`, `VoltaXceed#78–#82`)

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.0.ko.md">한국어</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.0.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.0.ja.md">日本語</a>
</p>

**CUDAXceed v1.2.0** introduces two clean-room architectural tracks — **CUDA 12.5+ Green Contexts SM partitioning** with zero static `libcuda` dependency and an **SM-level single-launch persistent FFN decode megakernel** for VRAM-resident `M=1` `ATXQ`/`VXQ` models — alongside the upstreamed **`VoltaXceed` PR `#77`** worker-private `CpuLane` generation cache (+2 concurrency fixes) and six real-silicon multi-GPU, Volta `sm_70`, offload, and `vx serve` fixes (**`CUDAXceed #37`**, **`VoltaXceed #78–#82`**).

---

## 1. Release Highlights

### 1.1 CUDA 12.5+ Green Contexts SM Partitioning (`src/gpu/green_ctx.cuh`, `tests/green_ctx_fixture.cu`, `ds41_expert_pool.cu`, `hybrid_engine.cu`)

- Added a clean-room dynamic Driver API wrapper (`src/gpu/green_ctx.cuh`) that resolves `cuDevSmResourceSplitByCount`, `cuDevResourceGenerateDesc`, `cuGreenCtxCreate`, `cuGreenCtxStreamCreate`, and `cuGreenCtxDestroy` at runtime via `cudaGetDriverEntryPointByVersion` (enforcing minimum driver `12050` / CUDA 12.5+ with zero `libcuda.so` / `nvcuda.dll` static linkage).
- Older drivers (`< 12.5`) and unsupported GPUs fail safe automatically to standard non-blocking CUDA streams with zero startup errors.
- Wired into `src/ds41/ds41_expert_pool.cu` and `src/dense/engine/hybrid_engine.cu` via `VX_GREEN_CTX` (`0` / `1` / `auto`) and `VX_GREEN_CTX_AUX_SMS`, and added `gpu/green_ctx.cuh` to `scripts/export_fork.py` so all 12 derivative fork profiles stay self-contained.
- **Verified on `RTX 3060 12GB` (`sm_86`, 28 SMs, driver 13.3, CUDA 12.9 runtime, `vx-green-ctx-fixture`)**:
  - Hardware `%smid` verification across `24+4`, `22+6`, and `20+8` partitions confirmed **`0` overlapping SMs**.
  - A/B auxiliary-kernel latency under saturating compute (15 trials, `24+4` SMs):

| Stream Configuration | Aux Kernel p50 | Aux Kernel p95 | Aux Kernel Mean | Isolation Factor |
| :--- | ---: | ---: | ---: | ---: |
| Regular Non-Blocking Stream | `11.721 ms` | `12.079 ms` | `11.810 ms` | `1.0×` |
| **Green Context Split (`24+4` SMs)** | **`0.055 ms`** | **`0.116 ms`** | **`0.063 ms`** | **`212.0×` p50 / `104.5×` p95** |

### 1.2 SM-Level Single-Launch Persistent Megakernel for `M=1` `ATXQ`/`VXQ` FFN Decode (`src/dense/kern/gpu_persistent_decode.cuh`, `tests/persistent_decode_bench.cu`, `hybrid_engine.cu`, `axd_kcheck.cu`)

- Added a clean-room single-launch persistent decode megakernel (`VX_PERSISTENT_DECODE=auto|1|det|0`) for VRAM-resident `M=1` `ATXQ`/`VXQ` FFN decode.
- Uses acquire-release device atomics (`atom.acq_rel.gpu.global.add.u32`), honors `--mode reproducible` / `EngineConfig::deterministic`, and respects active Green Context SM subsets.
- Verified `0 B` local spill (`vx-audit-ptxas-spills` PASS across `sm_70`/`sm_90a` and `sm_86`) and `0 failure(s)` in `vx dense kcheck` with `VX_GREEN_CTX=1 VX_PERSISTENT_DECODE=1` (`gc_sm4_diff=0.0`, `replay_diff=0.0`).

### 1.3 Upstreamed `VoltaXceed` PR `#77` (`CpuLane` Worker-Private Generation Cache) + 2 Concurrency Fixes (`src/offload/cpu_lane.{h,cpp}`, `tests/cpu_lane_cache_fixture.cpp`)

- Ported worker-private generation-cached `xbuf`/`e2` host-offload buffers (`src/offload/cpu_lane.{h,cpp}`) and added `tests/cpu_lane_cache_fixture.cpp`.
- Fixed two concurrency bugs discovered during upstream audit: P0 missing `w->xbuf_gen` invalidation on `try_dq()` reuse and P1 missing generation reset across `stop()/start()`.
- Verified **`50/50` multi-thread stress PASS** in `vx-cpu-lane-cache-fixture`.

### 1.4 Real-Silicon Multi-GPU, Volta `sm_70`, Offload & `vx serve` Fixes (`CUDAXceed #37`, `VoltaXceed #78–#82`)

- **`CUDAXceed #37` (TP=2 `--max-slots >= 2` + DFlash-2)**: Fixed multi-slot GPU sampler lifecycle, slot-indexed sliding-window KV commits (`Tp2TreeCommitPlan32::swa_slot_id`), batch tree routing, non-zero `prefill_slot` tap capture, DFlash attention positions, and idle SWA prefix retention across `release_slot_kv()` (`tp2_engine.cu`, `dflash_drafter.cu`, `batch_scheduler.cpp`).
- **`VoltaXceed #78` (`sm_70` Qwen4-35B VTQ decode regression)**: Restored Volta `sm_70` canonical VTQ HC3 + `vtq_direct` fused route-prep path (eliminating 64-bit mask shift overflow for canonical VTQ type IDs `64..69`), hoisted `VtqWarpCb` out of the K-loop, restored `VX_TP_HOST_FP16=auto` symmetric FP16 host-mailbox reduction in Default mode (preserving FP32 in Exact/Reproducible/verify), and restored `H=2048` DFlash-2 `gamma`/`gamma_relax` defaults.
- **`VoltaXceed #79` (P6-Flash + `mtp.vxd` greedy determinism / early EOS / `--mtp-resident > n_expert`)**: Demoted `s3_tail_skip` (`tail-skip-r7`), `s3_tail_depth_r6`, and `shadow_tail` to OptIn so `--mode default` drops 0 routed experts and preserves draft-vs-root parity (auto-bundling `tail-skip-r7` into `--mode fast` and S5 window-tail opt-ins while honoring explicit `--disable`), and safely clamped `--mtp-resident > n_expert` with a warning.
- **`VoltaXceed #80` (P6-Flash MTP drafter 448/512 auto LRU residency)**: Guarded auto MTP LRU pinning against `VX_MMAP_OFFLOAD=auto` RAM-headroom cascades and kept compact `<= 2.0 GB` MTP expert tables fully VRAM-resident (`E/E`) on `>= 15 GB` cards with headroom, adding a dedicated `MTP residency:` line to startup reports.
- **`VoltaXceed #81` (P6-Flash 28.8 GB PLE residency)**: Added Linux `MappedFile::lock_range()` (`mlock()`) controlled via `--ple-lock` / `VX_PLE_LOCK=1` (explicit CLI flag overrides env via `std::optional<bool>`), wired `--ple-direct` / `--ple-map` / `--ple-lock` through `vx` and `vx-prefill`, and added structured PLE mode/fallback logging.
- **`VoltaXceed #82` (Mistral 5 `vtq_mod` prefill chunking & `vx serve` flags)**: Restored workload-aware auto prefill chunk sizing for `mistral5/vtq_mod`, forwarded `--chunk <rows>` through `vx serve` (Mistral 5, Gemma 4, DeepSeek-V4.1, and serve scheduler `--chunk-max`), unlocked native `--lora` / `--lang-guard` on `vtq_mod`, and degraded primary `mistral5`/`gemma4` `--lang-guard auto` / `--lang-profile` with a warning while keeping `force` / `--ban-mask` fail-closed.

---

## 2. Verified Build, Spill, Codex Merge-Gate & Cross-Platform Matrix

| Verification Target | Hardware / Toolchain | Verified Result |
| :--- | :--- | :--- |
| **Codex Merge-Gate Review (`gpt-6.3-astra`)** | Bounded 3 rounds (`R1 max` → `R2 high resume` → `R3 high clean`) on PR `#38` | R1 caught 9 P1s (all fixed in `136a181`); R2 verified 8/9 resolved & 0 regressions (remaining S5 coupling fixed in `86db4f9`); R3 confirmed all prior P1s resolved (`P0=0`) and caught final P1 (`cuGreenCtxStreamCreate` min driver `12050` / CUDA 12.5+), fixed & re-verified in `5e4ef03` |
| **Linux GCC 13 Host (`-DVX_CUDA=OFF`)** | `epyc-server` GCC 13 (`86db4f9`) | `175/175` targets (`0` warnings), **CTest `39/39` PASS**, `vx sim` `0` violations, `vx-export-fork-selftest` **`12/12` forks PASS**, `vx-loss-policy-fixture` **`71/71` checks PASS** |
| **Linux CUDA 12.9 (`70-real;90a-real`, `-DVX_WERROR=ON`)** | `epyc-server` GCC 13 + CUDA 12.9 | `261/261` targets (`0` warnings), `vx-kernel-stack-ratchet` PASS, `vx-audit-ptxas-spills` PASS (`0 B` spill), `ldd` confirms zero static `libcuda.so` dependency |
| **Windows MSVC + CUDA 12.9 (`sm_86`, RTX 3060) & CUDA 13.5** | VS 2022 BuildTools + CUDA 12.9 & 13.5 (`5e4ef03`) | `vx-green-ctx-fixture` PASS (`212.0×` p50 / `104.5×` p95, `0` SM overlap), `vx-plan-fixture` `ALL_PLAN_FIXTURE_PASS`, `vx-cpu-lane-cache-fixture` `50/50` PASS, `vx dense kcheck` (`VX_GREEN_CTX=1 VX_PERSISTENT_DECODE=1`) `0` failures, CUDA 13.5 `nvcc.exe /W4 /WX` PASS, `dumpbin /IMPORTS` zero static `nvcuda`/`cublas` imports |

---

## 3. Clean-Room & License Notice

`src/gpu/green_ctx.cuh` and `src/dense/kern/gpu_persistent_decode.cuh` are original clean-room implementations; zero third-party source code was copied. Upstream licenses and third-party attributions remain intact in [LICENSE](../LICENSE) and [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
