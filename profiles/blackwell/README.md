# BlackwellXceed (`sm_120a` + `sm_121a`) Hardware Profiles & Strategic Quantization

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

**BlackwellXceed** is a dedicated **MoE-only** fork of `CUDAXceed` targeting **Consumer/Workstation NVIDIA Blackwell (`sm_120a`: RTX 5060–5090, RTX PRO 6000 Blackwell 96 GB)** and **Grace Blackwell DGX Spark GB10 (`sm_121a`: ARM64, 128 GB LPDDR5X UMA, 227 GB/s)** with CUDA 12.8+ / 13.x. *(Datacenter `sm_100a` B200/GB200 and `gemma4` MoE are intentionally excluded from specialization scope.)*

---

## Target Hardware Baseline Matrix

| SKU / Mode | Arch | SMs | Memory | Peak BW | L2 Cache | Primary MoE Recipes |
|---|---|---:|---|---:|---:|---|
| **RTX 5090 32 GB** | `sm_120a` | 170 | `32 GB` GDDR7 | `1,792 GB/s` | `96 MB` | `Qwen4-35B` NVFP4/MXFP4 + `DFlash2`/`DMTP`; `Mistral 5 Nano` **`win32g-nano`** (`NVFP4+VTQ_T2`, Full-VRAM!); `2× 5090` `Flash-Next 125.7B` **`2x5090`** (`NVFP4+VTQ_T3P5`, Full-VRAM!) |
| **RTX PRO 6000 Blackwell 96 GB** | `sm_120a` | 188 | `96 GB` GDDR7 (512-bit) | `1,792 GB/s` | `128 MB` | `Flash-Next 125.7B` All-VRAM NVFP4; `Mistral 5 Nano 95B` All-VRAM; `2× PRO 6000 (192 GB)` `Mistral 5 Flash 422B` **`2xpro6000-flash`** & `DS4.1 552B` (`FP8 32×32 + VTQ_T3`, Full-VRAM!) |
| **RTX 5080 / 5060 Ti 16 GB** | `sm_120a` | 84 / 36 | `16 GB` GDDR7 | `960 / 448 GB/s` | `64 / 32 MB` | `Qwen4-35B` **`win16g`** (`NVFP4` Attn/GDN/Shared/Head + `VTQ_T2P5` Experts = `~11.8 GB` + `DFlash2` Full-VRAM WDDM!) |
| **RTX 5070 12 GB** | `sm_120a` | 48 | `12 GB` GDDR7 | `672 GB/s` | `48 MB` | `Qwen4-35B` **`win12g`** (`NVFP4` Attn/GDN/Shared + `VTQ_T3P5` Head + `VTQ_T2` Experts = `~9.8 GB` Full-VRAM WDDM!) |
| **DGX Spark GB10 (ARM64 UMA)** | `sm_121a` | 48 | `128 GB` LPDDR5X UMA | `227 GB/s` | `24 MB` | `Flash-Next 125.7B` **`spark-128g`** (max quality) or **`spark-fast`** (`NVFP4+VTQ_T3` `-31%` read BW); `Mistral 5 Nano` **`spark-128g-nano`** |

---

## Strategic `NVFP4 + VTQ` Hybrid MoE Quantization

In MoE architectures, **90–96% of parameters reside in sparse Routed Experts**, while sensitive routing/attention/latent/shared pathways occupy only **4–10%**. Keeping sensitive components in `F32`/`Q8_0`/`NVFP4`/`MXFP8` and applying `VTQ 1.0` (`2.125–3.625 bpw`, `2×R_64` FWHT + E8 trellis) selectively to Routed Experts eliminates VRAM-cliff PCIe paging (5–10× faster than host offload!) and cuts UMA read traffic on DGX Spark:

| Priority & Model | Preset | Router / Norms | Dense / Attn / Shared / Latent / Head | Routed Experts | VRAM Weights | Target Deployment |
|---|---|---|---|---|---:|---|
| **P1 Qwen4-35B-A3B** | `nvfp4` | `F32` / `Q8_0` | `GGML_NVFP4` (`Q8_0` head) | `GGML_NVFP4` (4.50 bpw) | `~18.5 GB` | RTX 5090 32 GB / Spark |
| **P1 Qwen4-35B-A3B** | **`win16g`** | `F32` / `Q8_0` | **`GGML_NVFP4`** | **`VTQ_T2P5`** (2.625 bpw) | **`~11.8 GB`** | **1× RTX 5060 Ti / 5080 16 GB WDDM (+DF2)** |
| **P1 Qwen4-35B-A3B** | **`win12g`** | `F32` / `Q8_0` | **`GGML_NVFP4`** (`VTQ_T3P5` head) | **`VTQ_T2`** (2.125 bpw) | **`~9.8 GB`** | **1× RTX 5070 12 GB WDDM** |
| **P2 Flash-Next 125.7B** | `spark-128g` | `F32` / `Q8_0` | `Q8_0` | `GGML_NVFP4` (4.50 bpw) | `~73.0 GB` | RTX PRO 6000 96 GB / Spark 128 GB |
| **P2 Flash-Next 125.7B** | **`2x5090`** | `F32` / `Q8_0` | **`GGML_NVFP4`** (`Q8_0` head) | **`VTQ_T3P5`** (3.625 bpw) | **`~56.7 GB`** | **2× RTX 5090 64 GB Full-VRAM** |
| **P2 Flash-Next 125.7B** | **`spark-fast`** | `F32` / `Q8_0` | **`GGML_NVFP4`** | **`VTQ_T3`** (3.125 bpw) | **`~49.1 GB`** | **DGX Spark (`-31%` decode BW)** |
| **P3 Mistral 5 Nano 95B** | **`win32g-nano`** | `F32` / `Q8_0` | **`GGML_NVFP4`** (`D_lat=768` protected!) | **`VTQ_T2`** (2.125 bpw) | **`~27.1 GB`** | **1× RTX 5090 32 GB Full-VRAM** |
| **P3 Mistral 5 Flash 422B** | **`2xpro6000-flash`** | `F32` / `Q8_0` | **`MXFP8`** Latent/Attn + `NVFP4` Shared | **`VTQ_T3`** (ragged `ffn_exp_ff`) | **`~168 GB`** | **2× RTX PRO 6000 192 GB Full-VRAM** |
| **P4 DeepSeek-V4.1 552B** | Raw HF / VTQ | `F32` / `BF16` | Raw HF `FP8 E4M3 + UE8M0 32×32` | Raw HF `MXFP4_BLK32` or **`VTQ_T3`** | `~154 GB` (VTQ_T3) | **2× RTX PRO 6000 192 GB (Engram 0-VRAM)** |

> **Converters**: `tools/blackwell/convert_hf_qwen4exp_blackwell.py` and `tools/blackwell/convert_hf_mistral5_blackwell.py` support all presets above, GPU `vtq_encoder` integration, and **Constant-RMS Norm Absorption** (`--absorb-norm`) for non-QAT BF16 checkpoints.

---

## Native 5th-Gen Blackwell Kernel Architecture (`0 B` Register Spills)

1. **P1/P2 — Qwen4-35B-A3B & Qwen3.8-Flash-Next 125.7B (`qwen4exp`)**
   - **Prefill**: 5th-gen `mma.sync.aligned.kind::mxf4nvf4.block_scale` (`m16n8k64`) for `GGML_NVFP4` (`scale_vec::4X.ue4m3`), `MXFP4` (`scale_vec::2X.ue8m0`, `BID∈{0,2}`), and `VX_NVFP4` (1-Term fast & 2-Term Residual Exact; on-the-fly in-CTA `pf_x4` quantizer with `2^-4` pre-scale), plus **Full-Rate MXFP8 (`m16n8k32.kind::mxf8f6f4`)** for `MXFP8` & `VTQ_T2..T5`.
   - **Decode / SpecTree (`B=16` `DFlash2`/`DMTP`/`@embedded MTP`)**: Zero-spill streaming-`x` 1-cycle `cvt.rn.f16x2.e2m1x2` grouped FP4 MoE (`hc3`) AND zero-bank-conflict `VtqSmemLut<VTYPE>` + `rot128_2x64_in_reg` grouped VTQ MoE (`k_bw_vtq_hc3_gu_swiglu_sm120` & `down`), supporting mixed `FP4+VTQ` pairs with zero Q8 activation loss.
   - **PCIe Gen5 & UMA Tuning**: `recommended_pull_ctas_for_cc` scales `k_pull` to `16` CTAs on RTX 5090 / PRO 6000, `12` on 5070 Ti / 5080, and `8` on DGX Spark GB10 (`227 GB/s` UMA ledger with zero VRAM/RAM double-counting).

2. **P3 — Mistral 5 Nano (95B) & Mistral 5 Flash (422B) (`mistral5`)**
   - **Flash-422B Ragged Experts**: Full per-expert `blk.L.ffn_exp_ff` (`I32[n_expert]`, dead-expert `0` skip, tightly packed VRAM & host slabs, GPU-side ragged resident bucketing).
   - **Native FP4, MXFP8 & VTQ**: `bw_m5_try_linear`, `bw_m5_try_moe_up`, and `bw_m5_try_moe_down` execute 5th-gen `m16n8k64` (FP4) & `m16n8k32` (MXFP8 & VTQ->MXFP8) Tensor Cores in prefill and zero-spill `e2m1x2` / `VtqSmemLut` in decode/SpecTree across both uniform Nano and ragged Flash-422B, while preserving `.fitq` FITQ 1.0, 7 KvModes, `kv_ram`, `LL128-F16`, and `mistral5_mtp`.
   - **Pack #5J / #5K-Live (`ReLU²` Exact-Zero + CPU/GPU Hybrid)**: Exploits measured `80.39%` exact-zero `ReLU²` activations via Neuron-Major `MXFP4_NM` ZeroSkip (`5.1×` less `W_dn` DDR5 reads), 100% coalesced 17B warp-tile GPU `NM` transpose (`gpu_vs_cpu=99.00 dB`), 4-neuron `cn=2..4` AVX-512 accumulation, auto multi-CCD `PIN=2` strided pinning, and `-49.1 GB` pinned-RAM `AsymT2Q2` mode (`VTQ_T2/T2P5` + `Q2opt_g128` active-neuron residual).
   - **Pack #5L (Lossless Offload-Aware Native MTP, `VX_M5_OFFLOAD_SPEC=1`)**: Unlocks compact group-32 **`Q8_0 → Q4` draft LM shortlist** (`1.61 GB → 170 MB`, `9.5×` less draft LM HBM traffic on Flash-422B while keeping full target verify), computes exact 1-pass GPU online softmax confidence (`sum_exp`, zero extra kernels/syncs, CUDA-Graph safe) to drive closed-loop **`OffloadSpecPolicy`** (`src/spec/offload_spec_policy.h`, online 2×2 WLS hardware verify slope + unbiased Robbins-Monro calibration) for per-token early-stop / `R=1` AR abort / dynamic `d=4..6` extension, caps Grammar Jump (`R ≤ 7`, eliminating `en_guided` 99.1 ms cold-expert spikes) & allows `d=0` on free-text grammar spans (fixing `ko_guided` AR regression), and tightens RaggedLRU verify promotion against rejected-draft cache pollution.

3. **P4 — DeepSeek-V4.1-Flash-1214 (552B) (`ds41`)**
   - **Dense / Attn / Shared / LM-Head (`FP8 E4M3 + UE8M0 32×32`)**: Full-rate 5th-gen `m16n8k32.kind::mxf8f6f4.scale_vec::1X` prefill + 1-cycle `cvt.rn.f16x2.e4m3x2` decode/SpecTree + zero-spill fused shared-expert Gate+Up+Clamped-SwiGLU.
   - **384 Routed + 128 DSpark Experts**:
     - Raw HF `MXFP4_BLK32`: 5th-gen `m16n8k64.scale_vec::2X.ue8m0` prefill + zero-spill 1-cycle `e2m1x2` decode/SpecTree (2 launches vs Volta's 4 Q8/Q14 launches).
     - `VTQ 1.0` QP (`VTQ_T2..T5`): Full-rate 5th-gen `m16n8k32.mxf8f6f4` MXFP8 TC prefill directly over DS4.1's `[M=8 × K=128]` Quadpair super-tiles (`k_bw_ds41_vtq_qp_mxfp8_gu/down_sm120`, 15.7 KiB SMEM, 0 spills!).
   - **Pack #DS5 (Lossless Offload-Aware TreeSpark + Zero-`tail_sync` GPU-Cold, `VXDS_OFFLOAD_SPEC=1`)**: Exports GPU-computed cumulative `st->log_prob[u]` (+64 B in existing pinned D2H, 0 extra syncs) for exact topological best-first **`OffloadSpecPolicy::prune_tree`** on both branching `TreeSpark` trees and linear chains (eliminating `en_prose` `0.95×` over-drafting and unlocking Suffix/Grammar Jump when trees prune linear), replaces per-layer blocking `cudaStreamSynchronize(h2d_stream_)` in `run_deferred_gpu_cold()` with cross-layer async double-buffered staging (`~18–20 ms/40L` stall removed across AR & spec!), and restricts low-residency S3-FIFO VRAM promotion to guaranteed-committed root row `m == 0`.

---

## Environment Toggles

| Variable | Default | Purpose |
|---|---:|---|
| `VX_BW_FP4_PF` | `1` | Enable/disable Blackwell 5th-gen FP4 prefill GEMM (`qwen4exp`) |
| `VX_BW_FP4_HC3` | `1` | Enable/disable Blackwell native FP4 / VTQ grouped MoE decode (`hc3`) |
| `VX_BW_VTQ_MXFP8_PF` | `1` | Enable/disable Blackwell full-rate MXFP8 `VTQ 1.0` prefill |
| `VX_BW_M5_FP4` | `1` | Enable/disable Blackwell native FP4/MXFP8/VTQ Mistral 5 linear & Latent MoE |
| `VX_BW_DS41` | `1` | Enable/disable Blackwell native MXFP8, MXFP4 & VTQ-MXFP8 DeepSeek-V4.1 kernels |
| `VX_M5_NM_DOWN` | `0` | Pack #5J-A / #5K-Live: Neuron-Major `MXFP4_NM` Exact `ReLU²` ZeroSkip (`80.39%` exact zero, `5.1×` less `W_dn` DDR5 traffic; wins on MTP/C16 and BW-limited CPUs) |
| `VX_M5_ASYM_T2Q2` | `0` | Pack #5J-B: Asymmetric `VTQ_T2/T2P5` (`VX_M5_ASYM_UP_TIER=t2\|t2p5`) + `Q2opt_g128` active-neuron residual (`VX_M5_UP_RES_PCT=15`) + `MXFP4_NM` (`-49.1 GB` pinned RAM on Flash-422B) |
| `VX_M5_CPU_PIN` | `auto` (`2` server / `1` hybrid) | CPU MoE thread pinning (`2`: strided across all CCDs/NUMA, `1`: compact, `0`: OS scheduler) |
| `VX_M5_SPARSITY_PROF` | `0` | Log exact `ReLU²` zero %, `W_dn` skip %, and `Q2opt` refinement % telemetry |
| `VX_M5_OFFLOAD_SPEC` | `1` | Pack #5L: Closed-loop `OffloadSpecPolicy` for Mistral 5 MTP (zero-sync GPU softmax early-stop/extension, Grammar-Jump/Suffix offload cap, `d=0` prose abort; `0` disables; auto-off in `exact`/`reproducible`) |
| `VXDS_OFFLOAD_SPEC` | `1` | Pack #DS5: Closed-loop `OffloadSpecPolicy` exact `TreeSpark` `log_prob` pruner & Suffix/Grammar offload cap for DeepSeek-V4.1 (`0` disables; auto-off when explicit `VXDS_DSPARK_MIN_DRAFT`/`MIN_CONF` overrides are set) |
