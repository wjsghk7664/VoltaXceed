# Companion Models, Drafters & 3-Tier Memory Regimes

VoltaXceed runs **Qwen3.8-Flash-Next** GGUF v2/v3 shards (`general.architecture == "qwen4exp"` only; other GGUF architectures are rejected with an explicit error) across all 38 supported formats (`1.5–16 bpw`), including calibration-free GGUF-native **FITQ-128** (`FITQ_T2..T5`), custom non-linear **NL3 / NL4**, and standard `llama.cpp` GGUF formats (`IQ3_*`, `IQ4_XS`/`IQ4_NL`, `Q4_K..Q8_0`, `BF16`/`F16`).

---

## 1. Published Model & Drafter Catalog (`Hugging Face: karwin7664`)

### A. Calibration-Free GGUF-Native FITQ-128 Ladder (`2.2 → 5.1 bpw`, Zero Imatrix)
All 7 tiers retain the 7 dense projections (`2.8B`) in near-lossless `Q8_0` and routers in `BF16`, encode MoE routed experts in `FITQ_T2..FITQ_T5` (`58..63`), bundle universal `mtp.vxd` (`1.89 GB`), and pair with the shared `28.80 GB` RAM-resident `IQ4_NL` PLE shard. Requires VoltaXceed (`>= v0.1.8` / `main`). Repository names reflect the routed-expert MoE bitrate, while `Core Size (bpw)` reports the total effective bpw including dense `Q8_0` projections and `BF16` routers.

| Hugging Face Repository (`karwin7664`) | Core Size (`bpw`) | MoE Recipe (`SQNR`) | `KL_mean` vs `Q8_0` | Recommended VRAM Tier |
|---|---:|---|---:|---|
| [VX-P6-Uncensored-FITQ-2.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-2.2bpw) | `37.43 GB` (`2.38`) | `FITQ_T2` (`10.48 dB`) | `0.03682` | `48 GB` (`3×16 GB` w/ >10 GB KV headroom) |
| [VX-P6-Uncensored-FITQ-2.8bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-2.8bpw) | `47.50 GB` (`3.02`) | `FITQ_T2P5 / T3` (`13.1/15.9 dB`) | `0.03070` | `64 GB` (`4×16 GB`, `2×32 GB`) |
| **[VX-P6-Uncensored-FITQ-3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.4bpw)** | `55.04 GB` (`3.50`) | `FITQ_T3 / T3P5` (`15.9/19.2 dB`) | **`0.01124`** | **`64 GB` Quality Flagship (`128K f16 KV` on `4×16 GB`)** |
| [VX-P6-Uncensored-FITQ-3.7bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.7bpw) | `60.08 GB` (`3.82`) | `FITQ_T3P5` (`19.18 dB`) | `0.01176` | `64–80 GB` |
| [VX-P6-Uncensored-FITQ-4.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-4.2bpw) | `67.63 GB` (`4.30`) | `FITQ_T4` (`22.24 dB`) | `0.00731` | `80 GB` (`5×16 GB`, `3×32 GB`) |
| [VX-P6-Uncensored-FITQ-4.5bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-4.5bpw) | `72.66 GB` (`4.62`) | `FITQ_T4 / T5` (`22.2/28.0 dB`) | `0.00569` | `80–96 GB` |
| [VX-P6-Uncensored-FITQ-5.1bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-5.1bpw) | `82.73 GB` (`5.26`) | `FITQ_T5` (`27.95 dB`) | `0.00623` | `96 GB` (`6×16 GB`, `3×32 GB`) |

### B. 300K-Calibrated `NL3` / `NL4` & Standard `llama.cpp`-Compatible GGUF Catalog

| Hugging Face Repository (`karwin7664`) | Bit-Width & Recipe (`+ 28.8 GB` RAM PLE) | Target VRAM Tier | Engine Compatibility |
|---|---|---|---|
| [VX-P6-NL3-XXS](https://huggingface.co/karwin7664/VX-P6-NL3-XXS) *(Base)* · [VX-P6-Uncensored-NL3-XXS](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-XXS) | `2.96 bpw` (`46.5 GB`) — `NL3_32` compact 3-bit | `48 GB` (`3×16 GB`, `16+32 GB`) | VoltaXceed (`NL3_32`) |
| [VX-P6-NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-NL3-CNY256) *(Base)* · [VX-P6-Uncensored-NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-CNY256) | `3.55 bpw` (`55.5 GB`) — `NL3_32`/`NL3_8` Hessian 3-bit | `64 GB` (`4×16 GB`, `16+16+32 GB`, `2×32 GB`) | VoltaXceed (`NL3_*`) |
| [VX-P6-Uncensored-T4-IQ4XS-IQ4NL](https://huggingface.co/karwin7664/VX-P6-Uncensored-T4-IQ4XS-IQ4NL) | `4.36 bpw` (`70.6 GB`) — `IQ4_XS` gate/up + `IQ4_NL` down | `80 GB+` (`5×16 GB`, `3×32 GB`) | **VoltaXceed + standard `llama.cpp`** |
| [VX-P6-Uncensored-NL4](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL4) | `4.36 bpw` (`71.3 GB`) — `NL4_16` gate/up + `IQ4_NL` down | `80 GB+` (`5×16 GB`, `3×32 GB`) | VoltaXceed (`NL4_16`) |
| [VX-P6-Uncensored-T5-Q5K-Q51](https://huggingface.co/karwin7664/VX-P6-Uncensored-T5-Q5K-Q51) | `5.72 bpw` (`90.8 GB`) — `Q5_K` gate/up + `Q5_1` down | `96–128 GB` (`6×16 GB`, `4×32 GB`) or offload | **VoltaXceed + standard `llama.cpp`** |
| [VX-P6-Uncensored-T6-Q6K-Q80](https://huggingface.co/karwin7664/VX-P6-Uncensored-T6-Q6K-Q80) | `7.21 bpw` (`114.2 GB`) — `Q6_K` gate/up + `Q8_0` down | `128 GB+` (`4×32 GB`) or offload | **VoltaXceed + standard `llama.cpp`** |
| [VX-P6-Uncensored-Q8_0](https://huggingface.co/karwin7664/VX-P6-Uncensored-Q8_0) | `8.50 bpw` (`133.7 GB`) — `Q8_0` sharded `<20 GB/shard` | `160 GB+` or `64–96 GB` RAM offload | **VoltaXceed + standard `llama.cpp`** |
| Native `BF16` / `F16` *(Engine-Supported)* | `16.0 bpw` (`251.5 GB`) — full 16-bit weights | `256 GB+` or `64 GB` VRAM + `>= 320 GB` RAM | **VoltaXceed + standard `llama.cpp`** |

> **Why `ffn_down_exps` Uses 32-Element Blocks (`IQ4_NL` / `Q5_1` / `Q8_0` / `BF16`)**: In `qwen4exp`, `d.ff = 640` is not divisible by `256` (`640 % 256 = 128`). Standard 256-element K-quants apply to `gate`/`up` (`K = 2560`), while `down` (`K = 640`) uses 32-element block formats (or 128-element `FITQ-128`, since `640 = 5 × 128`).

### C. Speculative Drafters
- **Universal 1-Layer MTP (`mtp.vxd`, `1.89 GB`)**: Bundled in every `karwin7664` repo above (`~0.48 GB/GPU` under `TP-4`, zero extra GPUs, auto-detected in the model directory).
- **[karwin7664/vx-p6-ko-dflash2-gen3](https://huggingface.co/karwin7664/vx-p6-ko-dflash2-gen3)** (`1.20 GB`): Optional 5-layer DFlash2 Block-16 drafter for a `4+1` auxiliary V100 (`IQ4_XS` or `Q8_0` `token_embd`).
- **[karwin7664/vx-p6-ko-dmtp](https://huggingface.co/karwin7664/vx-p6-ko-dmtp)** (`1.20 GB`, experimental): Optional 5-layer `T1`-conditioned DMTP Block-8 drafter for a `4+1` auxiliary V100 (`N=1..8`, S4 5-layer tap capture, auto-detected via `VX_DFLASH2_MODEL`, supports `IQ4_XS` and `Q8_0` `token_embd`).

---

## 2. Building `mtp.vxd` for Third-Party `qwen4exp` GGUFs

If your GGUF directory does not already include `mtp.vxd`, download the 31 BF16 MTP tensors (`~5.21 GB`, pinned `de4b8e4d` SHA-256 verified) and convert:

```bash
./build-volta/vx fetch-mtp ./mtp_raw [--yes] [--conns 4]
./build-volta/vx-spec convert --mtp ./mtp_raw --model /path/to/Qwen3.8-Flash-Next.gguf --out mtp.vxd
```

Drafter lookup order: `--drafter <file.vxd>` → `VX_DRAFTER` → `mtp.vxd`, `qwen38fn_mtp.vxd`, `qwen38fn-mtp-q8dense-iq4nl-q4khead.vxd` in the model directory.

---

## 3. 3-Tier Memory Regimes & Bundled Assets

- **`V` (All-VRAM)**: Aggregate V100 VRAM fits all routed experts + dense layers + KV cache (`0` misses).
- **`VR` (VRAM + Pinned Host RAM)**: Single or multi-V100 paired with pinned NUMA host RAM (pinned via `cudaHostRegister`, with automatic 256 MB chunked `cudaHostAlloc` fallback).
- **`VRS` (VRAM + RAM + NVMe/SATA SSD)**: Low-RAM setups streaming cold experts via Linux `io_uring` (with automatic `pread` fallback under `seccomp`). Live SSD offloading rejects rotational HDDs unless `--allow-hdd` is explicitly passed.
- **Default Serving Slots × Context**: Automatically sized by VRAM tier (`< 7 GB -> 1×4096`, `7..13 GB -> 2×4096`, `>= 13 GB -> up to 8×8192`; override with `--slots` and `--ctx`).
- **Bundled Assets**: `assets/qwen38fn_popularity.txt` and `assets/qwen38fn_vocab64k_ids.txt` are auto-detected from the build or `cmake --install` prefix (`share/voltaxceed/assets/`). Set `VX_ASSETS_DIR` if relocating standalone binaries.
