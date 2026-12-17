# Breaking 1,002.26 tok/s Single-Stream Decode & 10,148.6 tok/s 4K Pure Prefill on 2017 NVIDIA Tesla V100 (`sm_70`, `VTQ-5.1bpw`)

**English** · [한국어](SHOWCASE_QWEN4_1000TOK_V100.ko.md) · [Back to README](../README.md)

> - **Flagship Model**: `Qwen4-35B-A3B-KO` **`VTQ-5.1bpw`** (`100% ALL-VRAM` experts, `0 B` PCIe offload, `--max-tokens 256` fixed)
> - **Single-Stream (`C = 1`) Peak (`volta-doctor` Zero-Flash Clock-Tuned within Factory `300 W` TDP)**: **`1,002.26 tok/s`** (`Median 1,002.20 tok/s`, 3/3 consecutive measured reps `[1,002.26, 1,001.15, 1,002.20] tok/s`, `E[τ] = 11.59`, `TTFT = 62.0 ms`, `ECC DBE = 0`)
> - **100% Strict Lossless (`C = 1`, `--no-relax`, 1:1 `sample_token_ids` parity vs `--draft 0` target)**: **`886.28 tok/s`** (`EN Code`, `E[τ] = 8.32`) · **`872.72 tok/s`** (`KO Structured`, `E[τ] = 9.11`)
> - **`T = 0.7` Strict Lossless Sampling (`C = 1`, `--no-relax`)**: **`804.50 tok/s`** (`KO Structured`, `E[τ] = 9.33`) · **`768.62 tok/s`** (`EN Structured`) · **`763.28 tok/s`** (`EN Code`)
> - **100% Pure Factory Stock (`300 W` Default TDP, `877.5 MHz` HBM2, `<= 1,530 MHz` Stock SM)**: **`797.67 tok/s`** (`4+2` Default `EN Code`, `E[τ] = 10.52`) · **`748.34 tok/s`** (`4+1` `--no-relax` Strict Lossless `EN Code`) · **`745.71 tok/s`** (`4+2` `--no-relax` Strict Lossless `EN Code`) · **`9,297.7 tok/s`** (`4K` Pure Prefill)
> - **Pure Prefill (`vx-prefill`, `4× V100 TP-EP-4`, `--opt-in pf_hi`)**: **`10,148.6 tok/s`** (`4K`, `0.404 s`) · **`8,699.7 tok/s`** (`16K`, `1.883 s`) · **`8,537.0 tok/s`** (`32K`, `3.838 s`, `H2D = 0 B`)
>
> **`v0.3.7` note**: On the same clock-tuned `4+2` NDIV map, the English-specialized `EN-DFlash2-B16` with legacy timing env + `VX_COMMIT_SYNC=0` + `γ_relax=0.68` + KO 64K vocab reached **`1,005.24 tok/s`** peak (`22` windows, `E[τ] = 11.59`) on `EN Code`, with bimodal `22/26`-window trajectories and a GPU 3 SBE increment (automatic NDIV `80 → 79`); factory-stock/safe-table clocks remain recommended for daily use. See [docs/BENCHMARKS.md](BENCHMARKS.md) §3 for the full diagnostic.

<p align="center">
  <img src="../assets/voltaxceed_qwen4_1000tok_live.gif" alt="VoltaXceed Live 1,000+ tok/s Decode on Tesla V100" width="92%" />
</p>

<p align="center">
  <img src="../assets/voltaxceed_qwen4_vtq51_1000tok_mobile.png" alt="VoltaXceed Qwen4-35B-A3B-KO VTQ-5.1bpw 1,002.26 tok/s Mobile Summary" width="58%" />
</p>

---

## 1. Why Volta (`sm_70`) Needs a Dedicated Engine & Codec

NVIDIA's 2017 **Tesla V100 (`GV100`, `sm_70`)** still offers `900 GB/s` of HBM2 bandwidth and `125 TFLOPS` of Tensor Core throughput per card (`300 GB/s` bidirectional NVLink 2.0 on SXM2), yet modern general-purpose LLM stacks leave most of its silicon idle:

1. **Upstream Ecosystem Deprecation**: CUDA 13.x and NVIDIA's open kernel modules (`R590+`) dropped `sm_70` compilation/support, while mainstream serving kernels (FlashAttention-2, Marlin, FP8, `mma.sync.aligned.m16n8k16`) require Ampere `sm_80+` or Hopper `sm_90+`.
2. **Volta's Unique `HMMA.884` Physical Register Layout**: Unlike `sm_80+` `m16n8k16`, Volta's first-generation Tensor Cores execute `mma.sync.aligned.m8n8k4` (`HMMA.884`) across quadpair threads. Standard GGUF formats must first dequantize weights in software/shared memory before feeding GEMV/GEMM. **[VTQ 1.0](https://github.com/wjsghk7664/VTQ)** packs `8×128` lattice blocks in Volta's exact `HMMA.884` quadpair register order (`0-ULP` Direct-`HMMA` parity on `Qwen4-35B-A3B` `n_ff = 512`, `0 B` weight SMEM staging).
3. **1-Stage `3-Peer` NVLink2 `LL16` AllReduce**: Replaces multi-barrier general collective calls with a single-stage `288`-thread `LL16` peer-load kernel across the 4-GPU NVLink2 mesh, cutting per-layer `TP-EP-4` synchronization latency to microseconds.
4. **Dual-GPU `DFlash2-B16` Asynchronous Bonus-Token Lookahead**: Dedicating `2× V100` (`GPU 4` + `GPU 5`) to pre-draft speculative `16`-token blocks in parallel with `4× V100 TP-EP-4` target verification hides drafter latency and pushes mean accepted tokens per verify round to **`E[τ] = 11.59`** (`8.32–9.33` in 100% strict lossless `--no-relax`).

### Open-Source Ecosystem Components

| Component | Role | Repository / Link |
| :--- | :--- | :--- |
| **VoltaXceed (`v0.3.4`)** | Standalone C++20/CUDA inference engine dedicated to NVIDIA Volta (`sm_70`: Tesla V100 & Titan V) with `TP-EP`, 3-tier `VRAM/RAM/SSD` offload, and Dual-GPU `DFlash2-B16` lookahead | [github.com/wjsghk7664/VoltaXceed](https://github.com/wjsghk7664/VoltaXceed) |
| **VTQ 1.0 (`v1.0.0`)** | Clean-room Volta (`sm_70`) `8×128` Quadpair Tensor-Core Lattice Quantization codec & multi-GPU GGUF v3 converter (`VTQ_T2..T5`, Apache-2.0) | [github.com/wjsghk7664/VTQ](https://github.com/wjsghk7664/VTQ) |
| **VTQ-5.1bpw Model** | Pre-quantized `Qwen4-35B-A3B-KO` GGUF v3 weights (`VTQ_T5` `5.1 bpw`, self-contained with `11.52 GB` `PLE` shard; full `2.2 ~ 5.1 bpw` suite available via `vx pull`) | [huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw) |
| **DFlash2-B16 Drafter** | Distilled 5-layer Block-16 (`rows = 16`) `Qwen4-35B-A3B` KO+EN speculative drafter (`790 MB`, Apache-2.0) | [huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16) |
| **volta-doctor (`v0.1.1`)** | Zero-flash Soft-vBIOS boost unlock (`1,912 MHz` SM ceiling within stock `300 W` TDP & stock VFE voltage), per-card Zero-SBE HBM2 silicon-yield cliff prober, and real-time thermal/ECC watchdog | [github.com/wjsghk7664/volta-doctor](https://github.com/wjsghk7664/volta-doctor) |

---

## 2. Honest Hardware & Environment Disclosure

Every hardware, clock, power, cooling, and acceptance parameter is disclosed below so results can be evaluated fairly and reproduced reliably.

### Hardware & `4 + 2` 6-GPU Topology (`6× NVIDIA Tesla V100-SXM2-16GB`)
- **Host System**: Dual-socket `AMD EPYC` (`1.0 TiB` DDR4 ECC RAM), GPUs attached to **NUMA Node 5** (`physical cores 40..47`).
- **Model Residency (`100% ALL-VRAM` Experts, `0 B` PCIe Offload)**:
  - `Qwen4-35B-A3B-KO` quantized with **`VTQ-5.1bpw`** (`5.16 GB` experts/card): `100%` of MoE experts + dense weights + KV/GDN state reside in V100 HBM2 (`6.24 GB`/card at `C = 1`, `expert_misses = 0`).
  - `PLE` (`11.52 GB` `IQ4_NL` per-layer embedding lookup table, bundled as shard `00003-of-00003`) is `mmap`-resident in host DDR4 RAM page cache.
- **`4 + 2` Single-Stream Lookahead Topology**:
  - **Target (`4× V100-SXM2-16GB` NVLink2 `TP-EP-4`)**: `2,560` expert slices/card, `VTQ` Direct-`HMMA.884` register-codebook kernels, and `3-peer` NVLink2 `LL16` AllReduce (enabled automatically out of the box when a 4-GPU NVLink2 mesh is detected).
  - **Speculative Drafter (`2× V100-SXM2-16GB` Dual-GPU `DFlash2-B16`)**: `worker0` (GPU 4) + asynchronous bonus-token lookahead `worker2` (GPU 5), pre-drafting the next `16`-token block in parallel while the 4 target V100s verify the current window.
  - **Exclusive Physical CPU Core Isolation**: `numactl --physcpubind=40,41,42,43,44,45 --preferred=5` (`6` physical Zen2 cores for `main + scheduler + 4× TP-EP` threads) + `VX_DFLASH2_WORKER_CPU=46` and `VX_DFLASH2_WORKER2_CPU=47` (`2` physical cores exclusive to `worker0` & `worker2`).

### Factory `300 W` TDP, Clocks & Thermal/ECC Safety (`Pure Factory Stock` vs `volta-doctor`)
- **Factory Stock `300 W` Power Budget (`0 W` Over Factory TDP)**:
  - **Tesla V100-SXM2's factory default TDP (`power.default_limit`) is `300.00 W`**. Both our pure factory-stock baseline and our `1,002.26 tok/s` `volta-doctor` showcase run **strictly within the factory `300 W` TDP (`0%` power-limit increase above factory spec, 100% stock VFE voltage curve, `0%` power throttling)**.
- **Per-Card Clocks (`ECC DBE = 0` verified across all runs)**:
  - **100% Pure Factory Stock**: `300 W` TDP, `877.5 MHz` HBM2 (`NDIV = 65`), `<= 1,530 MHz` stock SM boost across all 6 GPUs.
  - **`volta-doctor` Zero-Flash Clock-Tuned (`C = 1` Decode, `6.24 GB`/card, 1-step cushion below each card's Zero-SBE cliff)**: `300 W` stock TDP, `1,912 MHz` Soft-vBIOS SM ceiling, HBM2 `[1053.0, 1093.5, 1080.0, 1080.0, 1093.5, 1107.0] MHz` (`NDIV = [78, 81, 80, 80, 81, 82]`), `27–53°C`, `ECC DBE = 0`.
  - **`volta-doctor` Zero-Flash Clock-Tuned (`vx-prefill` up to `32K` context, 2-step Full-VRAM safe guard-band)**: `300 W` stock TDP, HBM2 `[1053.0, 1026.0, 1026.0, 1053.0, 1053.0, 1080.0] MHz` (`NDIV = [78, 76, 76, 78, 78, 80]`), `29–62°C`, `ECC DBE = 0`.
- **Benchmark Protocol**:
  - Standard `sparkDash` (English) & `sparkDash-KO` (Korean 1:1 matched difficulty) single-stream suites (`--max-tokens 256`, `--ctx 4096`, `--reps 4` = `1` warmup excluded + **Best-of-3** & Median reported), with Free JSON (`json_c1.json`) and Schema-Guided JSON (`json_guided_c1.json`) separated.
  - **Acceptance Modes Clearly Separated**:
    1. **Default Mode (`T = 0.0`)**: Default quality-gated relaxed speculative acceptance (`relax_r = 0.30` on code/structured/JSON, `relax_r_prose = 0.10` on prose).
    2. **100% Strict Lossless (`T = 0.0` & `T = 0.7`, `--no-relax`)**: Mathematically lossless greedy parity (`T = 0.0`, exact `256/256` token-ID match against non-speculative `--draft 0` target decoding) and lossless rejection-sampling target-distribution preservation (`T = 0.7`).

---

## 3. Verified Benchmark Results (`VTQ-5.1bpw`)

### 3.0 Pure Factory Stock (`300 W` / `877.5 MHz` HBM2 / `<= 1,530 MHz` SM) vs `volta-doctor` Clock-Tuned (`300 W`)

| Configuration (`6×` / `5×` V100-SXM2-16GB, `300.00 W` Factory TDP, `ECC DBE = 0`) | Clocks (`HBM2` / `SM Max`) | `EN Code` Default (`T=0.0`) | `EN Code` 100% Strict Lossless (`--no-relax`) | `EN Structured` 100% Strict Lossless (`--no-relax`) | `4K` Pure Prefill (`--opt-in pf_hi`) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **100% Pure Factory Stock (`4+1` Aux Drafter)** | `877.5 MHz` / `1,530 MHz` | — | **`748.34 tok/s`** | **`737.02 tok/s`** *(med `732.49`, `E[τ]=9.04`)* | **`9,297.7 tok/s`** (`0.441 s`) |
| **100% Pure Factory Stock (`4+2` Dual-Drafter Lookahead)** | `877.5 MHz` / `1,530 MHz` | **`797.67 tok/s`** *(med `745.13`, `E[τ]=10.52`)* | **`745.71 tok/s`** *(med `700.90`, `E[τ]=9.72`)* | **`698.91 tok/s`** *(med `694.19`)* | **`9,297.7 tok/s`** (`0.441 s`) |
| **`volta-doctor` Zero-Flash Clock-Tuned (`4+2`, Same `300 W` TDP)** | `1,053–1,107 MHz` / `1,912 MHz` | **`1,002.26 tok/s`** *(med `1,002.20`, `E[τ]=11.59`, `+25.6%`)* | **`886.28 tok/s`** *(med `860.27`, `E[τ]=8.32`)* | **`823.22 tok/s`** *(med `816.52`, `E[τ]=8.69`)* | **`10,148.6 tok/s`** (`0.404 s`) |

### 3.1 Full 10-Domain Single-Stream Decode (`C = 1`, `VTQ-5.1bpw`, `volta-doctor` `300 W`, `--max-tokens 256`, Best-of-3)

| Domain | Prompt Set | Default (`T=0.0`, `R=0.30/0.10`) | `E[τ]` | 100% Strict Lossless (`T=0.0`, `--no-relax`) | `E[τ]` | `T=0.7` Strict Lossless (`--no-relax`) | `E[τ]` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **EN Code (`binary_search`)** | `sparkDash` | **`1,002.26 tok/s`** *(med `1,002.20`)* | **`11.59`** | **`886.28 tok/s`** *(med `860.27`)* | `8.32` | **`763.28 tok/s`** | `7.08` |
| **EN Structured (`1→200`)** | `sparkDash` | **`854.08 tok/s`** *(med `848.40`)* | `8.90` | **`823.22 tok/s`** *(med `816.52`)* | `8.69` | **`768.62 tok/s`** | `8.90` |
| **EN JSON (Free)** | `sparkDash` | **`546.55 tok/s`** *(med `538.81`)* | `5.17` | **`565.57 tok/s`** *(med `527.91`)* | `5.17` | **`466.86 tok/s`** | `4.61` |
| **EN JSON (Schema-Guided)** | `sparkDash` | **`418.69 tok/s`** *(med `375.95`)* | `4.75` | **`429.24 tok/s`** *(med `370.14`)* | `4.78` | **`401.23 tok/s`** | `4.72` |
| **EN Prose (Hash-Map)** | `sparkDash` | **`424.14 tok/s`** *(med `411.12`)* | `3.59` | **`332.02 tok/s`** *(med `329.16`)* | `2.84` | **`317.15 tok/s`** | `2.82` |
| **KO Structured (`1→200`)** | `sparkDash-KO` | **`854.63 tok/s`** *(med `851.35`)* | `9.11` | **`872.72 tok/s`** *(med `858.81`)* | **`9.11`** | **`804.50 tok/s`** | **`9.33`** |
| **KO Code (`binary_search`)** | `sparkDash-KO` | **`826.13 tok/s`** *(med `754.05`)* | `8.90` | **`777.99 tok/s`** *(med `763.94`)* | `8.69` | **`673.80 tok/s`** | `7.22` |
| **KO JSON (Free)** | `sparkDash-KO` | **`603.15 tok/s`** *(med `602.28`)* | `6.22` | **`500.79 tok/s`** *(med `486.00`)* | `4.78` | **`606.27 tok/s`** | `6.38` |
| **KO JSON (Schema-Guided)** | `sparkDash-KO` | **`409.92 tok/s`** *(med `366.91`)* | `4.81` | **`392.58 tok/s`** *(med `391.51`)* | `4.87` | **`423.12 tok/s`** | `5.31` |
| **KO Prose (Hash-Map)** | `sparkDash-KO` | **`348.61 tok/s`** *(med `343.86`)* | `3.14` | **`320.41 tok/s`** *(med `315.36`)* | `2.85` | **`309.68 tok/s`** | `2.92` |

> **All 3 Consecutive Measured Reps on `VTQ-5.1bpw` `EN Code` (`256` tokens, warmup excluded)**: **`1,002.26 / 1,001.15 / 1,002.20 tok/s`** (`Median 1,002.20 tok/s`, `22` verify windows, `min TTFT = 62.0 ms`, `ECC DBE = 0`).

---

### 3.2 Pure Prefill Throughput (`vx-prefill`, `VTQ-5.1bpw`, `4× V100 TP-EP-4`, `--opt-in pf_hi`, `H2D = 0 B`)

| Context Tokens | `VTQ-5.1bpw` Best-of-3 (`Median`) | Elapsed Time | Host-to-Device Offload |
| :--- | ---: | ---: | :--- |
| **`4K` (`4,096` tokens)** | **`10,148.6 tok/s`** *(`9,652.0`)* | **`0.404 s`** | `0.00 GB` (`100% VRAM`) |
| **`16K` (`16,384` tokens)** | **`8,699.7 tok/s`** *(`8,560.6`)* | **`1.883 s`** | `0.00 GB` (`100% VRAM`) |
| **`32K` (`32,768` tokens)** | **`8,537.0 tok/s`** *(`8,533.3`)* | **`3.838 s`** | `0.00 GB` (`100% VRAM`) |

---

## 4. Exact Step-by-Step Reproduction Recipe

### Step 1 — Build `VoltaXceed` & Pull `VTQ-5.1bpw` + `DFlash2-B16`
```bash
# 1. Build VoltaXceed for sm_70 (Volta, CUDA 12.8 / 12.9)
cmake -S . -B build-volta -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-volta --target vx vx-prefill -j

# 2. Pull Qwen4-35B-A3B-KO VTQ-5.1bpw (all 3 GGUF shards incl. 11.52 GB PLE) and Block-16 DFlash2
./build-volta/vx pull qwen4-vtq-5.1bpw --dir ./models/VTQ-5.1bpw --yes
./build-volta/vx pull qwen4-dflash2-b16 --dir ./models/DFlash2-B16 --yes

# 3. Generate 16K & 32K long-context prefill token files (`ctx_4k.tok` is committed in the repo)
python3 ./benchmarks/prompts/qwen4_35b/gen_long_ctx.py
```

### Step 2 — (Optional) Apply [`volta-doctor`](https://github.com/wjsghk7664/volta-doctor) Per-Card Zero-SBE Clock Tuning
> Skip Step 2 to measure 100% factory stock (`300 W` SXM2 default TDP, `877.5 MHz` HBM2). If applying `volta-doctor`, **always probe your own cards' Zero-SBE HBM2 silicon cliff first** and keep the real-time thermal/ECC watchdog active.

```bash
# Install volta-doctor (pure Python stdlib, zero SPI flash writes — fully volatile)
git clone https://github.com/wjsghk7664/volta-doctor.git
sudo pip3 install --no-build-isolation ./volta-doctor

# 1. Audit GPU health and probe each card's Zero-SBE HBM2 cliff (writes /etc/volta-doctor/hbm.conf)
sudo volta-doctor check
for bdf in $(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader); do
  sudo volta-doctor probe cliff --card "$bdf" --write-conf
done

# 2. Apply Tier-1 Soft-vBIOS (1912 MHz SM ceiling within stock 300 W SXM2 TDP), app clocks & Zero-SBE HBM2 clocks
sudo volta-doctor apply vbios --save-cache
sudo volta-doctor apply app-clock
sudo volta-doctor apply hbm

# 3. Run real-time thermal & Zero-SBE ECC watchdog in a separate terminal (or persist via `sudo volta-doctor install`)
sudo volta-doctor guard
```

### Step 3 — Run `C = 1` Single-Stream Decode & Pure Prefill (`VTQ-5.1bpw`)
*(Out-of-the-box `v0.3.4` defaults automatically enable `VTQ` Direct-`HMMA.884` kernels, `3-peer` NVLink2 `LL16` AllReduce, `VX_DFLASH2_BLOCK=16`, and Dual-GPU solo lookahead — zero `VX_VTQ_*` env tuning required.)*

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=2,3,4,5,1,0          # 0..3 = 4x V100 NVLink2 TP-EP-4, 4 & 5 = Dual V100 DFlash2-B16
export VX_DFLASH2_MODEL=./models/DFlash2-B16
export VX_DFLASH2_VOCAB=./assets/qwen4_ko_vocab64k_ids.txt
export VX_DFLASH2_DEVICE=4
export VX_DFLASH2_DEVICE2=5
export VX_DFLASH2_WORKER_CPU=46                  # Adjust CPU core IDs to match `./build-volta/vx probe` NUMA node
export VX_DFLASH2_WORKER2_CPU=47

# 1. C=1 Single-Stream Peak on VTQ-5.1bpw (omit --opt-in pf_hi for 0-ULP C=1 trajectory)
numactl --physcpubind=40,41,42,43,44,45 --preferred=5 \
  ./build-volta/vx bench ./models/VTQ-5.1bpw/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf \
  --stages 0,1,2,3 --parallel tp_ep \
  --set ./benchmarks/prompts/qwen4_35b/sparkdash/code_c1.json --each-item \
  --n 1 --slots 1 --rows 16 --ctx 4096 \
  --reps 4 --max-tokens 256 --no-think --no-reuse \
  --out ./c1_1000tok_result.json
# Add `--no-relax` for 100% Strict Lossless greedy mode (`886.28 tok/s`),
# or `--temperature 0.7 --no-relax` for lossless rejection sampling (`763.28 tok/s` EN Code / `804.50 tok/s` KO Struct).

# Verify exact 256/256 greedy token-ID parity between DFlash2 (`--no-relax`) and non-speculative `--draft 0`:
#   omit `--each-item` and run once with `--no-relax --reps 1 --out ./c1_dflash2_lossless.json`
#   and once with `VX_DFLASH2_MODEL="" ... --draft 0 --no-relax --reps 1 --out ./c1_target_ref.json`, then:
#   python3 -c 'import json; a=json.load(open("c1_dflash2_lossless.json"))["runs"][0]["requests"][0]["sample_token_ids"]; b=json.load(open("c1_target_ref.json"))["runs"][0]["requests"][0]["sample_token_ids"]; assert a==b and len(a)==256, (len(a),len(b)); print("PASS: 256/256 token IDs identical")'

# 2. Pure Prefill on VTQ-5.1bpw (4K: 10,148.6 tok/s · 16K: 8,699.7 tok/s · 32K: 8,537.0 tok/s, separated from TTFT)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2,3,4,5 \
numactl --cpunodebind=5 --preferred=5 \
  ./build-volta/vx-prefill prefill ./models/VTQ-5.1bpw/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf \
  --stages 0,1,2,3 --parallel tp_ep --opt-in pf_hi \
  --prompts ./benchmarks/prompts/qwen4_35b/ctx_4k.tok,./benchmarks/prompts/qwen4_35b/ctx_16k.tok,./benchmarks/prompts/qwen4_35b/ctx_32k.tok \
  --max-requests 1 --max-context 33792 --bench 4

# 3. (Optional) Restore factory stock HBM2 & application clocks while keeping factory 300 W SXM2 TDP
sudo volta-doctor restore hbm
sudo nvidia-smi -rac
```
