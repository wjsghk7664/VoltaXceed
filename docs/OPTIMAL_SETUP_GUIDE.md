# Real-World Optimal Inference Guide for NVIDIA Volta (`sm_70`)

**English** · [한국어](OPTIMAL_SETUP_GUIDE.ko.md) · [Back to README](../README.md)

> **Purpose**: Practical, copy-paste-ready combinations distilled from empirical `1×` to `6×` Tesla V100 (`16 GB` / `32 GB`, PCIe & NVLink2) measurements.
>
> - **Formats & Parallelism**: Quantization (`VTQ` vs `FITQ` vs `NL3`) and multi-GPU splits (`TP-EP` vs `PP` vs `Multi-Replica`).
>
> - **Drafters & Runtime**: Speculative drafters (`DFlash2-B16` vs `DMTP-v4` vs `@embedded` MTP), acceptance/sampling modes, and system tuning.

---

## 1. Quick Decision Matrix by Hardware Topology

### 1.1 `Qwen4-35B-A3B` (`35B MoE`, `+ 11.52 GB` Host-RAM `PLE`)

| GPU Hardware | Best Use Case | Recommended Model (`vx pull`) | Optimal Parallelism & Drafter | Key CLI Flags |
| :--- | :--- | :--- | :--- | :--- |
| **`1× V100-16GB`** *(PCIe/SXM2, `>= 32 GB` RAM)* | **Quality + Fast Offload** | **`VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw`** (`qwen4-vtq-5.1bpw`) or `qwen4-4.2bpw` | Single-GPU `VR` (`AVX2 int8` `VTQ`/`FITQ` CPU lane + `DFlash2-B16`) | `--stages 0 --lang-guard auto` |
| **`1× V100-16GB`** *(PCIe/SXM2, `>= 24 GB` RAM)* | **Zero-Miss Low Latency** | `VX-Qwen4-35B-A3B-KO-VTQ-2.2bpw` (`qwen4-vtq-2.2bpw`, `~12.5 GB` core) | Single-GPU `100% Core-in-VRAM` (`@embedded` MTP or `DFlash2`) | `--stages 0 --lang-guard auto` |
| **`1× V100-32GB`** | **1-Card All-VRAM Flagship** | **`VX-Qwen4-35B-A3B-KO-VTQ-4.5bpw`** (`qwen4-vtq-4.5bpw`) or **`VTQ-5.1bpw`** | Single-GPU `100% All-VRAM` + co-resident `DFlash2-B16` | `--stages 0 --ctx 32768 --lang-guard auto` *(`4.5bpw` fits up to `128K` KV)* |
| **`2× V100-16GB` (Pure PCIe, No NVLink)** | **2-Card PCIe Sweet Spot** | **`VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw`** (`qwen4-vtq-5.1bpw`) or **`VTQ-4.5bpw`** | **`TP-EP-2` (`--parallel tp_ep`) + `DFlash2-B16`** *(much faster than `PP-2`!)* | `--stages 0,1 --parallel tp_ep --lang-guard auto` |
| **`2× V100-16GB` (NVLink2)** | **2-Card NVLink Flagship** | **`VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw`** (`qwen4-vtq-5.1bpw`) | **`TP-EP-2` (NVLink LL16) + `DFlash2-B16`** *(up to `+21.5–31.7%` vs `FITQ-5.1` at `-24 W`)* | `--stages 0,1 --parallel tp_ep --lang-guard auto` |
| **`3× V100-16GB`** *(PCIe or NVLink)* | **Single-User Peak (`C=1~4`)** | **`VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw`** (`qwen4-vtq-5.1bpw`) | **`2+1` Split**: `2× TP-EP-2` Target + **`1×` Dedicated `DFlash2-B16`** (`GPU 2`) | `--stages 0,1 --parallel tp_ep` + `VX_DFLASH2_DEVICE=2` |
| **`4× V100-16GB` (NVLink2)** | **Single-User (`C=1~2`)** vs **Multi-User (`C=8~16`)** | **`VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw`** (`qwen4-vtq-5.1bpw`) | `C=1~2`: **`TP-EP-4` (`4+0`)** · `C=8~16`: **`2× TP-EP-2` Dual-Replica** or `TP-EP-4 --slots 16` | `C=1`: `--stages 0,1,2,3 --parallel tp_ep`<br>`C=8+`: `--stages "0,1;2,3" --parallel tp_ep --slots 8` |
| **`5× V100-16GB` (NVLink2)** | **Dedicated Aux Drafter (`4+1`)** | **`VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw`** (`qwen4-vtq-5.1bpw`) | **`4+1` Split**: `4× TP-EP-4` Target + **`1×` Dedicated `DFlash2-B16` / `DMTP-v4`** | `--stages 0,1,2,3 --parallel tp_ep` + `VX_DFLASH2_DEVICE=4` |
| **`6× V100-16GB` (NVLink2)** | **`C=1` `1,002.3 tok/s` Peak & Unified `4+2` Serving** | **`VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw`** (`qwen4-vtq-5.1bpw`) | **`4+2` Split**: `4× TP-EP-4` Target + `2×` Dual `DFlash2-B16` *(or `2× 3-GPU` Dual-Replica)* | `--stages 0,1,2,3 --parallel tp_ep` + `VX_DFLASH2_DEVICE=4 VX_DFLASH2_DEVICE2=5`<br>See [Showcase Recipe](SHOWCASE_QWEN4_1000TOK_V100.md) |

---

### 1.2 `Qwen3.8-Flash-Next` (`120B MoE`, `+ 28.80 GB` Host-RAM `PLE`)

| GPU Hardware | Aggregate VRAM | Recommended Model (`vx pull`) | Optimal Parallelism & Memory Regime | Key Notes & Real-World Sweet Spot |
| :--- | ---: | :--- | :--- | :--- |
| **`1× V100-16GB` / `1× 32GB`** *(`>= 96 GB` RAM)* | `16–32 GB` | **`VX-P6-Uncensored-VTQ-3.4bpw`** (`flash-vtq-3.4bpw`) or **`FITQ-3.4bpw`** (`flash-3.4bpw`, `55.0 GB` core) | Single-GPU `VR` (`AVX2 int8` `VTQ`/`FITQ` CPU lane `||` PCIe, bundled `mtp.vxd`) | Host AVX2 `int8` CPU lane overlaps `~50:50` with PCIe streaming |
| **`2× V100-16GB` / `16+32 GB`** *(`>= 96 GB` RAM)* | `32–48 GB` | **`VX-P6-Uncensored-VTQ-3.4bpw`** (`flash-vtq-3.4bpw`, `PP-2` offload) or **`VTQ-2.2bpw`** (`flash-vtq-2.2bpw`, `37.4 GB`, 48 GB all-VRAM) | `PP-2` (`--stages auto`, `mtp.vxd`) | On `48 GB` (`3×16G` / `16+32G`), `flash-vtq-2.2bpw` (`37.4 GB`) or `flash-nl3` (`46.5 GB`) runs `0`-miss All-VRAM |
| **`16+16+32 GB` (Pure PCIe)** | **`64 GB`** | **`VX-P6-Uncensored-VTQ-3.4bpw`** (`flash-vtq-3.4bpw`, `55.05 GB` core) | **`PP-3` (`13/13/22` layer split, `0` expert misses)** | **`64 GB` Cliff Rule**: `3.4bpw` fits `100%` static VRAM (`0` misses); `3.7bpw` (`60.1 GB`) spills to offload (`~35%` slower) |
| **`4× V100-16GB` (NVLink2)** | **`64 GB`** | **`VX-P6-Uncensored-VTQ-3.4bpw`** (`flash-vtq-3.4bpw`, `55.05 GB` core) | **`TP-EP-4` (`--stages 0,1,2,3 --parallel tp_ep`, `0` miss, `128K f16 KV`)** | `64 GB` NVLink flagship (`100%` All-VRAM Direct-`HMMA.884` + `3-peer` `LL16` AllReduce) |
| **`5× V100-16GB` (NVLink2)** | **`80 GB`** | **`VX-P6-Uncensored-VTQ-4.2bpw`** (`flash-vtq-4.2bpw`, `67.63 GB` core) | **`1+4 NVLink Hybrid` (`--stages auto`, `0` miss)** | `80 GB` quality/speed sweet spot (`1×` PCIe `PP` prefix + `4×` NVLink2 `TP-EP-4` suffix) |
| **`6× V100-16GB` / `3× V100-32GB`** | **`96 GB`** | **`VX-P6-Uncensored-VTQ-5.1bpw`** (`flash-vtq-5.1bpw`) or **`FITQ-5.1bpw`** (`82.7 GB` core) | **All-VRAM `96 GB` (`0` miss)** | Near-lossless `5.1 bpw` (`28.4 dB` SQNR, `KL_mean 0.0029` vs `Q8_0`) completely resident in V100 HBM2 |

---

## 2. Five Golden Rules Verified on Real V100 Hardware

### Rule 1 — `VTQ 1.0` vs `FITQ-128`: Match the Codec to VRAM Residency

- **All routed experts fit in V100 VRAM (`V` regime: `1×32GB` or `2×–6×` GPUs)**: Prefer **[VTQ 1.0](https://github.com/wjsghk7664/VTQ)** (`VTQ-2.2bpw .. 5.1bpw`).
  - **Direct `HMMA.884` alignment**: Maps `8×128` Quadpair blocks straight to Volta's physical `mma.sync.aligned.m8n8k4` fragments, removing software dequantization overhead.
  - **FP16 parity**: `0-ULP` decode/prefill parity on `Qwen4-35B-A3B` (`n_ff = 512`), and `< 1e-3` max relative error on general `n_ff` across all 6 `VTQ_T2..T5` tiers up to `R = 512`.
  - **`2× V100-16GB TP-EP-2` (`5.1 bpw`)**: Beats `FITQ-5.1bpw` by **up to `+21.5%–31.7%`** decode throughput at **`17–25 W` less peak power** (equal near-FP16 perplexity).
- **Cold experts stream from Host RAM (`VR` regime: `1×/2× V100-16GB` PCIe)**:
  - **`VTQ 1.0` host `ram_pool`**: Swizzles directly into `8×128` Quadpair (`QP`) Super-Tiles with `0.00 GB` `down_cc` RAM overhead.
  - **Concurrent CPU + GPU lanes**: Runs Volta Direct-`HMMA.884` Tensor Core execution simultaneously with branchless 8-wide AVX2 `int8` `QP` CPU expert lanes.
  - **`FITQ-128` offload parity**: Uses 8-wide rotated-activation AVX2 `int8` CPU lanes so host cores compute `~50%` of routed experts in parallel with PCIe streaming.

### Rule 2 — Even on Pure PCIe `2× V100-16GB`, Use `TP-EP-2` (`--parallel tp_ep`) Instead of `PP-2` for `Qwen4-35B`

- **Why `PP-2` is slower when VRAM fits `Qwen4-35B` (`32 GB` total VRAM)**:
  - Pipeline Parallelism (`PP-2`) splits layers sequentially (`GPU 0 -> GPU 1`), so only 1 GPU computes at a time for `C = 1`.
  - Multi-layer `DFlash2` hidden-state tap extraction cannot span sequential PP stages, forcing fallback to 1-layer `@embedded` MTP (`E[τ] ≈ 3.5–5.5`).
- **Why `TP-EP-2` wins even without NVLink (`--stages 0,1 --parallel tp_ep`)**:
  - Both V100s compute simultaneously (`1.8–1.9×` aggregate HBM2 bandwidth via Host-L3 P2P AllReduce) and unlock full **`DFlash2-B16`** windows (`E[τ] ≈ 8–11+`).
  - **Default PCIe wire (`default` mode)**: `VX_TP_HOST_FP16=auto` enables FP16 D2H/H2D transfers with F16C FP32 host accumulation, halving PCIe bridge traffic.
  - **Wire overrides**: Set `VX_TP_HOST_FP16=2` for FP16 D2H / FP32 H2D, or `VX_TP_HOST_FP16=0` for full FP32 wire.

### Rule 3 — `4+2` Unified Target+Drafter Split vs `2× 3-GPU` Dual-Replica

- **Unified `4+2` Server (`4× V100 TP-EP-4` Target + `2× V100` Dual `DFlash2-B16`)**:
  - **Best for**: Keeping one running server with **`C = 1` `1,002+ tok/s`** responsiveness plus multi-slot concurrency (`--slots 16..48 --rows 256..512 --max-save 64`) without restarting.
  - **Flags**: `--stages 0,1,2,3 --parallel tp_ep` with `VX_DFLASH2_DEVICE=4 VX_DFLASH2_DEVICE2=5`.
  - **At `C = 1`**: `worker0 + worker2` run dual-GPU asynchronous bonus-token lookahead.
  - **Under concurrent load**: Both drafter V100s automatically shard `DFlash2-B16` pre-drafting (`50/50`).
  - **Target batch path**: The 4 target V100s engage `8-tokens-per-MMA` L2-resident Hyper-Connections, 2-phase `RSAG` NVLink2 AllReduce, and `kMaxCells = 5,120` `VTQ-Direct` MoE kernels.
- **Alternative `2× 3-GPU` Dual-Replica (`--stages "0,1;2,3" --parallel tp_ep` + `VX_DFLASH2_DEVICE=4,5`)**:
  - **Best for**: Strictly independent multi-user streams (`C = 2..16`) rather than `C = 1` peak bursts on `4×` GPUs (`2× TP-EP-2`) or `6×` GPUs (`2× [TP-EP-2 + 1× DFlash2]`).
  - **Why**: Avoids 4-way AllReduce across independent requests by giving each 2-GPU `TP-EP-2` replica its own dedicated `DFlash2` drafter.

### Rule 4 — Always Stay Inside the `100% Static VRAM` Cliff (`98%` vs `100%` VRAM)

- **Static VRAM cliff**: A model fitting **`100.0%` in static VRAM (`0` expert misses)** runs **`+35%` to `+45%` faster** than a slightly larger tier at `98%` residency.
- **`64 GB` V100 example**: `Qwen3.8-Flash-Next 3.4bpw` (`55.05 GB` core) fits `100%` statically with zero misses, whereas `3.7bpw` (`60.08 GB`) spills into dynamic miss tracking.
- **Pre-flight check**: Run `vx plan` before serving to confirm **`0` expert misses (`V` All-VRAM regime)** at your target `--ctx` and `--slots`:

```bash
./build-volta/vx plan /path/to/model-00001.gguf --ctx 16384 --slots 4 --notice

# Hypothetical multi-card check without physical GPUs:
./build-volta/vx plan /path/to/model-00001.gguf --cards 16,16,16,16 --ram 128 --ctx 16384 --slots 4 --notice
```

### Rule 5 — Pick the Right Acceptance & Sampling Mode for the Task

| Workload | Recommended Flags | Behavior & Quality Guarantee |
| :--- | :--- | :--- |
| **Daily Coding, CLI Agents & Fast Q&A** | `--temperature 0 --lang-guard auto --no-think` *(default `relax` ON)* | Quality-gated relaxed greedy (`relax_r = 0.30`, `prose = 0.10`); `E[τ]` up to `9–11.6` (`+12–28%` on code/JSON, `0-ULP`). |
| **Math, Benchmarks & Bit-Exact Determinism** | `--temperature 0 --no-relax --lang-guard auto` | **100% Strict Lossless**: Exact 1:1 `sample_token_ids` parity vs non-speculative `--draft 0` greedy decoding. |
| **Creative Writing, Translation & Multi-Turn Chat** | `--temperature 0.6 --top-p 0.90 --top-k 30 --min-p 0.05 --lang-guard auto` | `temperature > 0` auto-disables `relax` for **100% lossless rejection sampling**; see **[Quality Guide](QUALITY_GUIDE.md)**. |
| **Strict JSON Schema / Tool Calling** | OpenAI `response_format: {"type": "json_schema", ...}` + `--lang-guard auto` | Compiles exact GBNF mask across target & drafter; `--lang-guard auto` auto-yields when grammar is active. |
| **Long-Context (`16K – 128K`) RAG & Repo Review** | `--ctx 32768` *(or `--mode fast` for far-context pruning)* | 1-pass FP16 S4 prefill (`pf_hi`) + batched cuBLAS MoE ON by default (`v0.4.4+`); `VX_PREFILL_INTERLEAVE=1` protects decoders. |

**Rule 5 Notes**:

- **Sampling tail control (`temperature > 0`)**:
  - Matches the true target softmax distribution via lossless speculative rejection sampling.
  - `min_p 0.05` + `top_k 30` cuts `248K` tail noise (foreign-script leaks / coined words).
- **Grammar non-interference**: Whenever a structured JSON Schema grammar is active, `--lang-guard auto` steps aside automatically so JSON keys and escapes are never altered.
- **Default `v0.4.4` S4 Prefill (`--mode default`)**:
  - 1-pass FP16 Tensor-Core `pf_hi` + batched cuBLAS MoE covers `VTQ`/`FITQ` **and** standard `llama.cpp` GGUFs (`Q5_K+Q5_1`, `Q6_K+Q8_0`, `Q4_K_M`, `IQ4_XS`).
- **2-pass HiLo override**: Pass `--disable pf_hi` or `VX_PF_HILO=1` if you specifically want 2-pass exact HiLo prefill.
- **Pure-stock `4× V100 TP-EP-4` (`877.5 MHz`) prefill**:
  - `Qwen4 VTQ-5.1bpw`: **`14,530.9 tok/s`** (`4K`) / **`13,525.0 tok/s`** (`32K`), up to **`15,985.7 tok/s`** (`32K` under `--mode fast`).
  - `120B Flash-Next VTQ-3.4bpw`: **`6,702.4` / `6,178.0 tok/s`** (`--mode default`), and **`7,817.8` / `7,639.3 tok/s`** (`--mode fast`).
- **Concurrent decoder protection**: Default `VX_PREFILL_INTERLEAVE=1` prevents long prompts from stalling concurrent decoders.

---

## 3. Ready-to-Run Production Command Templates

### Template A — `2× V100-16GB` (PCIe or NVLink) High-Speed `Qwen4-35B` OpenAI Server

```bash
./build-volta/vx pull qwen4-vtq-5.1bpw --dir ./models/qwen4-vtq51 --yes
./build-volta/vx pull qwen4-dflash2-b16 --dir ./models/dflash2_qwen4 --yes

# Works on BOTH NVLink2 and Pure-PCIe 2x V100-16GB rigs!
VX_DFLASH2_MODEL=./models/dflash2_qwen4 \
./build-volta/vx serve ./models/qwen4-vtq51/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf \
  --stages 0,1 --parallel tp_ep \
  --slots 4 --ctx 16384 \
  --lang-guard auto --opt-in pf_hi \
  --host 127.0.0.1 --port 8080
```

- **No external `DFlash2` directory yet?** Omit `VX_DFLASH2_MODEL=...` and `VoltaXceed` automatically uses the built-in `@embedded` Dec-7 MTP drafter bundled inside the GGUF.
- **Alternative external drafter**: Pull `DMTP-v4` via `./build-volta/vx pull qwen4-dmtp-v4 --dir ./models/dmtp-v4 --yes`.

### Template B — `4× V100-16GB` NVLink `120B Qwen3.8-Flash-Next` (`64 GB` All-VRAM `128K`-Ready Server)

```bash
./build-volta/vx pull flash-vtq-3.4bpw --dir ./models/flash-vtq34 --yes

# 55.05 GB core fits 100% in 64 GB VRAM with zero expert misses + generous f16 KV headroom
./build-volta/vx serve ./models/flash-vtq34/VX-P6-Uncensored-VTQ-3.4bpw-00001-of-00004.gguf \
  --stages 0,1,2,3 --parallel tp_ep \
  --slots 4 --ctx 32768 \
  --opt-in pf_hi \
  --host 127.0.0.1 --port 8080
```

### Template C — `6× V100-16GB` `4+2` Target + Dual-Drafter Server (`VTQ-5.1bpw`, `C=1` `1,002.3 tok/s` Peak)

```bash
# Option 1 (Recommended): Single Unified 4+2 Instance (4x NVLink2 TP-EP-4 Target + 2x Dual DFlash2-B16)
VX_DFLASH2_MODEL=./models/dflash2_qwen4 \
VX_DFLASH2_DEVICE=4 VX_DFLASH2_DEVICE2=5 \
./build-volta/vx serve ./models/qwen4-vtq51/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf \
  --stages 0,1,2,3 --parallel tp_ep \
  --slots 16 --rows 256 --ctx 8192 \
  --lang-guard auto \
  --host 127.0.0.1 --port 8080

# Option 2 (Alternative for independent multi-replica serving): Dual 3-GPU Replicas (2x [TP-EP-2 + DFlash2])
VX_DFLASH2_MODEL=./models/dflash2_qwen4 \
VX_DFLASH2_DEVICE=4,5 \
./build-volta/vx serve ./models/qwen4-vtq51/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf \
  --stages "0,1;2,3" --parallel tp_ep \
  --slots 8 --rows 64 --ctx 8192 \
  --lang-guard auto --opt-in pf_hi \
  --host 127.0.0.1 --port 8080
```

### Template D — `1× V100-16GB` Single-Card PCIe Workstation (`35B` or `120B` Offload)

```bash
# Option 1: Qwen4-35B (VTQ-5.1bpw AVX2 CPU-lane + GPU hybrid offload)
./build-volta/vx pull qwen4-vtq-5.1bpw --dir ./models/qwen4-vtq51 --yes
./build-volta/vx chat ./models/qwen4-vtq51/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf \
  --stages 0 --ctx 16384 --lang-guard auto

# Option 2: Qwen3.8-Flash-Next 120B on a single 16 GB V100 (>= 96 GB DDR4 RAM recommended)
./build-volta/vx pull flash-vtq-3.4bpw --dir ./models/flash-vtq34 --yes
./build-volta/vx serve ./models/flash-vtq34/VX-P6-Uncensored-VTQ-3.4bpw-00001-of-00004.gguf \
  --stages 0 --slots 4 --ctx 8192 --opt-in pf_hi --host 127.0.0.1 --port 8080
```

---

## 4. System & Hardware Tuning Checklist

1. **NUMA Binding & HTTP Worker Core Headroom on Dual-Socket Servers**:
   - Check which NUMA node owns your V100s via `./build-volta/vx probe`, then launch with `numactl --cpunodebind=<NODE> --preferred=<NODE>`.
   - **Thread layout**: `vx serve` runs `1` scheduler thread + `N` spinning GPU worker threads + `>= 4` HTTP streaming threads.
   - **Core rule (`--physcpubind`)**: Always assign **at least `N_GPU + 6` physical cores** on the local socket so HTTP SSE threads never preempt `TP-EP` spin-wait workers.
2. **Eliminate Cold-Start `PLE` Page-Fault Stalls on Rotational HDDs**:
   - Both `Qwen4-35B` (`11.52 GB` `PLE`) and `Qwen3.8-Flash-Next` (`28.80 GB` `PLE`) `mmap` their per-layer token embedding table in host RAM.
   - On rotational HDDs (non-NVMe), sequentially pre-warm shards once after boot for `~3.5×` faster startup and zero mid-decode jitter:

   ```bash
   for f in /path/to/model/*.gguf; do dd if="$f" of=/dev/null bs=32M status=none; done
   ```

3. **Pure Factory Stock (`300 W` SXM2 / `250 W` PCIe, `877.5 MHz` HBM2) vs [`volta-doctor`](https://github.com/wjsghk7664/volta-doctor) Zero-Flash Clock Tuning**:
   - **Pure Factory Stock**: Zero tuning required — [README.md](../README.md) and [docs/BENCHMARKS.md](BENCHMARKS.md) baselines use `877.5 MHz` HBM2 & stock TDP (`ECC DBE = 0`).
   - **Optional Zero-Flash Clock Tuning ([`volta-doctor`](https://github.com/wjsghk7664/volta-doctor))**:
     - **Keep factory TDP**: Stay at default `300 W` (V100-SXM2) / `250 W` (V100-PCIe). Raising power above `300 W` adds heat without single-stream gain (`1,000+ tok/s` draws `~275–285 W`).
     - **Probe Zero-SBE HBM2 cliff**: Run `sudo volta-doctor probe cliff --card <PCI_BDF> --write-conf` on each idle GPU to find its silicon margin.
     - **Apply Tier-1 unlocks**: Run `sudo volta-doctor apply vbios --save-cache`, `sudo volta-doctor apply app-clock`, and `sudo volta-doctor apply hbm`.
     - **Run thermal/ECC watchdog**: Always keep `sudo volta-doctor guard` (or `sudo volta-doctor install`) active alongside tuned clocks.
     - **Full-VRAM (`12+ GB`) vs Half-VRAM (`6.2 GB`/card) safety**: `TP-EP-2`, `C=16`, and `120B` workloads activate all upper HBM2 FBPA banks at `65–71°C`, lowering the Zero-SBE clock ceiling.
     - **24/7 `vx serve` guard-band**: Always keep `volta-doctor`'s `>= 2–3` NDIV guard-band (`probe cliff` default) and verify `ECC SBE/DBE = 0`.
4. **External UI / Reverse Proxy Security**:
   - By default, `vx serve` binds to `127.0.0.1` and blocks cross-origin browser requests without an API key (`HTTP 403`).
   - For external UIs or Docker (Open WebUI, Continue, Cursor), pass `--api-key <YOUR_SECRET>` (`VX_API_KEY`).
   - For direct browser frontends, also pass `--cors-allow-origin http://localhost:<UI_PORT>`.
