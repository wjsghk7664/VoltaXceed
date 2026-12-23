# `3× V100-PCIE-32GB` (96 GB Pure PCIe, Dual-Socket NUMA) Hardware Profile

Verified community hardware profile and full-VRAM (`0` expert misses) benchmark dataset for **3× NVIDIA Tesla V100-PCIE-32GB** (`96 GB` aggregate VRAM, no NVLink).

Measured in a dual-socket Intel Xeon workstation (`Dell Precision T7910`, cross-socket `SYS` PCIe topology).

---

## 1. System & `vx probe` Summary (`VoltaXceed v0.3.8`)

- **Host CPU**: Dual `Intel(R) Xeon(R) CPU E5-2673 v4 @ 2.30GHz` (`2` sockets, `2` NUMA nodes, `80` logical threads, `AVX2`/`FMA`/`F16C`).
- **Host RAM**: `109.7 GB` DDR4 ECC RAM (`node 0`: `51.4 GB/s`, `node 1`: `60.7 GB/s`, all nodes: `98.4 GB/s`).
- **GPUs**: `3× Tesla V100-PCIE-32GB` (`sm_70`, `80` SMs, `34.1 GB` usable each, PCIe Gen3 x16):
  - `GPU 0` (`NUMA node 0`, `PHB` to `GPU 1`, `SYS` to `GPU 2`): `H2D 11.31 GB/s`, `D2H 12.68 GB/s`, `HBM 808 GB/s`, mapped-word RTT p50 `3.41 us` (CPU 0)
  - `GPU 1` (`NUMA node 0`, `PHB` to `GPU 0`, `SYS` to `GPU 2`): `H2D 11.56 GB/s`, `D2H 12.68 GB/s`, `HBM 809 GB/s`, mapped-word RTT p50 `3.44 us` (CPU 0)
  - `GPU 2` (`NUMA node 1`, `SYS` to `GPU 0/1`): `H2D 11.85 GB/s`, `D2H 12.58 GB/s`, `HBM 798 GB/s`, mapped-word RTT p50 `3.50 us` (CPU 40)
- **Power / Clock Disclosure**:
  - Workstation PSU-limited setup: **`180 W` TDP limit** (`nvidia-smi -pl 180`, vs `250 W` PCIe stock) and **`1,000–1,100 MHz` SM clock lock** (`nvidia-smi -lgc 1000,1100`).
  - Stock `877.5 MHz` HBM2, NVIDIA driver `580.178.04`, CUDA `12.9`, `ECC DBE = 0`, `Xid = 0`, peak GPU temp `45 °C`.
- **Virtualization Note**:
  - Measured inside a Proxmox VE KVM guest with `numa=1`, per-node vCPU pinning, and per-NUMA `pxb-pcie` root bridges.
  - Ensures guest `nvidia-smi topo -m` and `/sys/bus/pci/devices/*/numa_node` accurately reflect the physical `PHB`/`SYS` dual-socket topology.

---

## 2. `Qwen3.8-Flash-Next 120B` (`VTQ-5.1bpw` & `VTQ-3.4bpw`, All-VRAM `0` Miss)

**Protocol**:

- **Decode**: Standard 10-domain bilingual `sparkdash` + `sparkdash_ko` (`--each-item --n 1 --slots 1 --ctx 4096 --reps 4 --max-tokens 256 --temperature 0 --no-think --no-reuse`).
- **Command & Drafter**: `vx bench` with bundled `mtp.vxd`, Best-of-3 excluding warmup #0.
- **Pure Prefill**: Standalone `vx-prefill --opt-in pf_hi --max-requests 1 --max-context 33792 --bench 4` (`en_{4,16,32}k.tok`).

### 2.1 Decode Throughput (`peak tok/s (E[τ])`, `T = 0.0`)

| Model · Parallelism | Mode | EN Struct | EN Code | EN Prose | EN JSON Free / Guided | KO Struct | KO Code | KO Prose | KO JSON Free / Guided |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`VTQ-5.1bpw` `PP-3`** (`89.48/103.08 GB` VRAM, `0` miss) | **Strict Lossless (`default --no-relax`)** | `224.53` (`6.22`) | `165.53` (`5.54`) | `107.55` (`3.27`) | `148.17` / `114.76` | `240.78` (`5.80`) | `166.11` (`5.67`) | `96.86` (`2.80`) | `155.50` / `115.72` |
| **`VTQ-5.1bpw` `PP-3`** | **Default (`--mode default`)** | `223.60` (`6.22`) | `176.98` (`5.54`) | `133.69` (`3.70`) | `162.12` / `114.38` | `239.79` (`5.80`) | `178.79` (`5.80`) | `109.37` (`3.23`) | `183.00` / `115.51` |
| **`VTQ-5.1bpw` `PP-3`** | **Fast (`--mode fast`)** | `223.85` (`6.22`) | `177.11` (`5.54`) | `133.74` (`3.70`) | `162.22` / `114.67` | `239.81` (`5.80`) | `178.88` (`5.80`) | `109.36` (`3.23`) | `182.97` / `115.50` |
| **`VTQ-5.1bpw` `PP-3`** | **Exact (`--mode lossless`, F32 KV)** | `52.11` (`5.80`) | `34.43` (`5.54`) | `24.03` (`3.36`) | `32.10` / `25.94` | `59.67` (`5.93`) | `34.12` (`5.43`) | `22.43` (`2.63`) | `33.70` / `27.17` |
| **`VTQ-3.4bpw` `PP-3`** (`0` miss) | **Strict Lossless (`default --no-relax`)** | `238.58` (`6.22`) | `166.45` (`5.54`) | `111.98` (`3.19`) | `140.65` / `112.37` | `235.63` (`5.93`) | `162.22` (`5.43`) | `101.49` (`2.80`) | `162.78` / `120.98` |
| **`VTQ-3.4bpw` `PP-3`** | **Default (`--mode default`)** | `237.36` (`6.22`) | `161.00` (`5.50`) | `140.22` (`3.86`) | `164.73` / `111.65` | `234.25` (`5.93`) | `186.51` (`5.43`) | `119.75` (`3.27`) | `171.68` / `120.34` |
| **`VTQ-3.4bpw` `PP-3`** | **Fast (`--mode fast`)** | `237.49` (`6.22`) | `161.08` (`5.50`) | `140.23` (`3.86`) | `164.83` / `111.66` | `234.56` (`5.93`) | `186.63` (`5.43`) | `119.77` (`3.27`) | `171.77` / `120.36` |
| **`VTQ-3.4bpw` `PP-3`** | **Exact (`--mode lossless`, F32 KV)** | `80.53` (`6.54`) | `51.79` (`5.80`) | `36.03` (`3.04`) | `39.96` / `37.02` | `80.21` (`6.07`) | `52.00` (`5.43`) | `35.11` (`2.80`) | `48.49` / `39.56` |
| **`VTQ-3.4bpw` `EP-3`** (`--parallel tp_ep --stage-link host`) | **Strict Lossless (`default --no-relax`)** | `175.31` (`7.50`) | `155.99` (`6.54`) | `109.77` (`3.00`) | `135.09` / `117.04` | `175.81` (`7.50`) | `147.39` (`6.22`) | `96.65` (`2.60`) | `152.59` / `129.12` |
| **`VTQ-3.4bpw` `EP-3`** | **Default (`--mode default`)** | `174.57` (`7.50`) | `166.60` (`6.77`) | `120.59` (`3.31`) | `151.93` / `115.21` | `175.11` (`7.50`) | `165.42` (`7.08`) | `106.16` (`3.11`) | `163.92` / `128.59` |
| **`VTQ-3.4bpw` `EP-3`** | **Fast (`--mode fast`)** | `175.07` (`7.50`) | `167.01` (`6.77`) | `120.35` (`3.31`) | `151.85` / `116.46` | `175.38` (`7.50`) | `165.22` (`7.08`) | `105.70` (`3.11`) | `163.15` / `126.21` |
| **`VTQ-3.4bpw` `EP-3`** | **Exact (`--mode lossless`, F32 KV)** | `76.60` (`7.50`) | `69.34` (`6.71`) | `53.53` (`2.80`) | `53.77` / `55.28` | `76.38` (`7.50`) | `65.75` (`6.22`) | `50.50` (`2.74`) | `63.56` / `59.52` |

> **Note on `VTQ-5.1bpw` `EP-3` with `mtp.vxd`**: `--parallel tp_ep` requires full per-rank expert VRAM residency alongside replicated dense weights.
>
> With `mtp.vxd` (`1.93 GB`) on `rank 2`, `dev 2` fits `25.11 / 25.79 GB` (`0.68 GB` short), so `vx` rejects `tp_ep` and directs users to `--parallel pp`.
>
> Standalone `vx-prefill` (no drafter) runs both `PP-3` and `EP-3` cleanly.

### 2.2 TTFT-Separated Pure Prefill (`vx-prefill --opt-in pf_hi`, `tok/s`, Best-of-3)

| Model | Parallelism | `4K` (`en_4k.tok`) | `16K` (`en_16k.tok`) | `32K` (`en_32k.tok`) | Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **`VTQ-5.1bpw`** | **`PP-3`** (`--stage-link host`) | `1,633.6` | **`2,235.0`** | **`2,934.2`** | **1.77× faster than `EP-3` at `32K`** |
| **`VTQ-5.1bpw`** | `EP-3` (`--stage-link host`) | **`1,711.7`** | `1,674.4` | `1,657.2` | Cross-socket `SYS` AllReduce bottleneck at `>= 16K` |
| **`VTQ-3.4bpw`** | **`PP-3`** (`--stage-link host`) | `1,676.0` | **`2,289.0`** | **`2,999.9`** | Scales cleanly with chunk pipelining |
| **`VTQ-3.4bpw`** | `EP-3` (`--stage-link host`) | **`1,975.3`** | `1,799.4` | `1,857.6` | Faster only at short `4K` context |

---

## 3. Key Takeaways & Recommended Serving Command

1. **Prefer `PP-3` over `EP-3` on Dual-Socket Pure-PCIe (`SYS`) `3× 32 GB` Rigs**:
   - On cross-socket PCIe Gen3 x16, `PP-3` beats `EP-3` by up to **+36%** in decode (`237.4` vs `174.6 tok/s` EN Struct on `3.4bpw`).
   - In `32K` long-context prefill, `PP-3` wins by **1.61×–1.77×** (`2,934–3,000` vs `1,657–1,858 tok/s`).
2. **`VTQ-5.1bpw` is the Sweet Spot for `96 GB` All-VRAM**:
   - `5.1bpw` + `mtp.vxd` fits `100%` in VRAM (`89.48 / 103.08 GB`, `0` misses) under `PP-3` with `5.2×` lower KL divergence.
   - Throughput matches `3.4bpw` closely (`KO Struct 239.8 vs 234.3 tok/s`, `32K prefill 2,934 vs 3,000 tok/s`).

```bash
./build-volta/vx serve /path/to/VX-P6-Uncensored-VTQ-5.1bpw-00001-of-00006.gguf \
  --drafter /path/to/mtp.vxd \
  --stages 0,1,2 --parallel pp --stage-link host \
  --ctx 65536 --slots 2 --host 127.0.0.1 --port 8080
```
