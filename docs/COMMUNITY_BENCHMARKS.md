# VoltaXceed Community Benchmarks (By Release)

[Back to README](../README.md) · [Official Pure-Stock Benchmarks (`1× / 2× / 4×`)](BENCHMARKS.md) · [Hardware Profiles](../profiles/volta/README.md) · [Optimal Setup Guide](OPTIMAL_SETUP_GUIDE.md)

This page indexes **community-contributed real-world Volta (`sm_70`) hardware benchmarks** grouped by the VoltaXceed release version on which they were measured.

> **Maintenance Scope Notice**
>
> - Official pure factory-stock (`300 W` / `877.5 MHz`) baselines for `1×`, `2×` Pure PCIe, and `4×` NVLink (`V100-SXM2-16GB`) are maintained in **[docs/BENCHMARKS.md](BENCHMARKS.md)**.
>
> - Entries below are **point-in-time community snapshots** on contributor hardware (`V100-PCIE-32GB`, `Titan V`, dual-socket PCIe/NUMA, or desktop offload).
>
> - Snapshots are **not re-measured by the maintainer on every release** — always check the release version, power/clock cap, and host CPU/RAM disclosure in each linked profile.

---

## `v0.4.1`

*No community submissions yet — `V100-32GB`, `V100-PCIe (250 W)`, `Titan V`, and consumer desktop `1×` offload reports (including Mistral 5 `95B`) are very welcome!*

*See [How to Submit](#how-to-submit-a-community-benchmark) below.*

---

## `v0.3.8`

### 1. `3× V100-PCIE-32GB` (`96 GB` Pure PCIe, Dual-Socket NUMA) — `Qwen3.8-Flash-Next 120B`

- **Contributor**: [`@USSUERNAME`](https://github.com/USSUERNAME) ([#49](https://github.com/wjsghk7664/VoltaXceed/pull/49))
- **Host System**: Dual Xeon E5-2673 v4 (`80` threads, `109.7 GB` DDR4 ECC, Proxmox VE KVM `pxb-pcie`)
- **GPUs**: `3× Tesla V100-PCIE-32GB` (`GPU 0,1` on `NUMA 0` `PHB`; `GPU 2` on `NUMA 1` `SYS`, PCIe Gen3 x16)
- **Power / Clocks**: PSU-limited **`180 W` TDP** (`-pl 180`), **`1,000–1,100 MHz` SM clock lock** (`-lgc 1000,1100`), stock `877.5 MHz` HBM2, `ECC DBE = 0`, `Xid = 0`
- **Full 10-Domain Profile & Reproduction**: **[profiles/volta/3x32gb-pcie-dual-xeon.md](../profiles/volta/3x32gb-pcie-dual-xeon.md)**

| Model · Parallelism (`v0.3.8`, `180 W` / `1,000–1,100 MHz`) | Mode | EN Struct | EN Code | EN Prose | KO Struct | KO Code | KO Prose | **Pure `vx-prefill` `4K / 16K / 32K`** (`--opt-in pf_hi`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`VTQ-5.1bpw` `PP-3`** (`89.48/103.08 GB` All-VRAM, `0` miss) | Strict Lossless (`--no-relax`) | `224.53` (`6.22`) | `165.53` (`5.54`) | `107.55` (`3.27`) | `240.78` (`5.80`) | `166.11` (`5.67`) | `96.86` (`2.80`) | **`1,633.6` / `2,235.0` / `2,934.2`** *(EP-3: `1,711.7` / `1,674.4` / `1,657.2`)* |
| **`VTQ-5.1bpw` `PP-3`** | Fast | `223.85` (`6.22`) | `177.11` (`5.54`) | `133.74` (`3.70`) | `239.81` (`5.80`) | `178.88` (`5.80`) | `109.36` (`3.23`) | — |
| **`VTQ-3.4bpw` `PP-3`** (`0` miss) | Fast | **`237.49`** (`6.22`) | `161.08` (`5.50`) | **`140.23`** (`3.86`) | **`234.56`** (`5.93`) | **`186.63`** (`5.43`) | **`119.77`** (`3.27`) | **`1,676.0` / `2,289.0` / `2,999.9`** |
| **`VTQ-3.4bpw` `EP-3`** (`--parallel tp_ep --stage-link host`) | Fast | `175.07` (`7.50`) | `167.01` (`6.77`) | `120.35` (`3.31`) | `175.38` (`7.50`) | `165.22` (`7.08`) | `105.70` (`3.11`) | **`1,975.3`** / `1,799.4` / `1,857.6` |

---

## How to Submit a Community Benchmark

Have a `V100-32GB`, `V100-PCIe (250 W)`, `Titan V`, mixed-VRAM rig, or consumer desktop running `1×` offload? PRs adding real-world measurements are warmly welcomed:

1. **Add a detailed hardware profile** under `profiles/volta/<your-rig>.md` (use [`profiles/volta/3x32gb-pcie-dual-xeon.md`](../profiles/volta/3x32gb-pcie-dual-xeon.md) as a template):
   - **Environment**: Include `vx probe` summary, host CPU & RAM channels/capacity, exact VoltaXceed release tag / commit SHA, and CUDA/driver versions.
   - **Power & health**: Disclose power/clock state (`stock` vs `-pl` / `-lgc` / `volta-doctor`) plus `ECC DBE = 0` / `Xid = 0` status.
   - **Benchmark protocol**: Run committed suites in [`benchmarks/prompts/`](../benchmarks/prompts/README.md) (`sparkdash` / `sparkdash_ko`, Best-of-3 excluding warmup).
   - **Mode separation**: Report `--no-relax` Strict Lossless vs Default/Fast separately, plus standalone `vx-prefill`.
2. **Add a concise summary entry under the matching release section** in `docs/COMMUNITY_BENCHMARKS.md` and link your profile in [`profiles/volta/README.md`](../profiles/volta/README.md).
3. Leave **[docs/BENCHMARKS.md](BENCHMARKS.md)** untouched — it stays reserved for the maintainer's canonical `1× / 2× / 4×` factory-stock baselines.
