# VoltaXceed (`sm_70`) Hardware Profile & Supported Topologies

**VoltaXceed** targets **NVIDIA Volta (`sm_70`)** — Tesla V100-SXM2 (16/32 GB), Tesla V100-PCIe (16/32 GB), and Titan V (12 GB) — on **Linux `x86_64` (`AVX2`)**.

- **Toolchain & Driver**: **CUDA 12.8 / 12.9** with the NVIDIA proprietary kernel driver (`< R590`).
- **Compatibility Note**: `nvidia-open` does not support Volta, and CUDA 13.x dropped `sm_70`.

## Where Benchmark Numbers Are Maintained

To keep numbers accurate and avoid duplicate maintenance across documents:

- **Standard 6-Configuration Factory-Stock Baseline**:
  - Covers `1× PCIe`, `2× PCIe`, and `4× NVLink2` × `Qwen4-35B-A3B VTQ-5.1bpw` & `Qwen3.8-Flash-Next VTQ-3.4bpw`.
  - See **[README.md](../../README.md)** and **[docs/BENCHMARKS.md](https://github.com/wjsghk7664/VoltaXceed/blob/main/docs/BENCHMARKS.md)**.
- **Community-Submitted Benchmarks (Indexed by Release Version)**:
  - See **[docs/COMMUNITY_BENCHMARKS.md](https://github.com/wjsghk7664/VoltaXceed/blob/main/docs/COMMUNITY_BENCHMARKS.md)**.
- **6-GPU `4+2` Showcase (`1,002.26 tok/s` Single-Stream & `10,148.6 tok/s` `4K` Pure Prefill)**:
  - See **[docs/SHOWCASE_QWEN4_1000TOK_V100.md](https://github.com/wjsghk7664/VoltaXceed/blob/main/docs/SHOWCASE_QWEN4_1000TOK_V100.md)**.
- **Per-Topology Setup Recommendations & Copy-Paste CLI Templates**:
  - See **[docs/OPTIMAL_SETUP_GUIDE.md](https://github.com/wjsghk7664/VoltaXceed/blob/main/docs/OPTIMAL_SETUP_GUIDE.md)**.

---

## Verified Volta (`sm_70`) Topologies Supported Out of the Box

VoltaXceed's hardware probe (`vx probe`) and split planner (`vx plan`, `--stages auto`, `--parallel auto|tp_ep|pp|hybrid`) support homogeneous and heterogeneous rigs:

1. **Single-Card Workstations (`1× GPU`)**:
   - **`1× V100-16GB` (PCIe or SXM2 carrier)**:
     - All-VRAM compact tiers (`2.2 bpw`), or 3-tier `VRAM + Pinned DDR4 RAM (+ NVMe SSD io_uring)` hybrid offload with branchless 8-wide AVX2 `int8` `VTQ` / `FITQ` CPU expert lanes.
   - **`1× V100-32GB`**:
     - Single-card All-VRAM `Qwen4-35B-A3B` (`VTQ-4.5bpw` / `VTQ-5.1bpw` up to `128K` KV) or `120B` RAM offload.
   - **`1× Titan V (12 GB)`**:
     - Automatic `<= 18 GiB` cuBLAS scratch guard and tight-VRAM sizing.

2. **2-Card Pure-PCIe & NVLink2 Rigs (`2× GPU`)**:
   - **`2× V100-16GB`**: Pure PCIe Gen3 x16/x8 Host-L3 AllReduce (`--stage-link host`), or NVLink 2.0 `TP-EP-2` / `PP-2`.
   - **Asymmetric `16 GB + 32 GB`**: `48 GB` aggregate VRAM with L1 wavefront-balanced `PP-2`.

3. **3-Card Mixed & Odd-Rank Rigs (`3× GPU`)**:
   - **Asymmetric `16 + 16 + 32 GB`**: `64 GB` Pure-PCIe `PP-3`, strict `AMD-Vi` / Intel `VT-d` IOMMU safe.
   - **`3× V100-16GB` NVLink2**:
     - Pure `EP-3` (`--parallel tp_ep` when attention heads are not divisible by 3) or `PP-3`.
     - **`2+1` Target + Dedicated `DFlash2-B16` Drafter Split** (`--stages 0,1 --parallel tp_ep` + `VX_DFLASH2_DEVICE=2`).
   - **`3× V100-PCIE-32GB` (`96 GB` Pure-PCIe, Dual-Socket NUMA `PHB`/`SYS`)**:
     - `100%` All-VRAM `Qwen3.8-Flash-Next 120B` `VTQ-5.1bpw` (`PP-3`, `0` miss) & `VTQ-3.4bpw` (`PP-3` / `EP-3`).
     - See **[`3x32gb-pcie-dual-xeon.md`](3x32gb-pcie-dual-xeon.md)**.

4. **4-Card Rigs (`4× GPU`, `64 GB` / `128 GB`)**:
   - **`4× V100-16GB` / `4× V100-32GB` NVLink 2.0 Full Mesh**: `TP-EP-4` with 1-stage `3-peer` & 2-phase `RSAG` `LL16` AllReduce.
   - **`4× V100` Pure-PCIe**: Shared switch or cross-socket `SYS` multi-root PCIe (`HostL3Reducer` / `PP-4`).
   - **`2× TP-EP-2` Dual-Replica**: `--stages "0,1;2,3" --parallel tp_ep` for multi-user serving.

5. **5-Card & 6-Card Heterogeneous / Drafter-Split Rigs (`5×–6×+ GPU`)**:
   - **`5× V100-16GB` (`80 GB`)**:
     - **`1+4` NVLink Hybrid**: `1× PCIe PP` prefix + `4× NVLink2 TP-EP-4` suffix via `--stages auto`.
     - **`4+1` Target + Dedicated Aux Drafter Split**: `DFlash2-B16` / `DMTP` on `VX_DFLASH2_DEVICE=4`.
   - **`6× V100-16GB` (`96 GB`) / `3× V100-32GB`**:
     - **`4+2` Target + Dual-GPU `DFlash2-B16` Asynchronous Lookahead** (`VX_DFLASH2_DEVICE=4 VX_DFLASH2_DEVICE2=5`).
     - **`2× [TP-EP-2 + DFlash2]` Dual-Replica**, or `96 GB` All-VRAM `120B` `5.1 bpw` serving.
