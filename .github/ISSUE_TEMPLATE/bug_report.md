---
name: Bug Report
about: Report a crash, incorrect output, build failure, or serving issue in VoltaXceed
title: "[Bug] "
labels: ["bug"]
---

### Summary
Describe the bug clearly and concisely.

### Environment
- **VoltaXceed version** (`./build-volta/vx --version`):
- **GPU(s)** (e.g., 4x Tesla V100-SXM2-16GB, NVLink / Pure-PCIe):
- **NVIDIA Driver & CUDA version** (`nvidia-smi`, `nvcc --version`):
- **OS & Compiler** (e.g., Ubuntu 24.04, GCC 13.3):
- **Model & Drafter** (GGUF repo/quant, `mtp.vxd`, optional `VX_DFLASH2_MODEL`):

### Exact Command & Environment Variables
```bash
# Paste the exact command and any VX_* variables used
```

### Observed Behavior / Logs
Paste the error message, relevant log lines, and `dmesg` Xid/ECC status if GPU-related.

### Expected Behavior
What did you expect to happen?

### Hardware Probe (`vx probe`, optional)
<details>
<summary>Output of <code>./build-volta/vx probe</code></summary>

```text
# Paste vx probe output here
```
</details>
