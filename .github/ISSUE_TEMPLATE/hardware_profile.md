---
name: Volta Hardware Profile / Benchmark
about: Submit a verified Tesla V100 or Titan V topology profile or benchmark result
title: "[Profile] "
labels: ["hardware-profile"]
---

### Hardware Topology
- **GPU(s)** (count, model, VRAM, HBM clock):
- **Interconnect** (NVLink 2.0 / Pure-PCIe / PLX switch / Cross-NUMA):
- **CPU & Host RAM** (model, sockets/NUMA nodes, RAM capacity & channels):
- **Storage** (NVMe / SATA, if testing `VRS` offload):
- **VoltaXceed version** (`./build-volta/vx --version`):

### Verification Gate Results
- [ ] `cmake -B build-volta -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_WERROR=ON` (`0` warnings)
- [ ] `ctest --test-dir build-volta --output-on-failure` (`11/11 PASS`)
- [ ] `./build-volta/vx sim` (`0` violations)
- [ ] `./build-volta/vx gpu-kcheck <model.gguf>` (`0` failures)
- [ ] `nvidia-smi` ECC DBE `0`, `dmesg` Xid `0`

### Measurements (`vx probe` + Benchmark Output)
```text
# Paste vx probe and benchmark results here
```
