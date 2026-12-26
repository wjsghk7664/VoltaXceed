# CUDAXceed Hardware Profiles (`sm_61`..`sm_121a`)

Store per-machine or per-topology tuning presets for portable CUDA builds or architecture forks (`VoltaXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed`) in this directory.

Presets are generated from `vx probe` and verified via `scripts/cx_verify.sh`.

See [`docs/ARCH_FORK_GUIDE.md`](../docs/ARCH_FORK_GUIDE.md) for how architecture forks organize per-GPU roofline profiles under `profiles/<pack>/`.
