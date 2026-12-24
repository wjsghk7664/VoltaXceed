# CUDAXceed Fork Profiles (`fork/profile.cmake`)

Upstream **CUDAXceed** builds all supported GPU architecture packs (`CX_ARCH_PACKS=all`) and all model scopes (`CX_MODEL_SCOPE=all`: MoE + Hybrid + Universal Dense/VLM) into the unified `vx` engine.

Specialized derivative repositories share the exact same upstream source tree and commit **only a single `fork/profile.cmake` file** copied from `fork/profiles/<name>.cmake`:

- `voltaxceed.cmake` — Volta `sm_70` (MoE + Dense)
- `amperexceed.cmake` — Ampere `sm_80;sm_86` (MoE + Dense)
- `adaxceed.cmake` — Ada Lovelace `sm_89` (MoE + Dense, `Ada-Dual-8`)
- `blackwellxceed.cmake` — Blackwell `sm_100a;sm_120a;sm_121a` (MoE + Dense)
- `voltaxceed-dense.cmake` — Volta `sm_70` Dense-only lightweight build (`vx` + `vxd`)
- `amperexceed-dense.cmake` — Ampere `sm_86;sm_80` Dense-only lightweight build (`vx` + `axd`)
- `adaxceed-dense.cmake` — Ada Lovelace `sm_89` Dense-only lightweight build (`vx` + `adx`)
- `blackwellxceed-dense.cmake` — Blackwell `sm_120a;sm_121a` Dense-only lightweight build (`vx` + `bxd`)

You can also test any fork profile directly from upstream CUDAXceed without copying files:

```bash
cmake -S . -B build-axd -G Ninja -DCX_FORK_PROFILE=amperexceed-dense
```
