#!/usr/bin/env python3
"""CI Static Lint: Ensure zero un-indexed mutable single-GPU `static` caches exist in CUDA files.

In heterogeneous multi-GPU processes (mixing different SM architectures, SM counts, or SMEM caps),
process-global mutable `static bool attr_set = false;` or `static int cached_cc = 0;` caches
initialize only for GPU 0 and crash or mis-dispatch on GPU 1+.
Use `vx::gpu::PerDeviceOnce`, `vx::gpu::PerDeviceIntCache`, `vx::gpu::query_device_exec_info()`,
or per-device arrays `[64]` / `[16]` instead.
"""

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "src"

DANGEROUS_STATIC_RE = re.compile(
    r"^\s*static\s+(?:bool|int|uint32_t|uint64_t|size_t)\s+"
    r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*="
)
SUSPECT_NAME_RE = re.compile(
    r"(?:attr|smem|cached_cc|cached_sms|cached_bps|c100|attrs_init|attr_set|attr64|attr128)",
    re.IGNORECASE,
)


def main() -> int:
    violations: list[str] = []
    for ext in ("*.cu", "*.cuh"):
        for path in sorted(SRC.rglob(ext)):
            rel = path.relative_to(ROOT).as_posix()
            for lineno, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if "static const" in line or "static constexpr" in line or "std::atomic" in line:
                    continue
                if "PerDeviceOnce" in line or "PerDeviceIntCache" in line:
                    continue
                m = DANGEROUS_STATIC_RE.match(line)
                if not m:
                    continue
                name = m.group("name")
                if SUSPECT_NAME_RE.search(name):
                    violations.append(f"{rel}:{lineno}: {line.strip()}")

    if violations:
        print("FAIL: Found single-GPU mutable static CUDA caches (heterogeneous multi-GPU hazard):")
        for v in violations:
            print("  " + v)
        return 1
    print("PASS: Zero single-GPU mutable static CUDA caches found across src/**/*.{cu,cuh}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
