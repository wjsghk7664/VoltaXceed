#!/usr/bin/env python3
"""Offline unit tests for scripts/audit_ptxas_spills.py (Wave 1A Pillar 4)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path


SYNTHETIC_CLEAN_LOG = """
[1/4] Building CUDA object engine.cu.o
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function '_ZN2vx4kern10fast_gemv_ILi4EEEvPf' for 'sm_70'
ptxas info    : Function properties for _ZN2vx4kern10fast_gemv_ILi4EEEvPf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 64 registers, used 1 barriers, 32768 bytes smem, 384 bytes cmem[0]
ptxas info    : Compiling entry function '_ZN2vx4kern12qsa_decode_2Ev' for 'sm_70'
ptxas info    : Function properties for _ZN2vx4kern12qsa_decode_2Ev
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 128 registers, 49152 bytes smem, 416 bytes cmem[0]
"""

SYNTHETIC_VIOLATION_LOG = (
    SYNTHETIC_CLEAN_LOG
    + """
[2/4] Building CUDA object heavy.cu.o
ptxas info    : Compiling entry function '_ZN2vx4kern14spilling_moe_kEv' for 'sm_70'
ptxas info    : Function properties for _ZN2vx4kern14spilling_moe_kEv
    16 bytes stack frame, 32 bytes spill stores, 64 bytes spill loads
ptxas info    : Used 160 registers, 128 bytes lmem, 16384 bytes smem, 384 bytes cmem[0]
ptxas info    : Compiling entry function '_ZN2vx4kern14high_reg_cleanEv' for 'sm_70'
ptxas info    : Function properties for _ZN2vx4kern14high_reg_cleanEv
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 144 registers, 32768 bytes smem, 384 bytes cmem[0]
"""
)

SYNTHETIC_REGRESSION_LOG = (
    SYNTHETIC_CLEAN_LOG
    + """
[2/4] Building CUDA object heavy.cu.o
ptxas info    : Compiling entry function '_ZN2vx4kern14spilling_moe_kEv' for 'sm_70'
ptxas info    : Function properties for _ZN2vx4kern14spilling_moe_kEv
    16 bytes stack frame, 48 bytes spill stores, 64 bytes spill loads
ptxas info    : Used 160 registers, 128 bytes lmem, 16384 bytes smem, 384 bytes cmem[0]
ptxas info    : Compiling entry function '_ZN2vx4kern14high_reg_cleanEv' for 'sm_70'
ptxas info    : Function properties for _ZN2vx4kern14high_reg_cleanEv
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 144 registers, 32768 bytes smem, 384 bytes cmem[0]
"""
)

SYNTHETIC_DUPLICATE_TU_LOG = """
ptxas info    : Compiling entry function '_ZN2vx4kern9dup_k_oneEv' for 'sm_70'
ptxas info    : Function properties for _ZN2vx4kern9dup_k_oneEv
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 64 registers, 16384 bytes smem, 384 bytes cmem[0]
ptxas info    : Compiling entry function '_ZN2vx4kern9dup_k_oneEv' for 'sm_70'
ptxas info    : Function properties for _ZN2vx4kern9dup_k_oneEv
    0 bytes stack frame, 16 bytes spill stores, 16 bytes spill loads
ptxas info    : Used 136 registers, 64 bytes lmem, 16384 bytes smem, 384 bytes cmem[0]
"""

SYNTHETIC_ANON_PATH_A_LOG = """
ptxas info    : Compiling entry function '_ZN2vx8mistral547_GLOBAL__N__9fda9eeb_14_tpep_pf_ops_cu_5640029412anon_k_spillEv' for 'sm_70'
ptxas info    : Function properties for _ZN2vx8mistral547_GLOBAL__N__9fda9eeb_14_tpep_pf_ops_cu_5640029412anon_k_spillEv
    0 bytes stack frame, 16 bytes spill stores, 16 bytes spill loads
ptxas info    : Used 140 registers, 16384 bytes smem, 384 bytes cmem[0]
"""

SYNTHETIC_ANON_PATH_B_LOG = """
ptxas info    : Compiling entry function '_ZN2vx8mistral547_GLOBAL__N__deadbeef_14_tpep_pf_ops_cu_cafebabe12anon_k_spillEv' for 'sm_70'
ptxas info    : Function properties for _ZN2vx8mistral547_GLOBAL__N__deadbeef_14_tpep_pf_ops_cu_cafebabe12anon_k_spillEv
    0 bytes stack frame, 16 bytes spill stores, 16 bytes spill loads
ptxas info    : Used 140 registers, 16384 bytes smem, 384 bytes cmem[0]
"""


def run_audit(script: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-I", str(script), *args],
        text=True,
        capture_output=True,
        check=False,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", type=Path, required=True)
    opts = ap.parse_args()
    script = opts.script.resolve()
    assert script.is_file(), f"audit script not found: {script}"

    with tempfile.TemporaryDirectory(prefix="vx_ptxas_test_") as td:
        tmp = Path(td)
        clean_log = tmp / "clean.log"
        viol_log = tmp / "viol.log"
        reg_log = tmp / "reg.log"
        dup_log = tmp / "dup.log"
        empty_log = tmp / "empty.log"
        allow_json = tmp / "allowlist.json"
        dump_json = tmp / "metrics.json"

        clean_log.write_text(SYNTHETIC_CLEAN_LOG, encoding="utf-8")
        viol_log.write_text(SYNTHETIC_VIOLATION_LOG, encoding="utf-8")
        reg_log.write_text(SYNTHETIC_REGRESSION_LOG, encoding="utf-8")
        dup_log.write_text(SYNTHETIC_DUPLICATE_TU_LOG, encoding="utf-8")
        empty_log.write_text("no ptxas lines here\n", encoding="utf-8")

        # 1. Clean zero-spill <=128-reg log must PASS with --require-kernels.
        r1 = run_audit(script, str(clean_log), "--require-kernels", "--summary", "--json-out", str(dump_json))
        assert r1.returncode == 0, f"clean log failed: rc={r1.returncode}\n{r1.stdout}\n{r1.stderr}"
        metrics = json.loads(dump_json.read_text(encoding="utf-8"))
        assert len(metrics) == 2, f"expected 2 parsed kernels, got {len(metrics)}"
        assert any(m["regs"] == 128 and m["lmem"] == 0 for m in metrics)

        # 2. Spilling / >128-reg log without allowlist must FAIL (exit 1).
        r2 = run_audit(script, str(viol_log), "--require-kernels")
        assert r2.returncode == 1, f"expected rc=1 on violations, got {r2.returncode}\n{r2.stdout}\n{r2.stderr}"
        assert "spilling_moe_k" in r2.stderr and "high_reg_clean" in r2.stderr

        # 3. --dump-allowlist writes exact bounded allowlist, then re-auditing same log PASSES.
        r3 = run_audit(script, str(viol_log), "--dump-allowlist", str(allow_json), "--summary")
        assert r3.returncode == 0, f"dump-allowlist failed: {r3.stderr}"
        al_data = json.loads(allow_json.read_text(encoding="utf-8"))
        assert len(al_data["allowlist"]) == 2, f"expected 2 allowlist entries, got {al_data}"

        r4 = run_audit(script, str(viol_log), "--allowlist", str(allow_json), "--require-kernels", "--summary")
        assert r4.returncode == 0, f"allowlisted baseline failed: {r4.stderr}\n{r4.stdout}"

        # 4. Regression above allowlisted baseline (spill_stores 32 -> 48) must FAIL (exit 1).
        r5 = run_audit(script, str(reg_log), "--allowlist", str(allow_json), "--require-kernels")
        assert r5.returncode == 1, f"expected regression to fail, got rc={r5.returncode}"
        assert "REGRESSION" in r5.stderr and "spill_st=48B>32B" in r5.stderr

        # 5. Duplicate TU instantiations keep worst-case metrics and fail audit.
        r6 = run_audit(script, str(dup_log), "--require-kernels")
        assert r6.returncode == 1, f"duplicate TU worst-case spill should fail, got {r6.returncode}"
        assert "lmem=64B>0B" in r6.stderr and "regs=136>128" in r6.stderr

        # 6. Empty log with --require-kernels must fail with exit 2.
        r7 = run_audit(script, str(empty_log), "--require-kernels")
        assert r7.returncode == 2, f"expected rc=2 on empty log with --require-kernels, got {r7.returncode}"

        # 7. Anonymous-namespace build-path hashes normalize stably across build dirs
        #    (even when enclosing namespace ends in a digit like `8mistral5`).
        anon_a = tmp / "anon_a.log"
        anon_b = tmp / "anon_b.log"
        anon_al = tmp / "anon_allowlist.json"
        anon_a.write_text(SYNTHETIC_ANON_PATH_A_LOG, encoding="utf-8")
        anon_b.write_text(SYNTHETIC_ANON_PATH_B_LOG, encoding="utf-8")
        r8 = run_audit(script, str(anon_a), "--dump-allowlist", str(anon_al))
        assert r8.returncode == 0, f"anon dump failed: {r8.stderr}"
        anon_data = json.loads(anon_al.read_text(encoding="utf-8"))
        expected_key = "sm_70::_ZN2vx8mistral5_GLOBAL__N__14_tpep_pf_ops_cu12anon_k_spillEv"
        assert expected_key in anon_data["allowlist"], f"expected normalized key {expected_key}, got {list(anon_data['allowlist'].keys())}"
        r9 = run_audit(script, str(anon_b), "--allowlist", str(anon_al), "--require-kernels")
        assert r9.returncode == 0, f"anon cross-path lookup failed: {r9.stderr}\n{r9.stdout}"

    print("PASS: test_audit_ptxas_spills offline parser, allowlist, and regression checks verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
