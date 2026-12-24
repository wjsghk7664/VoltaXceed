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

SYNTHETIC_UNMEASURED_STUB_LOG = """
ptxas info    : Compiling entry function '_ZN2vx4kern13unmeasured_fnEv' for 'sm_70'
"""

SYNTHETIC_MIXED_UNMEASURED_LOG = (
    SYNTHETIC_CLEAN_LOG
    + """
ptxas info    : Compiling entry function '_ZN2vx4kern16truncated_kernelEv' for 'sm_70'
ptxas info    : Function properties for _ZN2vx4kern16truncated_kernelEv
"""
)

SYNTHETIC_DUP_TRUNCATED_SECOND_TU_LOG = """
ptxas info    : Compiling entry function '_ZN2vx4kern9dup_k_oneEv' for 'sm_70'
ptxas info    : Function properties for _ZN2vx4kern9dup_k_oneEv
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 64 registers, 16384 bytes smem, 384 bytes cmem[0]
ptxas info    : Compiling entry function '_ZN2vx4kern9dup_k_oneEv' for 'sm_70'
ptxas info    : Function properties for _ZN2vx4kern9dup_k_oneEv
"""

SYNTHETIC_MISSING_REGS_LINE_LOG = (
    SYNTHETIC_CLEAN_LOG
    + """
ptxas info    : Compiling entry function '_ZN2vx4kern14high_reg_cleanEv' for 'sm_70'
ptxas info    : Function properties for _ZN2vx4kern14high_reg_cleanEv
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
"""
)

SYNTHETIC_MISSING_SPILLS_LINE_LOG = (
    SYNTHETIC_CLEAN_LOG
    + """
ptxas info    : Compiling entry function '_ZN2vx4kern15missing_spills_kEv' for 'sm_70'
ptxas info    : Used 64 registers, 16384 bytes smem, 384 bytes cmem[0]
"""
)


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

        # 8. Unmeasured entry stubs (no Used N registers / stack frame line) must FAIL with exit 2 under --require-kernels.
        unmeas_log = tmp / "unmeasured.log"
        mixed_unmeas_log = tmp / "mixed_unmeasured.log"
        unmeas_log.write_text(SYNTHETIC_UNMEASURED_STUB_LOG, encoding="utf-8")
        mixed_unmeas_log.write_text(SYNTHETIC_MIXED_UNMEASURED_LOG, encoding="utf-8")
        r10 = run_audit(script, str(unmeas_log), "--require-kernels")
        assert r10.returncode == 2, f"expected rc=2 for unmeasured stub, got {r10.returncode}\n{r10.stdout}\n{r10.stderr}"
        r11 = run_audit(script, str(mixed_unmeas_log), "--require-kernels")
        assert r11.returncode == 2, f"expected rc=2 for mixed unmeasured entry, got {r11.returncode}\n{r11.stdout}\n{r11.stderr}"
        assert "UNMEASURED" in r11.stderr and "truncated_kernel" in r11.stderr

        # 9. Duplicate TU where the 2nd TU record lost its measurement lines MUST fail (OR-merge must not hide it).
        dup_trunc_log = tmp / "dup_truncated_tu2.log"
        dup_trunc_log.write_text(SYNTHETIC_DUP_TRUNCATED_SECOND_TU_LOG, encoding="utf-8")
        r12 = run_audit(script, str(dup_trunc_log), "--require-kernels")
        assert r12.returncode == 2, f"expected rc=2 for truncated 2nd duplicate TU, got {r12.returncode}\n{r12.stdout}\n{r12.stderr}"
        assert "UNMEASURED" in r12.stderr and "dup_k_one" in r12.stderr

        # 10. Entry kernel with its 'Used N registers' line stripped MUST fail under --require-kernels.
        miss_regs_log = tmp / "missing_regs.log"
        miss_regs_log.write_text(SYNTHETIC_MISSING_REGS_LINE_LOG, encoding="utf-8")
        r13 = run_audit(script, str(miss_regs_log), "--require-kernels")
        assert r13.returncode == 2, f"expected rc=2 for missing Used registers line, got {r13.returncode}\n{r13.stdout}\n{r13.stderr}"
        assert "UNMEASURED" in r13.stderr and "missing_regs" in r13.stderr and "high_reg_clean" in r13.stderr

        # 11. Entry kernel with 'Used N registers' but missing stack/spill line MUST fail under --require-kernels.
        miss_spills_log = tmp / "missing_spills.log"
        miss_spills_log.write_text(SYNTHETIC_MISSING_SPILLS_LINE_LOG, encoding="utf-8")
        r14 = run_audit(script, str(miss_spills_log), "--require-kernels")
        assert r14.returncode == 2, f"expected rc=2 for missing spill line, got {r14.returncode}\n{r14.stdout}\n{r14.stderr}"
        assert "UNMEASURED" in r14.stderr and "missing_spills" in r14.stderr and "missing_spills_k" in r14.stderr

        # 12. Real repo allowlist regression gate (Codex P1-7 & R2 P2):
        #     Independently inject 8 B stack/spill into pf_gdn_gch6_kernel and pf_gdn_gch6_tpep_kernel
        #     (each MUST fail CI exit 1 on its own), and verify clean 0 B stack/spill passes.
        real_allowlist = Path(script).resolve().parent / "ptxas_spill_allowlist.json"
        assert real_allowlist.is_file(), f"missing repo allowlist at {real_allowlist}"
        gch6_sym = "_ZN2vx4kern18pf_gdn_gch6_kernelEPKNS0_7PfGroupEPKNS_4exec11RequestSlotENS0_5PoolsEiPKfSA_SA_SA_SA_NS0_4DimsEPfiPj"
        gch6_tpep_sym = "_ZN2vx3gpu47_GLOBAL__N__050824b0_14_tpep_pf_ops_cu_5640029423pf_gdn_gch6_tpep_kernelEPKNS_4kern7PfGroupEPKNS_4exec11RequestSlotENS2_5PoolsEiPKfSC_SC_SC_SC_NS2_4DimsEPfiPj"
        for tag, sym, regs in (
            ("gch6", gch6_sym, 252),
            ("gch6_tpep", gch6_tpep_sym, 248),
        ):
            inj_log = tmp / f"{tag}_injected_spill.log"
            inj_log.write_text(
                f"""\
ptxas info    : Compiling entry function '{sym}' for 'sm_70'
ptxas info    : Function properties for {sym}
    8 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads
ptxas info    : Used {regs} registers, used 1 barriers, 712 bytes cmem[0]
""",
                encoding="utf-8",
            )
            r_inj = run_audit(script, str(inj_log), "--allowlist", str(real_allowlist), "--require-kernels")
            assert r_inj.returncode == 1, f"expected rc=1 when spill re-injected into {tag}, got {r_inj.returncode}\n{r_inj.stdout}\n{r_inj.stderr}"
            assert "REGRESSION" in r_inj.stderr and "stack=8B>0B" in r_inj.stderr and "spill_st=8B>0B" in r_inj.stderr and "spill_ld=8B>0B" in r_inj.stderr

        clean_gch6_log = tmp / "gch6_clean.log"
        clean_gch6_log.write_text(
            f"""\
ptxas info    : Compiling entry function '{gch6_sym}' for 'sm_70'
ptxas info    : Function properties for {gch6_sym}
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 252 registers, used 1 barriers, 712 bytes cmem[0]
ptxas info    : Compiling entry function '{gch6_tpep_sym}' for 'sm_70'
ptxas info    : Function properties for {gch6_tpep_sym}
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 248 registers, used 1 barriers, 712 bytes cmem[0]
""",
            encoding="utf-8",
        )
        r16 = run_audit(script, str(clean_gch6_log), "--allowlist", str(real_allowlist), "--require-kernels")
        assert r16.returncode == 0, f"expected rc=0 for 0B-spill pf_gdn_gch6_kernel, got {r16.returncode}\n{r16.stdout}\n{r16.stderr}"

        # 13. UTF-16LE / UTF-16BE (Windows PowerShell `>` redirection) & UTF-8 BOM log decoding.
        utf16le_log = tmp / "clean_utf16le.log"
        utf16be_log = tmp / "clean_utf16be.log"
        utf8bom_log = tmp / "clean_utf8bom.log"
        utf16le_log.write_bytes(b"\xff\xfe" + SYNTHETIC_CLEAN_LOG.encode("utf-16-le"))
        utf16be_log.write_bytes(b"\xfe\xff" + SYNTHETIC_CLEAN_LOG.encode("utf-16-be"))
        utf8bom_log.write_bytes(b"\xef\xbb\xbf" + SYNTHETIC_CLEAN_LOG.encode("utf-8"))
        for enc_tag, enc_path in (("utf16le", utf16le_log), ("utf16be", utf16be_log), ("utf8bom", utf8bom_log)):
            enc_dump = tmp / f"metrics_{enc_tag}.json"
            r_enc = run_audit(script, str(enc_path), "--require-kernels", "--json-out", str(enc_dump))
            assert r_enc.returncode == 0, f"{enc_tag} log failed: rc={r_enc.returncode}\n{r_enc.stdout}\n{r_enc.stderr}"
            enc_metrics = json.loads(enc_dump.read_text(encoding="utf-8"))
            assert len(enc_metrics) == 2, f"{enc_tag}: expected 2 parsed kernels, got {len(enc_metrics)}"

    print("PASS: test_audit_ptxas_spills offline parser, allowlist, and regression checks verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
