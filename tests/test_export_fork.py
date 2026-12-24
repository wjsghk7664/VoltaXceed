#!/usr/bin/env python3
"""Self-test for scripts/export_fork.py (verifies lean Dense export + MoE profile export)."""
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def assert_exported_include_closure(dest: Path, cx_root: Path) -> None:
    """Verify every project-local #include in an exported lean Dense tree resolves inside dest."""
    inc_re = re.compile(r'^\s*#\s*include\s*([<"])([^>"]+)[>"]', re.M)
    dest_dirs = [dest / "src", dest / "third_party"]
    cx_dirs = [cx_root / "src" / "dense", cx_root / "src", cx_root / "third_party"]
    missing: list[str] = []
    for root_dir in (dest / "src", dest / "tests"):
        for f in sorted(root_dir.rglob("*")):
            if not f.is_file() or f.suffix.lower() not in {".h", ".hpp", ".cuh", ".cpp", ".cu", ".c", ".inl"}:
                continue
            txt = f.read_text(encoding="utf-8", errors="ignore")
            for kind, target in inc_re.findall(txt):
                cand_dirs = [f.parent] + dest_dirs if kind == '"' else dest_dirs + [f.parent]
                if any((d / target).is_file() for d in cand_dirs):
                    continue
                # Only fail if this header exists inside CUDAXceed (i.e., not a system/CUDA header)
                if any((d / target).is_file() for d in cx_dirs):
                    missing.append(f"{f.relative_to(dest).as_posix()} -> {kind}{target}")
    assert not missing, f"Missing transitive project headers in {dest.name}: {missing}"


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    exporter = root / "scripts" / "export_fork.py"
    assert exporter.is_file(), f"Missing {exporter}"

    with tempfile.TemporaryDirectory(prefix="cx_export_test_") as td:
        out_root = Path(td)
        # 1. Test lean Dense export (voltaxceed-dense)
        dst_vxd = out_root / "VoltaXceed-Dense"
        subprocess.run(
            [sys.executable, str(exporter), "--target", "voltaxceed-dense", "--dest", str(dst_vxd)],
            check=True,
        )
        assert (dst_vxd / "CMakeLists.txt").is_file()
        assert (dst_vxd / "src" / "cli" / "axd_main.cpp").is_file()
        assert (dst_vxd / "src" / "cli" / "vx_dense_only_main.cpp").is_file()
        assert (dst_vxd / "src" / "engine" / "tp2_engine.cu").is_file()
        assert (dst_vxd / "src" / "engine" / "pp_engine.cu").is_file()
        assert (dst_vxd / "src" / "arch" / "arch_pack_dense_stub.cpp").is_file()
        assert (dst_vxd / ".github" / "workflows" / "ci.yml").is_file()
        assert (dst_vxd / "tools" / "fitq128" / "convert_hf_dflash_fitq.py").is_file()
        assert (dst_vxd / "tools" / "vtq128" / "convert_hf_dense_vtq.py").is_file()
        assert not (dst_vxd / "tools" / "blackwell").exists()
        assert (dst_vxd / "scripts" / "install.sh").is_file()
        assert (dst_vxd / "scripts" / "install.ps1").is_file()
        # Must NOT contain MoE dead weight
        assert not (dst_vxd / "src" / "ds41").exists()
        assert not (dst_vxd / "src" / "mistral5").exists()
        assert not (dst_vxd / "src" / "gemma4").exists()
        files_vxd = [p for p in dst_vxd.rglob("*") if p.is_file()]
        assert 100 <= len(files_vxd) <= 240, f"Unexpected lean dense file count: {len(files_vxd)}"
        assert_exported_include_closure(dst_vxd, root)

        # 2. Test AdaXceed-Dense lean export
        dst_adx = out_root / "AdaXceed-Dense"
        subprocess.run(
            [sys.executable, str(exporter), "--target", "adaxceed-dense", "--dest", str(dst_adx)],
            check=True,
        )
        cm_adx = (dst_adx / "CMakeLists.txt").read_text(encoding="utf-8")
        assert "project(AdaXceedDense VERSION 1.0.0" in cm_adx
        assert "add_executable(adx " in cm_adx
        assert "src/server/protocol_adapters.cpp" in cm_adx
        assert "src/server/openai_server.cpp" in cm_adx
        assert "CX_PTXAS_AUDIT" in cm_adx
        assert "CMAKE_CUDA_ARCHITECTURES" in cm_adx
        assert 'CMAKE_VERSION VERSION_LESS "3.26"' in cm_adx
        assert (dst_adx / "tools" / "blackwell" / "convert_hf_dense_blackwell.py").is_file()
        assert (dst_adx / "tools" / "blackwell" / "convert_hf_dflash_blackwell.py").is_file()
        assert (dst_adx / "tools" / "blackwell" / "convert_hf_gemma4_mmproj_blackwell.py").is_file()
        assert (dst_adx / "tools" / "blackwell" / "convert_hf_mmproj_blackwell.py").is_file()
        assert (dst_adx / "tools" / "blackwell" / "convert_hf_muse_glimmer_blackwell.py").is_file()
        assert not (dst_adx / "tools" / "blackwell" / "convert_hf_mistral5_blackwell.py").exists()
        assert not (dst_adx / "tools" / "blackwell" / "convert_hf_qwen4exp_blackwell.py").exists()

        # 3. Test BlackwellXceed-Dense ARM64 sm_121a + CI
        dst_bxd = out_root / "BlackwellXceed-Dense"
        subprocess.run(
            [sys.executable, str(exporter), "--target", "blackwellxceed-dense", "--dest", str(dst_bxd)],
            check=True,
        )
        ci_bxd = (dst_bxd / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        assert "build-linux-arm64-sm121a" in ci_bxd
        assert "fitq_encoder vtq_encoder" in ci_bxd
        assert (dst_bxd / "tools" / "blackwell" / "convert_hf_dense_blackwell.py").is_file()

        # 4. Test MoE profile export (amperexceed)
        dst_ax = out_root / "AmpereXceed"
        subprocess.run(
            [sys.executable, str(exporter), "--target", "amperexceed", "--dest", str(dst_ax)],
            check=True,
        )
        prof_ax = (dst_ax / "fork" / "profile.cmake").read_text(encoding="utf-8")
        assert 'CX_BRAND_NAME "AmpereXceed"' in prof_ax
        assert 'CX_FORK_VERSION "1.0.0"' in prof_ax
        ci_ax = (dst_ax / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        assert "share/amperexceed/" in ci_ax
        assert "licenses/amperexceed/" in ci_ax
        assert "share/cudaxceed" not in ci_ax
        assert "licenses/cudaxceed" not in ci_ax

    print("test_export_fork: ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
