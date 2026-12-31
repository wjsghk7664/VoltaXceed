#!/usr/bin/env python3
"""Self-test for scripts/export_fork.py (verifies all 12 targets: 6 lean Dense + 6 MoE forks)."""
import re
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

        # 1. Export all 12 targets via --target all --dest-root
        subprocess.run(
            [sys.executable, str(exporter), "--target", "all", "--dest-root", str(out_root)],
            check=True,
        )

        # Verify all 6 lean Dense targets
        dense_specs = [
            ("VoltaXceed-Dense", "VoltaXceedDense", "vxd", "VXD", "CX_ARCH_PACK_VOLTA=1"),
            ("TuringXceed-Dense", "TuringXceedDense", "txd", "TXD", "CX_ARCH_PACK_TURING=1"),
            ("AmpereXceed-Dense", "AmpereXceedDense", "axd", "AXD", "CX_ARCH_PACK_AMPERE=1"),
            ("AdaXceed-Dense", "AdaXceedDense", "adx", "ADX", "CX_ARCH_PACK_ADA=1"),
            ("HopperXceed-Dense", "HopperXceedDense", "hxd", "HXD", "CX_ARCH_PACK_HOPPER=1"),
            ("BlackwellXceed-Dense", "BlackwellXceedDense", "bxd", "BXD", "CX_ARCH_PACK_BLACKWELL=1"),
        ]
        for repo_name, proj_name, bin_name, pfx, pack_def in dense_specs:
            dst = out_root / repo_name
            assert dst.is_dir(), f"Missing dense export dir: {dst}"
            cm_txt = (dst / "CMakeLists.txt").read_text(encoding="utf-8")
            assert f"project({proj_name} VERSION 1.2.1" in cm_txt
            assert f"add_executable({bin_name} " in cm_txt
            assert f"option({pfx}_CUDA " in cm_txt
            assert pack_def in cm_txt
            if repo_name in ("AmpereXceed-Dense", "AdaXceed-Dense", "HopperXceed-Dense", "BlackwellXceed-Dense"):
                assert "CX_ARCH_HAS_SM80_PLUS=1" in cm_txt
            assert "src/model/engram_adapter.cpp" in cm_txt
            assert "src/server/protocol_adapters.cpp" in cm_txt
            assert "src/server/openai_server.cpp" in cm_txt
            assert "CX_PTXAS_AUDIT" in cm_txt
            assert "CMAKE_CUDA_ARCHITECTURES" in cm_txt
            assert 'CMAKE_VERSION VERSION_LESS "3.26"' in cm_txt
            assert (dst / "LICENSE").is_file()
            assert (dst / "THIRD_PARTY_NOTICES.md").is_file()
            assert (dst / "src" / "cli" / "axd_main.cpp").is_file()
            assert (dst / "src" / "cli" / "vx_dense_only_main.cpp").is_file()
            assert (dst / "src" / "model" / "engram_adapter.cpp").is_file()
            assert (dst / "src" / "engine" / "tp2_engine.cu").is_file()
            assert (dst / "src" / "engine" / "pp_engine.cu").is_file()
            assert (dst / "src" / "arch" / "arch_pack_dense_stub.cpp").is_file()
            assert (dst / ".github" / "workflows" / "ci.yml").is_file()
            assert (dst / ".github" / "workflows" / "release.yml").is_file()
            assert (dst / ".github" / "FUNDING.yml").is_file()
            assert (dst / "tools" / "fitq128" / "convert_hf_dflash_fitq.py").is_file()
            assert (dst / "tools" / "vtq128" / "convert_hf_dense_vtq.py").is_file()
            assert (dst / "scripts" / "install.sh").is_file()
            assert (dst / "scripts" / "install.ps1").is_file()
            # Must NOT contain MoE dead weight
            for moe_dir in ("ds41", "hy4", "mistral5", "gemma4"):
                assert not (dst / "src" / moe_dir).exists(), f"Unexpected MoE dir src/{moe_dir} in {repo_name}"
            files = [p for p in dst.rglob("*") if p.is_file()]
            assert 100 <= len(files) <= 250, f"Unexpected lean dense file count in {repo_name}: {len(files)}"
            assert_exported_include_closure(dst, root)

        # Target-specific Dense assertions
        dst_vxd = out_root / "VoltaXceed-Dense"
        assert not (dst_vxd / "tools" / "blackwell").exists()

        dst_txd = out_root / "TuringXceed-Dense"
        assert (dst_txd / "src" / "arch" / "turing" / "turingq_imma4_sm75.cuh").is_file()
        assert (dst_txd / "tools" / "turing" / "verify_turingq_imma4.py").is_file()
        assert 'set(TXD_CUDA_ARCH "75-real")' in (dst_txd / "CMakeLists.txt").read_text(encoding="utf-8")

        dst_adx = out_root / "AdaXceed-Dense"
        for bt in (
            "convert_hf_dense_blackwell.py",
            "convert_hf_dflash_blackwell.py",
            "convert_hf_gemma4_mmproj_blackwell.py",
            "convert_hf_mmproj_blackwell.py",
            "convert_hf_muse_glimmer_blackwell.py",
        ):
            assert (dst_adx / "tools" / "blackwell" / bt).is_file()
        assert not (dst_adx / "tools" / "blackwell" / "convert_hf_mistral5_blackwell.py").exists()
        assert not (dst_adx / "tools" / "blackwell" / "convert_hf_qwen4exp_blackwell.py").exists()

        dst_hxd = out_root / "HopperXceed-Dense"
        assert (dst_hxd / "src" / "arch" / "hopper" / "hopper_kernels.cu").is_file()
        assert (dst_hxd / "src" / "arch" / "hopper" / "hopper_decode_sm90.cuh").is_file()
        assert (dst_hxd / "src" / "arch" / "hopper" / "hopper_fa3_d128_sm90.cuh").is_file()
        assert (dst_hxd / "src" / "arch" / "hopper" / "hopper_wgmma.cuh").is_file()
        assert (dst_hxd / "src" / "arch" / "hopper" / "hopper_tma.cuh").is_file()
        assert (dst_hxd / "src" / "arch" / "hopper" / "hopper_pdl.cuh").is_file()
        assert (dst_hxd / "tests" / "hopper_policy_fixture.cpp").is_file()
        assert 'set(HXD_CUDA_ARCH "90a-real")' in (dst_hxd / "CMakeLists.txt").read_text(encoding="utf-8")
        assert "hxd" in (dst_hxd / "scripts" / "install.sh").read_text(encoding="utf-8")
        assert '"hxd.exe"' in (dst_hxd / "scripts" / "install.ps1").read_text(encoding="utf-8")

        dst_bxd = out_root / "BlackwellXceed-Dense"
        ci_bxd = (dst_bxd / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        cm_bxd = (dst_bxd / "CMakeLists.txt").read_text(encoding="utf-8")
        assert "build-linux-arm64-sm121a" in ci_bxd
        assert "cmake --build build-cuda -j 2" in ci_bxd
        assert "cmake --build build-arm64 -j 1" in ci_bxd
        assert "fitq_encoder" in cm_bxd and "vtq_encoder" in cm_bxd
        assert (dst_bxd / "tools" / "blackwell" / "convert_hf_dense_blackwell.py").is_file()
        assert (dst_bxd / "src" / "arch" / "blackwell" / "bw_datacenter_policy.h").is_file()
        assert (dst_bxd / "src" / "arch" / "blackwell" / "bw_tma_reduce.cuh").is_file()
        assert (dst_bxd / "src" / "arch" / "blackwell" / "bw_tcgen05_sm100.cuh").is_file()
        assert (dst_bxd / "src" / "arch" / "blackwell" / "bw_tcgen05_sm100.h").is_file()
        assert (dst_bxd / "src" / "arch" / "blackwell" / "bw_tcgen05_sm100.cu").is_file()
        assert (dst_bxd / "tests" / "blackwell_wave4_policy_fixture.cpp").is_file()
        assert "src/arch/blackwell/bw_tcgen05_sm100.cu" in cm_bxd
        assert '100a-real' in cm_bxd and '103a-real' in cm_bxd
        assert "blackwell-wave4-policy-fixture" in cm_bxd

        # Verify all 6 MoE + Dense specialized targets
        moe_specs = [
            ("VoltaXceed", "voltaxceed"),
            ("TuringXceed", "turingxceed"),
            ("AmpereXceed", "amperexceed"),
            ("AdaXceed", "adaxceed"),
            ("HopperXceed", "hopperxceed"),
            ("BlackwellXceed", "blackwellxceed"),
        ]
        for brand_name, slug in moe_specs:
            dst = out_root / brand_name
            assert dst.is_dir(), f"Missing MoE export dir: {dst}"
            assert (dst / "LICENSE").is_file()
            assert (dst / "THIRD_PARTY_NOTICES.md").is_file()
            prof = (dst / "fork" / "profile.cmake").read_text(encoding="utf-8")
            assert f'CX_BRAND_NAME "{brand_name}"' in prof
            assert 'CX_FORK_VERSION "1.2.1"' in prof
            assert (dst / ".github" / "workflows" / "release.yml").is_file()
            ci_txt = (dst / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
            assert f"share/{slug}/" in ci_txt
            assert f"licenses/{slug}/" in ci_txt
            assert "share/cudaxceed" not in ci_txt
            assert "licenses/cudaxceed" not in ci_txt
            assert (dst / ".github" / "FUNDING.yml").is_file()
            assert (dst / "assets" / "deepseek_v41_engram_meta.bin").is_file()
            assert (dst / "assets" / "deepseek_v41_popularity_L0_39.bin").is_file()
            assert (dst / "assets" / "qwen4_popularity.txt").is_file()

        # Verify --sync-existing preserves all 4-language READMEs on both Dense and MoE repos
        for slug, repo_name in (
            ("turingxceed-dense", "TuringXceed-Dense"),
            ("turingxceed", "TuringXceed"),
            ("hopperxceed-dense", "HopperXceed-Dense"),
            ("hopperxceed", "HopperXceed"),
        ):
            dst = out_root / repo_name
            sentinels = {}
            for md_name in ("README.md", "README.ko.md", "README.zh-CN.md", "README.ja.md"):
                marker = f"# {repo_name} {md_name} sentinel\n"
                (dst / md_name).write_text(marker, encoding="utf-8")
                sentinels[md_name] = marker
            subprocess.run(
                [sys.executable, str(exporter), "--target", slug, "--dest", str(dst), "--sync-existing"],
                check=True,
            )
            for md_name, marker in sentinels.items():
                assert (dst / md_name).read_text(encoding="utf-8") == marker, (
                    f"--sync-existing clobbered {repo_name}/{md_name}"
                )

    print("test_export_fork: ALL 12 TARGETS PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
