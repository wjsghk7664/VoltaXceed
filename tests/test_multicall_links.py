#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Verify multicall `vx` symlink dispatch (vx-serve, vx-spec, vx-tier, vx-prefill)."""
from __future__ import annotations

import argparse
import hashlib
import io
import os
import platform
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path


def run_check(bin_path: Path, args: list[str], expect_rc: int, expect_substr: str) -> None:
    if not bin_path.exists():
        raise AssertionError(f"missing multicall link: {bin_path}")
    if not bin_path.is_symlink():
        raise AssertionError(f"expected relative symlink at {bin_path}, found regular file")
    target = os.readlink(bin_path)
    if target != "vx":
        raise AssertionError(f"expected {bin_path} -> 'vx', got {target!r}")
    proc = subprocess.run(
        [str(bin_path), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    combined = proc.stdout + proc.stderr
    if proc.returncode != expect_rc:
        raise AssertionError(
            f"{bin_path.name} {' '.join(args)} returned {proc.returncode} (expected {expect_rc})\n{combined}"
        )
    if expect_substr and expect_substr not in combined:
        raise AssertionError(
            f"{bin_path.name} {' '.join(args)} missing expected text {expect_substr!r}\n{combined}"
        )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_tarball(out_tar: Path, pkg_name: str, files: dict[str, bytes], symlinks: dict[str, str]) -> None:
    with tarfile.open(out_tar, "w:gz") as tf:
        for rel, data in files.items():
            ti = tarfile.TarInfo(name=f"{pkg_name}/{rel}")
            ti.size = len(data)
            ti.mode = 0o755
            tf.addfile(ti, io.BytesIO(data))
        for rel, target in symlinks.items():
            ti = tarfile.TarInfo(name=f"{pkg_name}/{rel}")
            ti.type = tarfile.SYMTYPE
            ti.linkname = target
            ti.mode = 0o777
            tf.addfile(ti)


def run_install_sh_regression() -> None:
    """Offline POSIX sh regression for scripts/install.sh (--arch on all-in-one + symlink rollback)."""
    repo_root = Path(__file__).resolve().parent.parent
    install_sh = repo_root / "scripts" / "install.sh"
    if not install_sh.is_file() or shutil.which("sh") is None:
        return

    mach = platform.machine().lower()
    if mach in ("x86_64", "amd64"):
        plat = "linux-x86_64"
    elif mach in ("aarch64", "arm64"):
        plat = "linux-arm64"
    else:
        return

    with tempfile.TemporaryDirectory(prefix="vx_install_sh_test_") as td:
        root = Path(td)
        serve_dir = root / "release_files"
        serve_dir.mkdir()
        fake_bin = root / "fake_bin"
        fake_bin.mkdir()
        install_dir = root / "install_bin"
        home_dir = root / "home"
        home_dir.mkdir()

        # Fake curl serving local files by URL basename (exercises unmodified install.sh under POSIX sh).
        fake_curl = fake_bin / "curl"
        fake_curl.write_text(
            "#!/usr/bin/env sh\n"
            "set -eu\n"
            "out=''\n"
            "url=''\n"
            "while [ $# -gt 0 ]; do\n"
            "  case \"$1\" in\n"
            "    -o) out=\"$2\"; shift 2 ;;\n"
            "    -*) shift ;;\n"
            "    *) url=\"$1\"; shift ;;\n"
            "  esac\n"
            "done\n"
            "base=\"$(basename \"$url\")\"\n"
            "src=\"$VX_FAKE_SERVE_DIR/$base\"\n"
            "if [ ! -f \"$src\" ]; then exit 22; fi\n"
            "if [ -n \"$out\" ]; then cp \"$src\" \"$out\"; else cat \"$src\"; fi\n",
            encoding="utf-8",
        )
        fake_curl.chmod(fake_curl.stat().st_mode | stat.S_IXUSR)

        def run_installer(args: list[str], extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
            env = os.environ.copy()
            env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"
            env["HOME"] = str(home_dir)
            env["VX_FAKE_SERVE_DIR"] = str(serve_dir)
            if extra_env:
                env.update(extra_env)
            return subprocess.run(
                ["sh", str(install_sh), *args],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
            )

        # 1) All-in-one multicall tarball with legacy `--arch sm80-sm86` MUST succeed.
        aio_name = f"cudaxceed-v1.0.1-{plat}-cuda12.9.tar.gz"
        aio_tar = serve_dir / aio_name
        _make_tarball(
            aio_tar,
            f"cudaxceed-v1.0.1-{plat}-cuda12.9",
            files={"bin/vx": b"#!/bin/sh\necho MULTICALL_VX\n"},
            symlinks={
                "bin/vx-serve": "vx",
                "bin/vx-spec": "vx",
                "bin/vx-tier": "vx",
                "bin/vx-prefill": "vx",
            },
        )
        (serve_dir / "SHA256SUMS.txt").write_text(
            f"{_sha256_file(aio_tar)}  {aio_name}\n", encoding="utf-8"
        )

        r1 = run_installer(["--version", "v1.0.1", "--arch", "sm80-sm86", "--install-dir", str(install_dir)])
        if r1.returncode != 0:
            raise AssertionError(f"install.sh --arch sm80-sm86 failed on all-in-one tarball:\n{r1.stdout}\n{r1.stderr}")
        if not (install_dir / "vx").is_file() or (install_dir / "vx").is_symlink():
            raise AssertionError("expected real binary at install_dir/vx after multicall install")
        for link in ("vx-serve", "vx-spec", "vx-tier", "vx-prefill"):
            lp = install_dir / link
            if not lp.is_symlink() or os.readlink(lp) != "vx":
                raise AssertionError(f"expected symlink {lp} -> vx")

        # 2) Bogus --arch on all-in-one tarball MUST fail closed.
        r2 = run_installer(["--version", "v1.0.1", "--arch", "sm999-invalid", "--install-dir", str(install_dir)])
        if r2.returncode == 0:
            raise AssertionError("install.sh accepted invalid --arch sm999-invalid")

        # 3) Single-SM fork tarball MUST NOT match a different --arch.
        fork_name = f"voltaxceed-v1.0.1-{plat}-cuda12.9-sm70.tar.gz"
        fork_tar = serve_dir / fork_name
        _make_tarball(
            fork_tar,
            f"voltaxceed-v1.0.1-{plat}-cuda12.9-sm70",
            files={"bin/vx": b"#!/bin/sh\necho VOLTA_VX\n"},
            symlinks={},
        )
        (serve_dir / "SHA256SUMS.txt").write_text(
            f"{_sha256_file(fork_tar)}  {fork_name}\n", encoding="utf-8"
        )
        r3 = run_installer(
            ["--version", "v1.0.1", "--arch", "sm120a", "--install-dir", str(install_dir)],
            extra_env={"VX_ASSET_PREFIX": "voltaxceed"},
        )
        if r3.returncode == 0:
            raise AssertionError("install.sh matched --arch sm120a to sm70-only fork tarball")

        # 4) Rollback from multicall symlinks to standalone binaries MUST NOT overwrite vx via symlink!
        legacy_name = f"cudaxceed-v1.0.0-{plat}-cuda12.9-sm80-sm86.tar.gz"
        legacy_tar = serve_dir / legacy_name
        _make_tarball(
            legacy_tar,
            f"cudaxceed-v1.0.0-{plat}-cuda12.9-sm80-sm86",
            files={
                "bin/vx": b"#!/bin/sh\necho STANDALONE_VX\n",
                "bin/vx-serve": b"#!/bin/sh\necho STANDALONE_SERVE\n",
                "bin/vx-spec": b"#!/bin/sh\necho STANDALONE_SPEC\n",
            },
            symlinks={},
        )
        (serve_dir / "SHA256SUMS.txt").write_text(
            f"{_sha256_file(legacy_tar)}  {legacy_name}\n", encoding="utf-8"
        )
        r4 = run_installer(["--version", "v1.0.0", "--arch", "sm80-sm86", "--install-dir", str(install_dir)])
        if r4.returncode != 0:
            raise AssertionError(f"install.sh standalone rollback failed:\n{r4.stdout}\n{r4.stderr}")
        for name, expected in (
            ("vx", b"STANDALONE_VX"),
            ("vx-serve", b"STANDALONE_SERVE"),
            ("vx-spec", b"STANDALONE_SPEC"),
        ):
            bp = install_dir / name
            if bp.is_symlink():
                raise AssertionError(f"{bp} remained a symlink after standalone rollback")
            got = bp.read_bytes()
            if expected not in got:
                raise AssertionError(f"{bp} payload corrupted during rollback: got {got!r}, expected {expected!r}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin-dir", required=True)
    ap.add_argument("--cuda", action="store_true")
    args = ap.parse_args()

    bin_dir = Path(args.bin_dir)
    vx_bin = bin_dir / "vx"
    if not vx_bin.is_file() or vx_bin.is_symlink():
        raise AssertionError(f"expected real executable at {vx_bin}")

    run_check(bin_dir / "vx-serve", ["--help"], 0, "serve")
    run_check(bin_dir / "vx-spec", ["--help"], 0, "vx-spec")
    run_check(bin_dir / "vx-spec", ["selftest"], 0, "")
    if args.cuda:
        run_check(bin_dir / "vx-tier", ["--help"], 0, "vx-tier")
        run_check(bin_dir / "vx-prefill", ["--help"], 0, "vx-prefill")

    run_install_sh_regression()
    print(f"test_multicall_links: PASS (cuda={args.cuda})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
