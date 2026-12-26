#!/usr/bin/env python3
"""Offline tests for scripts/vx_pull.py and `vx pull`."""
import argparse
import hashlib
import http.server
import importlib.util
import json
import os
import re
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
from pathlib import Path


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class FakeHFState:
    def __init__(self, files, redirect_port=None, bad_tree=False):
        self.files = files
        self.redirect_port = redirect_port
        self.bad_tree = bad_tree
        self.seen_auth = []
        self.redirect_seen_auth = []


def start_server(handler_cls):
    class ReusableTCPServer(socketserver.ThreadingTCPServer):
        allow_reuse_address = True

    srv = ReusableTCPServer(("127.0.0.1", 0), handler_cls)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, srv.server_address[1]


def run_cmd(cmd, env=None):
    return subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=60)


def _load_py_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec and spec.loader, f"cannot load module from {path}"
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_split_gguf_widths_and_completeness(script_path: Path):
    """P1 #7: Verify 4/5/6-digit split GGUF expansion, width matching, and fail-closed completeness."""
    vp = _load_py_module("_vx_pull_test_mod", script_path)

    # 1) Parser accepts matching 4/5/6-digit widths, rejects mismatched widths & invalid counts
    assert vp.parse_split_gguf_path("Model-0001-of-0002.gguf") == ("model", 1, 2, 4)
    assert vp.parse_split_gguf_path("Q4_K_M/Model-00002-of-00003.gguf") == ("q4_k_m/model", 2, 3, 5)
    assert vp.parse_split_gguf_path("Model-000001-of-000002.gguf") == ("model", 1, 2, 6)
    assert vp.parse_split_gguf_path("Model-0001-of-00002.gguf") is None, "mismatched digit widths must not match"
    assert vp.parse_split_gguf_path("Model-001-of-002.gguf") is None, "3-digit non-GGUF split must not match"
    assert vp.parse_split_gguf_path("Model-0001-of-0000.gguf") is None, "zero shard total must not match"

    # 2) --file expansion selects ALL shards for 4-digit, 5-digit, and 6-digit split GGUFs
    for width in (4, 5, 6):
        s1 = f"Model-{1:0{width}d}-of-{2:0{width}d}.gguf"
        s2 = f"Model-{2:0{width}d}-of-{2:0{width}d}.gguf"
        entries = [
            {"path": s1, "size": 100},
            {"path": s2, "size": 100},
            {"path": "other-Q8_0.gguf", "size": 50},
            {"path": "SHA256SUMS.txt", "size": 10},
        ]
        got = [e["path"] for e in vp.filter_selected_files(entries, [s1], None)]
        assert s1 in got and s2 in got, f"width={width}: expected both shards, got {got}"
        assert "other-Q8_0.gguf" not in got, f"width={width}: unexpected unrelated file in {got}"

    # 3) Missing shard fails closed (both with --file and unfiltered)
    for width in (4, 5, 6):
        s1 = f"Model-{1:0{width}d}-of-{2:0{width}d}.gguf"
        incomplete = [{"path": s1, "size": 100}, {"path": "config.json", "size": 10}]
        for globs in ([s1], []):
            raised = False
            try:
                vp.filter_selected_files(incomplete, globs, None)
            except vp.NonRetryablePullError as exc:
                raised = "incomplete split GGUF" in str(exc)
            assert raised, f"width={width} globs={globs}: expected incomplete split rejection"

    # 4) Mixed-width pair (4-digit shard 1 + 5-digit shard 2) must NOT combine and must fail closed
    mixed = [
        {"path": "Model-0001-of-0002.gguf", "size": 100},
        {"path": "Model-00002-of-00002.gguf", "size": 100},
    ]
    raised_mixed = False
    try:
        vp.filter_selected_files(mixed, ["Model-0001-of-0002.gguf"], None)
    except vp.NonRetryablePullError as exc:
        raised_mixed = "incomplete split GGUF" in str(exc)
    assert raised_mixed, "mixed-width shards must not combine into a valid split group"

    # 5) P1-6: _pick_next_serve_target scopes strictly to pulled files (never recommends preexisting larger Q8_0!)
    with tempfile.TemporaryDirectory() as td:
        cache_dir = Path(td)
        (cache_dir / "Q8_0").mkdir()
        (cache_dir / "Q4_K_M").mkdir()
        q8_s1 = cache_dir / "Q8_0" / "Model-00001-of-00002.gguf"
        q8_s2 = cache_dir / "Q8_0" / "Model-00002-of-00002.gguf"
        q4_s1 = cache_dir / "Q4_K_M" / "Model-0001-of-0002.gguf"
        q4_s2 = cache_dir / "Q4_K_M" / "Model-0002-of-0002.gguf"
        q8_s1.write_bytes(b"8" * 4096)
        q8_s2.write_bytes(b"8" * 4096)
        q4_s1.write_bytes(b"4" * 512)
        q4_s2.write_bytes(b"4" * 512)

        kind, target = vp._pick_next_serve_target(cache_dir, "org/model", selected_paths=[q4_s1, q4_s2])
        assert kind == "model", f"expected 'model', got {kind!r}"
        assert target == q4_s1, f"expected Q4_K_M shard 1 ({q4_s1}), got {target}"

        # Also test single-file Q4_K_M pulled into a cache with preexisting larger single Q8_0
        q8_single = cache_dir / "Model-Q8_0.gguf"
        q4_single = cache_dir / "Model-Q4_K_M.gguf"
        q8_single.write_bytes(b"8" * 8192)
        q4_single.write_bytes(b"4" * 1024)
        kind2, target2 = vp._pick_next_serve_target(cache_dir, "org/model", selected_paths=[q4_single])
        assert kind2 == "model" and target2 == q4_single, f"expected {q4_single}, got {target2}"


def test_install_sh_asset_selection(repo_root: Path):
    """P1 #1: Verify scripts/install.sh guards every grep with `--` and selects assets across main + all 10 forks."""
    install_sh = repo_root / "scripts" / "install.sh"
    text = install_sh.read_text(encoding="utf-8")

    # Static invariant: every grep invocation in scripts/install.sh must pass `--` before its pattern.
    grep_calls = re.findall(r"\bgrep\b[^\n|;&]+", text)
    assert len(grep_calls) >= 10, f"unexpectedly few grep calls in install.sh: {len(grep_calls)}"
    for call in grep_calls:
        assert " -- " in call, f"unguarded grep without `--` in scripts/install.sh: {call!r}"

    # Runtime verification with real POSIX sh + grep when available (e.g. Linux CI / Git Bash).
    sh_bin = shutil.which("dash") or shutil.which("sh") or shutil.which("bash")
    grep_bin = shutil.which("grep")
    if not (sh_bin and grep_bin):
        return

    # Extract the exact asset-selection block (between `ASSET=""` and `URL="$BASE_URL/$ASSET"`).
    m = re.search(r'(?ms)^ASSET=""\n.*?^fi\n\nif \[ -z "\$ASSET" \]; then.*?^fi', text)
    assert m, "failed to locate asset-selection block in scripts/install.sh"
    select_block = m.group(0)

    def run_select(assets_list, platform, variant, asset_prefix, arch_req="", detected_bucket="", detected_cc="", legacy_bucket=""):
        harness = (
            "set -eu\n"
            f'BRAND="Test"\n'
            f'REPO="wjsghk7664/Test"\n'
            f'TAG="v1.0.1"\n'
            f'PLATFORM="{platform}"\n'
            f'VARIANT="{variant}"\n'
            f'ASSET_PREFIX="{asset_prefix}"\n'
            f'ARCH_REQ="{arch_req}"\n'
            f'DETECTED_BUCKET="{detected_bucket}"\n'
            f'DETECTED_CC="{detected_cc}"\n'
            f'LEGACY_BUCKET="{legacy_bucket}"\n'
            "AVAILABLE_ASSETS=''\n"
            "AVAILABLE_ASSETS=\"$(cat)\"\n"
            + select_block
            + '\nprintf "%s\\n" "$ASSET"\n'
        )
        res = subprocess.run(
            [sh_bin, "-c", harness],
            input="\n".join(assets_list) + "\n",
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert res.returncode == 0, f"install.sh selection failed (rc={res.returncode}): {res.stderr}"
        lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
        return lines[-1] if lines else ""

    main_assets = [
        "cudaxceed-v1.0.1-linux-x86_64-host.tar.gz",
        "cudaxceed-v1.0.1-linux-x86_64-cuda12.9-sm70-sm75.tar.gz",
        "cudaxceed-v1.0.1-linux-x86_64-cuda12.9-sm80-sm86.tar.gz",
        "cudaxceed-v1.0.1-linux-x86_64-cuda12.9-sm89-sm90a.tar.gz",
        "cudaxceed-v1.0.1-linux-x86_64-cuda12.9-sm120a.tar.gz",
    ]
    assert run_select(main_assets, "linux-x86_64", "host", "cudaxceed") == "cudaxceed-v1.0.1-linux-x86_64-host.tar.gz"
    assert run_select(main_assets, "linux-x86_64", "host", "otherprefix") == "cudaxceed-v1.0.1-linux-x86_64-host.tar.gz"
    assert run_select(main_assets, "linux-x86_64", "cuda", "cudaxceed", detected_bucket="sm70-sm75", detected_cc="70") == "cudaxceed-v1.0.1-linux-x86_64-cuda12.9-sm70-sm75.tar.gz"
    assert run_select(main_assets, "linux-x86_64", "cuda", "cudaxceed", detected_bucket="sm80-sm86", detected_cc="86") == "cudaxceed-v1.0.1-linux-x86_64-cuda12.9-sm80-sm86.tar.gz"
    assert run_select(main_assets, "linux-x86_64", "cuda", "cudaxceed", detected_bucket="sm89-sm90a", detected_cc="89") == "cudaxceed-v1.0.1-linux-x86_64-cuda12.9-sm89-sm90a.tar.gz"
    assert run_select(main_assets, "linux-x86_64", "cuda", "cudaxceed", detected_bucket="sm120a", detected_cc="120") == "cudaxceed-v1.0.1-linux-x86_64-cuda12.9-sm120a.tar.gz"
    assert run_select(main_assets, "linux-x86_64", "cuda", "cudaxceed", arch_req="sm80-sm86") == "cudaxceed-v1.0.1-linux-x86_64-cuda12.9-sm80-sm86.tar.gz"

    # Single all-in-one 7-arch Linux CUDA tarball (v1.0.1+)
    all_in_one_assets = [
        "cudaxceed-v1.0.1-linux-x86_64-host.tar.gz",
        "cudaxceed-v1.0.1-linux-x86_64-cuda12.9.tar.gz",
    ]
    assert run_select(all_in_one_assets, "linux-x86_64", "host", "cudaxceed") == "cudaxceed-v1.0.1-linux-x86_64-host.tar.gz"
    assert run_select(all_in_one_assets, "linux-x86_64", "cuda", "cudaxceed", detected_bucket="sm80-sm86", detected_cc="86") == "cudaxceed-v1.0.1-linux-x86_64-cuda12.9.tar.gz"
    assert run_select(all_in_one_assets, "linux-x86_64", "cuda", "cudaxceed") == "cudaxceed-v1.0.1-linux-x86_64-cuda12.9.tar.gz"

    # Static invariant: install.sh must preserve multicall symlinks via readlink + ln -snf
    assert 'if [ -L "$BIN_SRC_DIR/$bin_name" ]; then' in text, "install.sh must preserve multicall symlinks"
    assert 'ln -snf "$LINK_TARGET" "$INSTALL_DIR/$bin_name"' in text, "install.sh must recreate relative symlinks"

    # All 10 forks (host + CUDA x86_64 + Blackwell ARM64 sm121a)
    forks = [
        ("voltaxceed", "sm70"),
        ("turingxceed", "sm75"),
        ("amperexceed", "sm80-sm86"),
        ("adaxceed", "sm89"),
        ("blackwellxceed", "sm120a"),
        ("voltaxceed-dense", "sm70"),
        ("turingxceed-dense", "sm75"),
        ("amperexceed-dense", "sm80-sm86"),
        ("adaxceed-dense", "sm89"),
        ("blackwellxceed-dense", "sm120a"),
    ]
    for slug, arch in forks:
        fork_assets = [
            f"{slug}-v1.0.1-linux-x86_64-host.tar.gz",
            f"{slug}-v1.0.1-linux-x86_64-cuda12.9-{arch}.tar.gz",
        ]
        if "blackwell" in slug:
            fork_assets.append(f"{slug}-v1.0.1-linux-arm64-cuda13.0-sm121a.tar.gz")
        assert run_select(fork_assets, "linux-x86_64", "host", slug) == f"{slug}-v1.0.1-linux-x86_64-host.tar.gz"
        assert run_select(fork_assets, "linux-x86_64", "cuda", slug) == f"{slug}-v1.0.1-linux-x86_64-cuda12.9-{arch}.tar.gz"
        if "blackwell" in slug:
            assert run_select(fork_assets, "linux-arm64", "cuda", slug) == f"{slug}-v1.0.1-linux-arm64-cuda13.0-sm121a.tar.gz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vx", required=True)
    ap.add_argument("--script", required=True)
    args = ap.parse_args()

    # 1) CLI preset list works offline via both script and `vx pull --list`
    r = run_cmd([args.vx, "pull", "--list", "--tool", args.script, "--python", sys.executable])
    assert r.returncode == 0, f"vx pull --list failed: {r.stderr}"
    for key in (
        "qwen4-4.5bpw",
        "qwen4-dflash2-b16",
        "qwen4-dmtp-b16",
        "qwen4-dmtp-v4",
        "flash-3.4bpw",
        "flash-4.2bpw",
        "flash-5.1bpw",
        "flash-dflash2",
        "flash-dmtp-b16",
    ):
        assert key in r.stdout, f"missing preset {key!r} in:\n{r.stdout}"
    for tier in ("2.2", "2.8", "3.4", "3.7", "4.2", "4.5", "5.1"):
        preset = f"flash-vtq-{tier}bpw"
        repo_id = f"karwin7664/VX-P6-Uncensored-VTQ-{tier}bpw"
        assert any(
            preset in line and repo_id in line for line in r.stdout.splitlines()
        ), f"missing {preset} -> {repo_id} on same line in --list:\n{r.stdout}"

    model_blob = b"GGUF" + b"VoltaXceed-test-shard-" * 200
    cfg_blob = b'{"model_type":"qwen4_dmtp"}\n'
    empty_blob = b""
    sums_blob = (
        f"{sha256_bytes(model_blob)}  test-00001-of-00001.gguf\n"
        f"{sha256_bytes(cfg_blob)}  config.json\n"
        f"{sha256_bytes(empty_blob)}  empty.txt\n"
    ).encode("utf-8")
    files = {
        "test-00001-of-00001.gguf": model_blob,
        "config.json": cfg_blob,
        "empty.txt": empty_blob,
        "SHA256SUMS.txt": sums_blob,
        "README.md": b"# ignored by default\n",
    }

    state = FakeHFState(files)

    # Secondary loopback server to test cross-origin Authorization stripping on redirects.
    class RedirectTargetHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def do_GET(self):
            state.redirect_seen_auth.append(self.headers.get("Authorization"))
            data = files["config.json"]
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    red_srv, red_port = start_server(RedirectTargetHandler)
    state.redirect_port = red_port

    class PrimaryHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def do_GET(self):
            state.seen_auth.append(self.headers.get("Authorization"))
            if self.path.startswith("/api/models/karwin7664/test-repo/tree/"):
                if state.bad_tree:
                    payload = [{"type": "file", "path": "../escape.gguf", "size": 4}]
                else:
                    payload = [
                        {
                            "type": "file",
                            "path": name,
                            "size": len(blob),
                            "lfs": {"oid": sha256_bytes(blob), "size": len(blob)} if name.endswith(".gguf") else None,
                        }
                        for name, blob in state.files.items()
                    ]
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            prefix = "/karwin7664/test-repo/resolve/main/"
            if self.path.startswith(prefix):
                rel = self.path[len(prefix):]
                if rel == "config.json" and state.redirect_port:
                    self.send_response(302)
                    self.send_header("Location", f"http://127.0.0.1:{state.redirect_port}/blob")
                    self.end_headers()
                    return
                if rel in state.files:
                    data = state.files[rel]
                    rng = self.headers.get("Range")
                    if rng and rng.startswith("bytes="):
                        start = int(rng.split("=", 1)[1].split("-", 1)[0])
                        part = data[start:]
                        self.send_response(206)
                        self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
                        self.send_header("Content-Length", str(len(part)))
                        self.end_headers()
                        self.wfile.write(part)
                        return
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
            self.send_response(404)
            self.end_headers()

    srv, port = start_server(PrimaryHandler)
    try:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "pulled"
            out_dir.mkdir()
            # Pre-seed a partial .part file to test HTTP 206 resume
            (out_dir / "test-00001-of-00001.gguf.part").write_bytes(model_blob[:500])

            env = os.environ.copy()
            env["VX_PULL_BASE_URL"] = f"http://127.0.0.1:{port}"
            env["HF_TOKEN"] = "hf_must_not_leak_to_mirror"
            env["VX_PULL_MIRROR_TOKEN"] = "mirror_secret_token"

            r = run_cmd(
                [args.vx, "pull", "karwin7664/test-repo", "--dir", str(out_dir), "--yes", "--conns", "2",
                 "--tool", args.script, "--python", sys.executable],
                env=env,
            )
            assert r.returncode == 0, f"pull failed: stdout={r.stdout}\nstderr={r.stderr}"
            assert (out_dir / "test-00001-of-00001.gguf").read_bytes() == model_blob
            assert (out_dir / "config.json").read_bytes() == cfg_blob
            assert not (out_dir / "README.md").exists(), "README.md should be skipped by default"
            assert not (out_dir / "test-00001-of-00001.gguf.part").exists(), ".part should be atomically promoted"

            # Verify HF_TOKEN was never sent to mirror, mirror token was sent to primary, and stripped on cross-origin redirect
            assert all(a != "Bearer hf_must_not_leak_to_mirror" for a in state.seen_auth), state.seen_auth
            assert any(a == "Bearer mirror_secret_token" for a in state.seen_auth), state.seen_auth
            assert state.redirect_seen_auth == [None], f"Auth leaked on cross-origin redirect: {state.redirect_seen_auth}"

            # Offline --check passes
            rc = run_cmd(
                [args.vx, "pull", "--check", "--dir", str(out_dir), "--tool", args.script, "--python", sys.executable],
                env=env,
            )
            assert rc.returncode == 0, f"--check failed: {rc.stdout} {rc.stderr}"

            # Tampering fails --check
            (out_dir / "config.json").write_bytes(b"corrupted")
            rc_bad = run_cmd(
                [args.vx, "pull", "--check", "--dir", str(out_dir), "--tool", args.script, "--python", sys.executable],
                env=env,
            )
            assert rc_bad.returncode != 0, "tampered file should fail --check"

            # Path traversal entry in tree API is rejected
            state.bad_tree = True
            out_dir2 = Path(td) / "pulled2"
            r_trav = run_cmd(
                [args.vx, "pull", "karwin7664/test-repo", "--dir", str(out_dir2), "--yes",
                 "--tool", args.script, "--python", sys.executable],
                env=env,
            )
            assert r_trav.returncode != 0, "path traversal should be rejected"
            assert not (Path(td) / "escape.gguf").exists()
            state.bad_tree = False

            # Unsafe --rev traversal is rejected
            r_rev = run_cmd(
                [args.vx, "pull", "karwin7664/test-repo", "--rev", "../evil", "--dir", str(out_dir2), "--yes",
                 "--tool", args.script, "--python", sys.executable],
                env=env,
            )
            assert r_rev.returncode != 0, "traversal --rev should be rejected"

            # Symlink .part attack is rejected without overwriting target outside out_dir
            if os.name != "nt":
                out_dir3 = Path(td) / "pulled3"
                out_dir3.mkdir()
                victim = Path(td) / "victim.txt"
                victim.write_bytes(b"KEEP_ME_SAFE")
                (out_dir3 / "config.json.part").symlink_to(victim)
                r_sym = run_cmd(
                    [args.vx, "pull", "karwin7664/test-repo", "--dir", str(out_dir3), "--yes",
                     "--tool", args.script, "--python", sys.executable],
                    env=env,
                )
                assert r_sym.returncode != 0, "symlink .part should be rejected"
                assert victim.read_bytes() == b"KEEP_ME_SAFE", "symlink victim must remain untouched"
    finally:
        srv.shutdown()
        red_srv.shutdown()

    # Verify split-GGUF 4/5/6-digit expansion + completeness & install.sh grep `--` safety (Codex R1 P1 #1 & #7)
    repo_root = Path(__file__).resolve().parents[1]
    test_split_gguf_widths_and_completeness(Path(args.script))
    test_install_sh_asset_selection(repo_root)

    # Verify committed benchmarks/prompts/SHA256SUMS.txt manifest stays 100% in sync
    prompts_dir = repo_root / "benchmarks" / "prompts"
    manifest = prompts_dir / "SHA256SUMS.txt"
    assert manifest.is_file(), f"missing {manifest}"
    checked_entries = 0
    for raw_line in manifest.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        exp_hash, rel_name = line.split(None, 1)
        rel_name = rel_name.lstrip("*").strip()
        target_f = prompts_dir / rel_name
        assert target_f.is_file(), f"SHA256SUMS entry missing on disk: {target_f}"
        got_hash = sha256_bytes(target_f.read_bytes())
        assert got_hash == exp_hash, f"SHA256 mismatch for {rel_name}: expected {exp_hash}, got {got_hash}"
        checked_entries += 1
    assert checked_entries >= 72, f"unexpectedly few SHA256SUMS entries: {checked_entries}"

    print("test_vx_pull_offline: all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
