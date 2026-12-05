#!/usr/bin/env python3
"""Offline end-to-end test for `vx fetch-mtp`, `scripts/vx_mtp_fetch.py`, and `vx-spec convert --no-head`."""
import argparse
import hashlib
import http.server
import json
import os
import re
import socketserver
import struct
import subprocess
import sys
sys.dont_write_bytecode = True
import tempfile
import threading
from pathlib import Path
from typing import Dict, List, Tuple


MTP_TENSOR_SHAPES: List[Tuple[str, List[int]]] = [
    ("mtp.fc_embedding.weight", [32, 32]),
    ("mtp.fc_hidden.weight", [32, 32]),
    ("mtp.hyper_connection_mixer.hc_norm.weight", [128]),
    ("mtp.hyper_connection_mixer.input_mix_weight_down.weight", [4, 4]),
    ("mtp.hyper_connection_mixer.input_mix_weight_up.weight", [4]),
    ("mtp.layers.0.attn_hyper_connection.block_inject_weight.weight", [4]),
    ("mtp.layers.0.attn_hyper_connection.hc_norm.weight", [128]),
    ("mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight", [4, 4]),
    ("mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight", [4]),
    ("mtp.layers.0.mlp.experts.down_proj", [2, 32, 32]),
    ("mtp.layers.0.mlp.experts.gate_up_proj", [2, 64, 32]),
    ("mtp.layers.0.mlp.gate.weight", [2, 32]),
    ("mtp.layers.0.mlp.shared_expert.down_proj.weight", [32, 32]),
    ("mtp.layers.0.mlp.shared_expert.gate_proj.weight", [32, 32]),
    ("mtp.layers.0.mlp.shared_expert.up_proj.weight", [32, 32]),
    ("mtp.layers.0.mlp.shared_expert_gate.weight", [1, 32]),
    ("mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight", [4]),
    ("mtp.layers.0.mlp_hyper_connection.hc_norm.weight", [128]),
    ("mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", [4, 4]),
    ("mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight", [4]),
    ("mtp.layers.0.self_attn.indexer.index_qk_proj.weight", [160, 32]),
    ("mtp.layers.0.self_attn.indexer.k_layernorm.weight", [128]),
    ("mtp.layers.0.self_attn.indexer.q_layernorm.weight", [32]),
    ("mtp.layers.0.self_attn.k_norm.weight", [32]),
    ("mtp.layers.0.self_attn.k_proj.weight", [32, 32]),
    ("mtp.layers.0.self_attn.o_proj.weight", [32, 32]),
    ("mtp.layers.0.self_attn.q_norm.weight", [32]),
    ("mtp.layers.0.self_attn.q_proj.weight", [64, 32]),
    ("mtp.layers.0.self_attn.v_proj.weight", [32, 32]),
    ("mtp.pre_fc_norm_embedding.weight", [32]),
    ("mtp.pre_fc_norm_hidden.weight", [32]),
]


def f32_to_bf16_u16(val: float) -> int:
    (bits,) = struct.unpack("<I", struct.pack("<f", val))
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) & 0xFFFF


def make_bf16_payload(seed: int, elems: int) -> bytes:
    vals = []
    state = (seed * 0x9E3779B1 + 0x1234567) & 0xFFFFFFFF
    for i in range(elems):
        state = (state * 1664525 + 1013904223 + i) & 0xFFFFFFFF
        frac = ((state >> 8) & 0xFFFF) / 65535.0
        val = (frac - 0.5) * 1.5
        if abs(val) < 0.05:
            val = 0.25 if (i & 1) == 0 else -0.25
        vals.append(f32_to_bf16_u16(val))
    return struct.pack(f"<{elems}H", *vals)


def build_safetensors_shard(tensors: List[Tuple[str, List[int], bytes]]) -> bytes:
    header: Dict[str, dict] = {}
    body_parts: List[bytes] = []
    offset = 0
    for name, shape, raw in tensors:
        end = offset + len(raw)
        header[name] = {
            "dtype": "BF16",
            "shape": shape,
            "data_offsets": [offset, end],
        }
        body_parts.append(raw)
        offset = end
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad
    return struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(body_parts)


def build_synthetic_hf_repo(hf_dir: Path) -> Dict[str, str]:
    hf_dir.mkdir(parents=True, exist_ok=True)
    expected_sha: Dict[str, str] = {}
    weight_map: Dict[str, str] = {}

    shard_names = [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ]
    shard_entries: List[List[Tuple[str, List[int], bytes]]] = [[], []]

    for s_idx, s_name in enumerate(shard_names):
        prefix_pad = struct.pack("<96H", *([0xDEAD] * 96))
        shard_entries[s_idx].append((f"model.layers.{s_idx}.pad_prefix.weight", [3, 32], prefix_pad))
        weight_map[f"model.layers.{s_idx}.pad_prefix.weight"] = s_name

    for idx, (name, shape) in enumerate(MTP_TENSOR_SHAPES):
        elems = 1
        for d in shape:
            elems *= d
        raw = make_bf16_payload(idx + 1, elems)
        expected_sha[name] = hashlib.sha256(raw).hexdigest()
        s_idx = idx % 2
        s_name = shard_names[s_idx]
        shard_entries[s_idx].append((name, shape, raw))
        weight_map[name] = s_name
        # Non-zero inter-tensor padding so Range byte offsets are strictly exercised.
        mid_pad = struct.pack("<32H", *([0xBEEF ^ ((idx + 1) & 0xFF)] * 32))
        pad_name = f"model.layers.{s_idx}.inter_pad_{idx}.weight"
        shard_entries[s_idx].append((pad_name, [32], mid_pad))
        weight_map[pad_name] = s_name

    for s_idx, s_name in enumerate(shard_names):
        suffix_pad = struct.pack("<64H", *([0xCAFE] * 64))
        shard_entries[s_idx].append((f"model.layers.{s_idx}.pad_suffix.weight", [2, 32], suffix_pad))
        weight_map[f"model.layers.{s_idx}.pad_suffix.weight"] = s_name
        (hf_dir / s_name).write_bytes(build_safetensors_shard(shard_entries[s_idx]))

    index_doc = {
        "metadata": {"total_size": sum((hf_dir / s).stat().st_size for s in shard_names)},
        "weight_map": weight_map,
    }
    (hf_dir / "model.safetensors.index.json").write_text(json.dumps(index_doc, indent=2) + "\n", encoding="utf-8")
    return expected_sha


def build_tiny_qwen4exp_gguf(gguf_path: Path) -> None:
    """Write a minimal valid 2-layer qwen4exp GGUF v3 file for `vx-spec convert --no-head`."""
    buf = bytearray()

    def put_u32(v: int) -> None:
        buf.extend(struct.pack("<I", v))

    def put_u64(v: int) -> None:
        buf.extend(struct.pack("<Q", v))

    def put_str(s: str) -> None:
        b = s.encode("utf-8")
        put_u64(len(b))
        buf.extend(b)

    kvs = [
        ("general.architecture", "str", "qwen4exp"),
        ("general.name", "str", "tiny-qwen4exp-offline-test"),
        ("qwen4exp.block_count", "u32", 2),
        ("qwen4exp.embedding_length", "u32", 32),
        ("qwen4exp.attention.head_count", "u32", 2),
        ("qwen4exp.attention.head_count_kv", "u32", 1),
        ("qwen4exp.expert_count", "u32", 2),
        ("qwen4exp.expert_used_count", "u32", 1),
        ("tokenizer.ggml.model", "str", "gpt2"),
        ("tokenizer.ggml.tokens", "arr_str", [f"tok_{i}" for i in range(64)]),
    ]

    emb_floats = [0.01 * ((i % 17) - 8) for i in range(32 * 64)]
    head_floats = [0.02 * ((i % 13) - 6) for i in range(32 * 64)]
    norm_floats = [1.0] * 32

    tensors = [
        ("token_embd.weight", [32, 64], 0, struct.pack(f"<{len(emb_floats)}f", *emb_floats)),
        ("blk.0.attn_norm.weight", [32], 0, struct.pack("<32f", *norm_floats)),
        ("blk.1.attn_norm.weight", [32], 0, struct.pack("<32f", *norm_floats)),
        ("output_norm.weight", [32], 0, struct.pack("<32f", *norm_floats)),
        ("output.weight", [32, 64], 0, struct.pack(f"<{len(head_floats)}f", *head_floats)),
    ]

    align = 32
    buf.extend(b"GGUF")
    put_u32(3)
    put_u64(len(tensors))
    put_u64(len(kvs))

    for key, kind, val in kvs:
        put_str(key)
        if kind == "str":
            put_u32(8)  # GGUF_TYPE_STRING
            put_str(str(val))
        elif kind == "u32":
            put_u32(4)  # GGUF_TYPE_UINT32
            put_u32(int(val))
        elif kind == "arr_str":
            put_u32(9)  # GGUF_TYPE_ARRAY
            put_u32(8)  # element type STRING
            put_u64(len(val))
            for item in val:
                put_str(item)

    data_offset = 0
    tensor_blobs: List[Tuple[int, bytes]] = []
    for name, ne, ggml_type, raw in tensors:
        data_offset = (data_offset + align - 1) // align * align
        put_str(name)
        put_u32(len(ne))
        for d in ne:
            put_u64(d)
        put_u32(ggml_type)
        put_u64(data_offset)
        tensor_blobs.append((data_offset, raw))
        data_offset += len(raw)

    while len(buf) % align != 0:
        buf.append(0)
    data_start = len(buf)
    buf.extend(b"\x00" * data_offset)
    for off, raw in tensor_blobs:
        buf[data_start + off : data_start + off + len(raw)] = raw

    gguf_path.write_bytes(bytes(buf))


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def make_range_handler(hf_dir: Path, state: dict):
    prefix = "/Qwen/Qwen3.8-Flash-Next/resolve/de4b8e4d/"

    class RangeHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            return

        def do_GET(self) -> None:
            with state["lock"]:
                auth = self.headers.get("Authorization")
                if auth is not None:
                    state["auth_headers"].append(auth)
                rng = self.headers.get("Range")
                if rng is not None:
                    state["range_headers"].append(rng)

            if not self.path.startswith(prefix):
                self.send_error(404, "Not Found")
                return
            rel = self.path[len(prefix) :]
            fp = (hf_dir / rel).resolve()
            if not fp.is_file() or hf_dir.resolve() not in fp.parents:
                self.send_error(404, "Not Found")
                return

            data = fp.read_bytes()
            rng_hdr = self.headers.get("Range")
            if rng_hdr is not None:
                m = re.fullmatch(r"bytes=(\d+)-(\d+)", rng_hdr.strip())
                if not m:
                    self.send_error(416, "Invalid Range")
                    return
                start = int(m.group(1))
                end_incl = int(m.group(2))
                if start > end_incl or end_incl >= len(data):
                    self.send_error(416, "Range Not Satisfiable")
                    return
                chunk = data[start : end_incl + 1]
                self.send_response(206)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Range", f"bytes {start}-{end_incl}/{len(data)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
                with state["lock"]:
                    state["status_206"] += 1
                return

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return RangeHandler


def run_checked(cmd: List[str], env: dict, expect_zero: bool = True, label: str = "") -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if expect_zero and proc.returncode != 0:
        raise AssertionError(f"{label or cmd} failed with exit {proc.returncode}:\n{proc.stdout}")
    if not expect_zero and proc.returncode == 0:
        raise AssertionError(f"{label or cmd} unexpectedly exited 0:\n{proc.stdout}")
    return proc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vx", required=False, help="path to vx binary")
    ap.add_argument("--vx-spec", required=False, help="path to vx-spec binary")
    ap.add_argument("--script", required=True, help="path to scripts/vx_mtp_fetch.py")
    args = ap.parse_args()

    script_path = Path(args.script).resolve()
    if not script_path.is_file():
        raise AssertionError(f"missing script: {script_path}")

    with tempfile.TemporaryDirectory(prefix="vx_mtp_offline_") as tmp_str:
        tmp_root = Path(tmp_str)
        hf_dir = tmp_root / "hf_shards"
        expected_sha = build_synthetic_hf_repo(hf_dir)

        clean_env = os.environ.copy()
        for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy",
                  "VX_MTP_BASE_URL", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "VX_NO_HF_TOKEN", "VX_MTP_MIRROR_TOKEN"):
            clean_env.pop(k, None)
        clean_env["NO_PROXY"] = "127.0.0.1,localhost"
        clean_env["no_proxy"] = "127.0.0.1,localhost"

        # 1. Offline shard verification: strict pinned check rejects synthetic dims; --skip-pinned-hash-check passes.
        run_checked(
            [sys.executable, "-I", str(script_path), "--verify-shards", str(hf_dir)],
            env=clean_env,
            expect_zero=False,
            label="verify-shards default pinned enforcement",
        )
        run_checked(
            [sys.executable, "-I", str(script_path), "--verify-shards", str(hf_dir), "--skip-pinned-hash-check"],
            env=clean_env,
            expect_zero=True,
            label="verify-shards synthetic slice verification",
        )

        # --allow-custom-manifest-hashes is rejected on non-loopback default base URL.
        run_checked(
            [sys.executable, "-I", str(script_path), "--out", str(tmp_root / "bad_out"), "--allow-custom-manifest-hashes"],
            env=clean_env,
            expect_zero=False,
            label="reject --allow-custom-manifest-hashes on remote base URL",
        )

        state = {
            "lock": threading.Lock(),
            "auth_headers": [],
            "range_headers": [],
            "status_206": 0,
        }
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_range_handler(hf_dir, state))
        port = server.server_address[1]
        base_url = f"http://127.0.0.1:{port}"
        srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
        srv_thread.start()

        try:
            out_dir = tmp_root / "mtp dir (x86)"
            fetch_env = clean_env.copy()
            fetch_env["HF_TOKEN"] = "dummy_secret_hf_token"
            fetch_env["HUGGING_FACE_HUB_TOKEN"] = "dummy_secret_hub_token"
            fetch_env["VX_MTP_BASE_URL"] = base_url

            # VX-05 + VX-15 regression: loopback VX_MTP_BASE_URL alone MUST NOT disable pinned de4b8e4d hash enforcement,
            # and a digest mismatch MUST NOT publish the final .bin file before verification succeeds.
            strict_mirror_dir = tmp_root / "strict_mirror_fail"
            run_checked(
                [
                    sys.executable,
                    "-I",
                    str(script_path),
                    "--out",
                    str(strict_mirror_dir),
                    "--yes",
                    "--conns",
                    "2",
                ],
                env=fetch_env,
                expect_zero=False,
                label="VX-05: loopback mirror alone must still enforce pinned SHA-256",
            )
            published_bad_bins = list(strict_mirror_dir.glob("*.bin"))
            if published_bad_bins:
                raise AssertionError(f"VX-15: unverified final .bin files were published on hash mismatch: {published_bad_bins}")
            with state["lock"]:
                # VX-01 regression: even WITHOUT --no-hf-token, HF_TOKEN must NEVER be sent to a custom mirror.
                leaked_auth = list(state["auth_headers"])
            if leaked_auth:
                raise AssertionError(f"VX-01: HF_TOKEN leaked to custom mirror without --no-hf-token: {leaked_auth}")

            if args.vx:
                vx_bin = Path(args.vx).resolve()
                # Also verify vx fetch-mtp rejects loopback mirror without explicit --allow-custom-manifest-hashes
                # and prints the actual mirror origin rather than hardcoded huggingface.co.
                strict_cli_proc = run_checked(
                    [
                        str(vx_bin),
                        "fetch-mtp",
                        str(tmp_root / "strict_cli_fail"),
                        "--yes",
                        "--conns",
                        "2",
                        "--python",
                        sys.executable,
                        "--tool",
                        str(script_path),
                    ],
                    env=fetch_env,
                    expect_zero=False,
                    label="VX-05: vx fetch-mtp loopback mirror requires explicit --allow-custom-manifest-hashes",
                )
                if base_url not in strict_cli_proc.stdout:
                    raise AssertionError(f"VX-01: confirmation banner did not show actual mirror origin {base_url}:\n{strict_cli_proc.stdout}")

                run_checked(
                    [
                        str(vx_bin),
                        "fetch-mtp",
                        str(out_dir),
                        "--yes",
                        "--allow-custom-manifest-hashes",
                        "--conns",
                        "4",
                        "--python",
                        sys.executable,
                        "--tool",
                        str(script_path),
                    ],
                    env=fetch_env,
                    expect_zero=True,
                    label="vx fetch-mtp with spaces and parentheses (x86)",
                )
            else:
                run_checked(
                    [
                        sys.executable,
                        "-I",
                        str(script_path),
                        "--out",
                        str(out_dir),
                        "--yes",
                        "--conns",
                        "4",
                        "--allow-custom-manifest-hashes",
                    ],
                    env=fetch_env,
                    expect_zero=True,
                    label="vx_mtp_fetch.py loopback fetch",
                )

            with state["lock"]:
                auth_seen = list(state["auth_headers"])
                n_206 = int(state["status_206"])
            if auth_seen:
                raise AssertionError(f"VX-01: expected zero HF Authorization headers on custom mirror, saw: {auth_seen}")
            if n_206 < len(MTP_TENSOR_SHAPES):
                raise AssertionError(f"expected >= {len(MTP_TENSOR_SHAPES)} HTTP 206 Range responses, got {n_206}")

            # Verify every downloaded slice matches its exact unpadded BF16 SHA-256.
            mf_path = out_dir / "manifest.json"
            if not mf_path.is_file():
                raise AssertionError(f"manifest.json missing in {out_dir}")
            mf_doc = json.loads(mf_path.read_text(encoding="utf-8"))
            tensors = mf_doc.get("tensors", [])
            if len(tensors) != 31:
                raise AssertionError(f"expected 31 tensors in manifest.json, got {len(tensors)}")
            for item in tensors:
                tname = item["name"]
                bin_path = out_dir / item["file"]
                got_sha = hashlib.sha256(bin_path.read_bytes()).hexdigest()
                if got_sha != expected_sha[tname]:
                    raise AssertionError(f"slice sha256 mismatch for {tname}: {got_sha} != {expected_sha[tname]}")

            # 3. Check & --verify-manifest pass on clean files, and fail when 1 byte is corrupted.
            # Also verify symlink refusal on output file & manifest.json.tmp when symlinks are supported.
            sym_dir = tmp_root / "sym_test"
            sym_dir.mkdir(parents=True, exist_ok=True)
            outside = tmp_root / "outside_target.txt"
            outside.write_text("do-not-overwrite", encoding="utf-8")
            sym_tmp = sym_dir / "manifest.json.tmp"
            sym_ok = False
            try:
                sym_tmp.symlink_to(outside)
                sym_ok = True
            except OSError:
                sym_ok = False
            if sym_ok:
                run_checked(
                    [
                        sys.executable,
                        "-I",
                        str(script_path),
                        "--out",
                        str(sym_dir),
                        "--yes",
                        "--no-hf-token",
                        "--conns",
                        "2",
                        "--allow-custom-manifest-hashes",
                    ],
                    env=fetch_env,
                    expect_zero=False,
                    label="refuse symlink manifest.json.tmp",
                )
                if outside.read_text(encoding="utf-8") != "do-not-overwrite":
                    raise AssertionError("symlink target outside output dir was modified!")

            if args.vx:
                # VX-05: loopback env alone must still enforce pinned hashes unless --allow-custom-manifest-hashes is passed.
                run_checked(
                    [str(Path(args.vx).resolve()), "fetch-mtp", str(out_dir), "--check"],
                    env=fetch_env,
                    expect_zero=False,
                    label="VX-05: vx fetch-mtp --check enforces pinned hashes without explicit override",
                )
                run_checked(
                    [str(Path(args.vx).resolve()), "fetch-mtp", str(out_dir), "--check", "--allow-custom-manifest-hashes"],
                    env=fetch_env,
                    expect_zero=True,
                    label="vx fetch-mtp --check on clean output with explicit override",
                )
            run_checked(
                [sys.executable, "-I", str(script_path), "--verify-manifest", str(out_dir)],
                env=fetch_env,
                expect_zero=False,
                label="VX-05: --verify-manifest on loopback mirror alone enforces pinned hashes",
            )
            run_checked(
                [sys.executable, "-I", str(script_path), "--verify-manifest", str(out_dir), "--allow-custom-manifest-hashes"],
                env=fetch_env,
                expect_zero=True,
                label="vx_mtp_fetch.py --verify-manifest on loopback output with explicit override",
            )
            # Without loopback base URL or --skip-pinned-hash-check, default de4b8e4d pinned hashes are enforced.
            run_checked(
                [sys.executable, "-I", str(script_path), "--verify-manifest", str(out_dir)],
                env=clean_env,
                expect_zero=False,
                label="vx_mtp_fetch.py --verify-manifest strict pinned enforcement",
            )

            target_bin = out_dir / tensors[0]["file"]
            orig_bytes = target_bin.read_bytes()
            corrupted = bytearray(orig_bytes)
            corrupted[len(corrupted) // 2] ^= 0xFF
            target_bin.write_bytes(bytes(corrupted))

            run_checked(
                [sys.executable, "-I", str(script_path), "--verify-manifest", str(out_dir), "--skip-pinned-hash-check"],
                env=clean_env,
                expect_zero=False,
                label="vx_mtp_fetch.py --verify-manifest detects 1-byte corruption",
            )
            if args.vx:
                run_checked(
                    [str(Path(args.vx).resolve()), "fetch-mtp", str(out_dir), "--check", "--allow-custom-manifest-hashes"],
                    env=fetch_env,
                    expect_zero=False,
                    label="vx fetch-mtp --check detects 1-byte corruption",
                )

            # Restore clean bytes before running vx-spec convert.
            target_bin.write_bytes(orig_bytes)

            # 4. When --vx-spec is provided, convert downloaded MTP tensors + tiny 2-layer qwen4exp GGUF into .vxd.
            if args.vx_spec:
                tiny_gguf = tmp_root / "tiny_qwen4exp.gguf"
                out_vxd = tmp_root / "out (x86).vxd"
                build_tiny_qwen4exp_gguf(tiny_gguf)
                run_checked(
                    [
                        str(Path(args.vx_spec).resolve()),
                        "convert",
                        "--mtp",
                        str(out_dir),
                        "--model",
                        str(tiny_gguf),
                        "--out",
                        str(out_vxd),
                        "--no-head",
                        "--threads",
                        "2",
                    ],
                    env=clean_env,
                    expect_zero=True,
                    label="vx-spec convert --no-head",
                )
                if not out_vxd.is_file():
                    raise AssertionError(f"expected .vxd output file not created: {out_vxd}")
                vxd_head = out_vxd.read_bytes()[:24]
                if len(vxd_head) < 24 or vxd_head[:4] != b"GGUF":
                    raise AssertionError(f"invalid GGUF header in {out_vxd}")
                version, n_tensors, n_kv = struct.unpack("<IQQ", vxd_head[4:24])
                if version != 3 or n_tensors != 33 or n_kv < 4:
                    raise AssertionError(
                        f"unexpected .vxd header fields: version={version}, n_tensors={n_tensors}, n_kv={n_kv}"
                    )
        finally:
            server.shutdown()
            server.server_close()
            srv_thread.join(timeout=5.0)

    print("PASS offline MTP range fetch, token suppression, manifest verification, and drafter conversion")
    return 0


def test_safe_redirect_handler(script_path: Path) -> None:
    import importlib.util
    import urllib.request

    spec = importlib.util.spec_from_file_location("vx_mtp_fetch_mod", str(script_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    handler = mod._SafeRedirectHandler()
    # 1. Cross-origin HTTPS->HTTPS redirect strips Authorization cleanly (no AttributeError on header_items tuples)
    req_x = urllib.request.Request(
        "https://huggingface.co/org/repo/resolve/rev/model.safetensors",
        headers={"Authorization": "Bearer secret-tok", "Range": "bytes=0-15"},
    )
    red_x = handler.redirect_request(
        req_x, None, 302, "Found", {}, "https://cdn-lfs.hf.co/blobs/abc"
    )
    assert red_x is not None
    assert not any(k.lower() == "authorization" for k, _ in red_x.header_items()), red_x.header_items()

    # 2. Same-origin HTTPS->HTTPS redirect preserves Authorization
    req_s = urllib.request.Request(
        "https://huggingface.co/org/repo/resolve/rev/a",
        headers={"Authorization": "Bearer secret-tok"},
    )
    red_s = handler.redirect_request(
        req_s, None, 302, "Found", {}, "https://huggingface.co/org/repo/resolve/rev/b"
    )
    assert red_s is not None
    assert any(k.lower() == "authorization" for k, _ in red_s.header_items()), red_s.header_items()

    # 3. HTTPS->HTTP downgrade with Authorization raises NonRetryableFetchError
    req_d = urllib.request.Request(
        "https://huggingface.co/org/repo/resolve/rev/a",
        headers={"Authorization": "Bearer secret-tok"},
    )
    try:
        handler.redirect_request(req_d, None, 302, "Found", {}, "http://evil.example/a")
        raise AssertionError("expected NonRetryableFetchError on HTTPS->HTTP downgrade with Authorization")
    except mod.NonRetryableFetchError:
        pass

    # 4. Unauthenticated HTTPS->HTTPS redirect succeeds cleanly
    req_u = urllib.request.Request("https://huggingface.co/org/repo/resolve/rev/a")
    red_u = handler.redirect_request(req_u, None, 302, "Found", {}, "https://cdn-lfs.hf.co/blobs/def")
    assert red_u is not None

    # 5. Unauthenticated HTTPS->HTTP downgrade, non-HTTP(S) schemes, missing host, userinfo, malformed IPv6, and invalid ports are blocked
    for bad_target in (
        "http://evil.example/a",
        "ftp://evil.example/a",
        "file:///etc/passwd",
        "https:///missing-host",
        "https://[invalid",
        "https://attacker@huggingface.co/x",
        "https://cdn-lfs.hf.co:99999/blobs/abc",
        "https://cdn-lfs.hf.co:abc/blobs/abc",
    ):
        try:
            handler.redirect_request(req_u, None, 302, "Found", {}, bad_target)
            raise AssertionError(f"expected NonRetryableFetchError on redirect to {bad_target}")
        except mod.NonRetryableFetchError:
            pass

    # 5b. Relative redirect resolves cleanly against origin URL and preserves Authorization on same origin
    red_rel = handler.redirect_request(req_s, None, 302, "Found", {}, "/org/repo/resolve/rev/c")
    assert red_rel is not None and red_rel.full_url == "https://huggingface.co/org/repo/resolve/rev/c", red_rel.full_url
    assert any(k.lower() == "authorization" for k, _ in red_rel.header_items()), red_rel.header_items()

    # 6. Base URL validation blocks file://, non-loopback http://, userinfo, and invalid ports; case-insensitive pinned repo
    mod.validate_fetch_url("https://huggingface.co")
    mod.validate_fetch_url("http://127.0.0.1:8080")
    assert mod.is_pinned_target("qwen/qwen3.8-flash-next", "DE4B8E4D1234")
    for bad_url in (
        "file:///etc/passwd",
        "ftp://example.com/a",
        "http://example.com",
        "http://evil.com@127.0.0.1:8080",
        "https://user:pass@huggingface.co",
        "https://huggingface.co:99999",
    ):
        try:
            mod.validate_fetch_url(bad_url)
            raise AssertionError(f"expected NonRetryableFetchError for {bad_url}")
        except mod.NonRetryableFetchError:
            pass

    # 7. Shard path traversal and invalid Content-Range are rejected
    for bad_shard in ("../secret", "/etc/passwd", "a\\b", "a?x=1", "a#frag", "a/./b", ""):
        try:
            mod.validate_shard_path(bad_shard)
            raise AssertionError(f"expected NonRetryableFetchError for shard {bad_shard!r}")
        except mod.NonRetryableFetchError:
            pass
    class _FakeResp:
        def __init__(self, hdr):
            self.headers = {"Content-Range": hdr} if hdr is not None else {}
    mod.verify_content_range(_FakeResp("bytes 8-15/100"), 8, 16, "ok")
    for bad_cr in (None, "bytes 0-7/100", "bytes 8-14/100", "items 8-15/100"):
        try:
            mod.verify_content_range(_FakeResp(bad_cr), 8, 16, "bad")
            raise AssertionError(f"expected NonRetryableFetchError for Content-Range {bad_cr!r}")
        except mod.NonRetryableFetchError:
            pass


if __name__ == "__main__":
    test_safe_redirect_handler(Path(__file__).resolve().parent.parent / "scripts" / "vx_mtp_fetch.py")
    sys.exit(main())
