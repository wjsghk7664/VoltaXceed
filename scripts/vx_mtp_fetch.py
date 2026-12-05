#!/usr/bin/env python3
"""Fetch only the MTP tensors of Qwen3.8-Flash-Next (BF16) via HTTP Range requests.

Reads model.safetensors.index.json from Hugging Face, locates every tensor whose name
starts with `mtp.`, downloads only the byte ranges [data_offsets[0], data_offsets[1])
from the shard files (no full-shard download), verifies SHA-256 digests against pinned
upstream digests (for revision de4b8e4d) or recorded manifest digests, and writes raw
BF16 dumps + manifest.json in the output directory, ready for `vx-spec convert`.

Compatible with Python 3.8+ standard library only (urllib, json, struct, hashlib,
concurrent.futures). Resumable across interrupted downloads and parallelized via `--conns`.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import struct
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DEFAULT_REPO = "Qwen/Qwen3.8-Flash-Next"
DEFAULT_REV = "de4b8e4d"
DEFAULT_BASE_URL = "https://huggingface.co"

# Provenance of PINNED_DE4B8E4D_SHA256:
#   - Upstream model : https://huggingface.co/Qwen/Qwen3.8-Flash-Next
#   - Pinned revision: de4b8e4d
#   - Index & shards : model.safetensors.index.json, spanning shards
#                      model-00037-of-00131.safetensors .. model-00124-of-00131.safetensors
#   - Hashed payload : Each of the 31 digests below is the SHA-256 hex digest of the raw
#                      little-endian BF16 tensor byte slice
#                        [8 + header_len + data_offsets[0], 8 + header_len + data_offsets[1])
#                      for the named `mtp.*` tensor, where `header_len` is the 64-bit unsigned
#                      little-endian JSON header byte length in bytes [0, 8) of its shard and
#                      `data_offsets` is that tensor's `[begin, end)` pair in the shard header.
#   - Offline check  : Users with a local copy of the safetensors shards can independently
#                      recompute and verify all 31 digests offline via:
#                        python3 scripts/vx_mtp_fetch.py --verify-shards /path/to/Qwen3.8-Flash-Next
#                      or verify a downloaded MTP directory via:
#                        python3 scripts/vx_mtp_fetch.py --verify-manifest /path/to/mtp_dir
PINNED_DE4B8E4D_SHA256: Dict[str, str] = {
    "mtp.fc_embedding.weight": "241d6e87ded317a61b1aeb3ca4e28c53f1caba09ad5be66092e91fe5e3e14751",
    "mtp.fc_hidden.weight": "97c8e427ad0177e2c713ed24a397d815b523eda15ef453f1ae6463f6c70a8f96",
    "mtp.hyper_connection_mixer.hc_norm.weight": "ce948a398e15aeaa403c424cda34e6eed296ab2570d591bb5ff3da642b255d64",
    "mtp.hyper_connection_mixer.input_mix_weight_down.weight": "c633d2841fda463e82045e0b93fb8cb8d511ec0c9eda616020f01aca18d71947",
    "mtp.hyper_connection_mixer.input_mix_weight_up.weight": "6565285f0ba2923703252763cfc11d8a9bda40ab42e7548e12464b04dbdbec13",
    "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight": "c8afff64e7f54412d02120097c4255033c55245e1c1eed84cc630d428ccb864c",
    "mtp.layers.0.attn_hyper_connection.hc_norm.weight": "1fb619aeaaf637ccd70f46f1f8f8116e6a46448cb43026b246de8ee8286ed809",
    "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight": "e80ac8bf3e270e9d5a949ec7c913329dc8de017d69851334820fae7b8c86a7f5",
    "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight": "f80f1fd44e1183e7764ea496b11ff89ead9dd758f861d4e79a770bf54956b1a5",
    "mtp.layers.0.mlp.experts.down_proj": "539c46234f73bac70450f731f40e715f77ac32faf77def0f3f800e58aaabbbc0",
    "mtp.layers.0.mlp.experts.gate_up_proj": "839e98f9642ebc884b178abd2090b6dc8b0bcd81ed92d7f7a08314c6a68f96d5",
    "mtp.layers.0.mlp.gate.weight": "f0d35fa41b360a08bc0c5b1e5766aa42df960291716ee189208b5d2599462c20",
    "mtp.layers.0.mlp.shared_expert.down_proj.weight": "d2ced8c81367cc494599d1a8cdc279c3dd6579b628ded05acd7495e99cee01d8",
    "mtp.layers.0.mlp.shared_expert.gate_proj.weight": "f4a81109165853b3b64f36d809f98094b599763364070f5fa079200e1c386d4c",
    "mtp.layers.0.mlp.shared_expert.up_proj.weight": "172586861eea53efbff10afc43ded5b6e49c83879e9efc01e089c652bbb0a156",
    "mtp.layers.0.mlp.shared_expert_gate.weight": "acdd306d9996d356e4667a16ff63af6fef086fc7f570f1bc00bbe882a2a93f6e",
    "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight": "c5782dd92b479a1f8ef43d683fe9c917fd9e8fba81f23c1aae8817bfe4b476a6",
    "mtp.layers.0.mlp_hyper_connection.hc_norm.weight": "21a504876b5e7b788301557c68dfb757999430eba36c66ec8ab96a63604dbfd1",
    "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight": "b71240036dea954e034d5ae04e097bcd7ac51cb28a44e4c93d198af3447278a1",
    "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight": "40756866bf2a5e82c28e407f717b6fa07614d593f78e79c7ceb2cd4ffe6dda94",
    "mtp.layers.0.self_attn.indexer.index_qk_proj.weight": "2befafae6e944c1fc651fd73d4d527eb6f138a6c1679065b003128ee3150e859",
    "mtp.layers.0.self_attn.indexer.k_layernorm.weight": "2db621f6a08b4085756fc69d60a4a1bd1d7fbf5d406456d2477075842efaae54",
    "mtp.layers.0.self_attn.indexer.q_layernorm.weight": "afaf59f68e251939970ffdeacad0667dffc657a522bea62cdc44a52816fc49d6",
    "mtp.layers.0.self_attn.k_norm.weight": "8f924b0357cf936e14fc34518205d000e1423aa60626827df81b0804fae8cdfd",
    "mtp.layers.0.self_attn.k_proj.weight": "1a295dc2d6e633e808aeb19e00c97856a1817bbfcc83f5b610e2bfcacfcb8c38",
    "mtp.layers.0.self_attn.o_proj.weight": "9d2fcf0ac6ac19de87f638f710cfd1af6ad14141e75b7d3d5d29fbd06f374219",
    "mtp.layers.0.self_attn.q_norm.weight": "57957aa1e7c5a3ac628bff0ec5522ad55a39b8c0b8bd2d324ae640e3771617ef",
    "mtp.layers.0.self_attn.q_proj.weight": "5220aef3d288f40759f7356af9ef453e5ac0256a38749a9bb803a4e9db58150d",
    "mtp.layers.0.self_attn.v_proj.weight": "39cb12f5424e965fa71fb81db0ee230c701b7b1e0b72c36641fde7e0e41bff41",
    "mtp.pre_fc_norm_embedding.weight": "04c4a570850e06f2d8913da8220d54d4c7f87db6eb6d45480b938e8ba41d6a86",
    "mtp.pre_fc_norm_hidden.weight": "b933b44559879449b1baf2af8385c5c237347307e3fd452394870cb53e6eab6d",
}


class NonRetryableFetchError(RuntimeError):
    """Fatal HTTP or integrity error (e.g. Range ignored HTTP 200, 401/403/404, or SHA-256 mismatch)."""


def is_pinned_target(repo: str, rev: str) -> bool:
    return repo.lower() == DEFAULT_REPO.lower() and rev.lower().startswith(DEFAULT_REV)


def _validated_port(parsed: urllib.parse.SplitResult, url: str, label: str) -> Optional[int]:
    try:
        port = parsed.port
    except ValueError as e:
        raise NonRetryableFetchError(f"invalid port in {label}: {url!r}: {e}") from e
    if port is not None and not (1 <= port <= 65535):
        raise NonRetryableFetchError(f"out-of-range port in {label}: {url!r}")
    return port


def is_official_hf_origin(url: str) -> bool:
    if not url:
        return False
    try:
        parsed = urllib.parse.urlsplit(url)
        port = parsed.port
    except Exception:
        return False
    if parsed.scheme.lower() != "https":
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    if port is not None and port != 443:
        return False
    return (parsed.hostname or "").lower() == "huggingface.co"


def is_loopback_base_url(base_url: str) -> bool:
    if not base_url:
        return False
    try:
        parsed = urllib.parse.urlsplit(base_url)
        port = parsed.port
    except Exception:
        return False
    if parsed.scheme.lower() != "http":
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    if port is not None and not (1 <= port <= 65535):
        return False
    host = (parsed.hostname or "").lower()
    return host in ("127.0.0.1", "::1", "localhost")


def validate_fetch_url(url: str, label: str = "URL") -> None:
    try:
        parsed = urllib.parse.urlsplit(url)
    except Exception as e:
        raise NonRetryableFetchError(f"invalid {label}: {url!r}: {e}") from e
    if parsed.username is not None or parsed.password is not None:
        raise NonRetryableFetchError(f"refusing {label} with embedded userinfo credentials: {url!r}")
    scheme = parsed.scheme.lower()
    if scheme == "https":
        if not parsed.hostname:
            raise NonRetryableFetchError(f"missing hostname in {label}: {url!r}")
        _validated_port(parsed, url, label)
        return
    if scheme == "http" and is_loopback_base_url(url):
        return
    raise NonRetryableFetchError(
        f"refusing unsupported or insecure {label} scheme/host {url!r} (only https:// or loopback http:// is allowed)"
    )


def validate_shard_path(shard: object) -> str:
    if not isinstance(shard, str) or not shard:
        raise NonRetryableFetchError(f"invalid shard path in index: {shard!r}")
    if shard.startswith("/") or any(ch in shard for ch in ("\\", "?", "#")) or any(ord(ch) < 32 for ch in shard):
        raise NonRetryableFetchError(f"unsafe shard path in index: {shard!r}")
    segs = shard.split("/")
    if any(seg in ("", ".", "..") for seg in segs):
        raise NonRetryableFetchError(f"path traversal in shard name: {shard!r}")
    return shard


def verify_content_range(r, req_start: int, req_end_excl: int, what: str) -> None:
    req_end_incl = req_end_excl - 1
    cr = r.headers.get("Content-Range") if hasattr(r, "headers") and r.headers is not None else None
    if not cr:
        raise NonRetryableFetchError(f"missing Content-Range header on HTTP 206 for {what}")
    m = re.fullmatch(r"bytes\s+(\d+)-(\d+)/(\d+|\*)", cr.strip())
    if not m:
        raise NonRetryableFetchError(f"malformed Content-Range {cr!r} for {what}")
    got_start, got_end = int(m.group(1)), int(m.group(2))
    if got_start != req_start or got_end != req_end_incl:
        raise NonRetryableFetchError(
            f"Content-Range mismatch for {what}: got bytes {got_start}-{got_end}, expected {req_start}-{req_end_incl}"
        )


def hf_url(base_url: str, repo: str, rev: str, path: str) -> str:
    root = (base_url or DEFAULT_BASE_URL).rstrip("/")
    validate_fetch_url(root, "base URL")
    validate_shard_path(path)
    return "{root}/{repo}/resolve/{rev}/{path}".format(
        root=root,
        repo=urllib.parse.quote(repo, safe="/"),
        rev=urllib.parse.quote(rev, safe="/"),
        path=urllib.parse.quote(path, safe="/"),
    )


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip Authorization on cross-origin redirects, restrict schemes, and block HTTPS downgrades."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        try:
            orig = urllib.parse.urlsplit(req.full_url)
            raw_dest = urllib.parse.urlsplit(newurl)
            if raw_dest.scheme and not raw_dest.hostname:
                raise NonRetryableFetchError(
                    f"refusing redirect without hostname: {newurl!r}"
                )
            resolved = urllib.parse.urljoin(req.full_url, newurl)
            dest = urllib.parse.urlsplit(resolved)
        except ValueError as e:
            raise NonRetryableFetchError(
                f"malformed redirect URL {newurl!r}: {e}"
            ) from e
        orig_scheme = orig.scheme.lower()
        dest_scheme = dest.scheme.lower()
        if dest_scheme not in ("https", "http"):
            raise NonRetryableFetchError(
                f"refusing redirect to unsupported scheme {dest_scheme or 'unknown'!r}"
            )
        if orig_scheme == "https" and dest_scheme != "https":
            raise NonRetryableFetchError(
                f"refusing insecure HTTPS->{dest_scheme or 'unknown'} redirect"
            )
        if dest.username is not None or dest.password is not None:
            raise NonRetryableFetchError(
                f"refusing redirect containing embedded userinfo credentials: {resolved!r}"
            )
        if not dest.hostname:
            raise NonRetryableFetchError(
                f"refusing redirect without hostname: {resolved!r}"
            )
        orig_port = _validated_port(orig, req.full_url, "origin URL") or (443 if orig_scheme == "https" else 80)
        dest_port = _validated_port(dest, resolved, "redirect URL") or (443 if dest_scheme == "https" else 80)
        if dest_scheme == "http" and not is_loopback_base_url(resolved):
            raise NonRetryableFetchError(
                f"refusing redirect to non-loopback plaintext HTTP host {dest.hostname!r}"
            )
        new_req = super().redirect_request(req, fp, code, msg, headers, resolved)
        if new_req is not None:
            same_origin = (
                orig_scheme == dest_scheme
                and (orig.hostname or "").lower() == (dest.hostname or "").lower()
                and orig_port == dest_port
            )
            if not same_origin:
                for k in [k for k in list(new_req.headers) if k.lower() == "authorization"]:
                    del new_req.headers[k]
                for k in [k for k in list(new_req.unredirected_hdrs) if k.lower() == "authorization"]:
                    del new_req.unredirected_hdrs[k]
        return new_req


def _build_safe_opener() -> urllib.request.OpenerDirector:
    opener = urllib.request.OpenerDirector()
    for handler in (
        urllib.request.ProxyHandler(),
        urllib.request.UnknownHandler(),
        urllib.request.HTTPHandler(),
        urllib.request.HTTPSHandler(),
        urllib.request.HTTPDefaultErrorHandler(),
        urllib.request.HTTPErrorProcessor(),
        _SafeRedirectHandler(),
    ):
        opener.add_handler(handler)
    return opener


_HTTP_OPENER = _build_safe_opener()


def http_get(url: str, start: Optional[int] = None, end_excl: Optional[int] = None,
             token: Optional[str] = None, retries: int = 8,
             allow_mirror_token: bool = False):
    validate_fetch_url(url, "request URL")
    headers = {"User-Agent": "voltaxceed-mtp-fetch/1.0"}
    if token and (is_official_hf_origin(url) or allow_mirror_token):
        headers["Authorization"] = f"Bearer {token}"
    if start is not None and end_excl is not None:
        headers["Range"] = f"bytes={start}-{end_excl - 1}"
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            return _HTTP_OPENER.open(req, timeout=60)
        except NonRetryableFetchError:
            raise
        except urllib.error.HTTPError as e:
            if e.code in (400, 401, 403, 404, 410, 416):
                raise NonRetryableFetchError(f"HTTP {e.code} on {url}: {e}") from e
            last_err = e
            if attempt + 1 >= retries:
                break
            wait = min(16, 2 ** attempt)
            print(f"  [retry {attempt + 1}/{retries}] {e} -> sleep {wait}s", flush=True)
            time.sleep(wait)
        except Exception as e:
            last_err = e
            if attempt + 1 >= retries:
                break
            wait = min(16, 2 ** attempt)
            print(f"  [retry {attempt + 1}/{retries}] {e} -> sleep {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"GET failed after {retries} retries: {url}: {last_err}")


def read_exact(r, n: int, what: str) -> bytes:
    chunks = []
    got = 0
    while got < n:
        buf = r.read(n - got)
        if not buf:
            raise RuntimeError(f"unexpected EOF reading {what}: got {got} of {n} bytes")
        chunks.append(buf)
        got += len(buf)
    return b"".join(chunks)


def fetch_shard_header(base_url: str, repo: str, rev: str, shard: str,
                       token: Optional[str], allow_mirror_token: bool = False) -> Tuple[int, dict]:
    shard = validate_shard_path(shard)
    url = hf_url(base_url, repo, rev, shard)
    with http_get(url, 0, 8, token, allow_mirror_token=allow_mirror_token) as r:
        if r.status == 200:
            raise NonRetryableFetchError("server ignored Range header (HTTP 200); aborting partial range fetch")
        if r.status != 206:
            raise NonRetryableFetchError(f"unexpected HTTP status {r.status} for header length Range on {shard} (expected 206)")
        verify_content_range(r, 0, 8, f"{shard} header length")
        raw8 = read_exact(r, 8, f"{shard} header length")
    (hdr_len,) = struct.unpack("<Q", raw8)
    if hdr_len == 0 or hdr_len > 64 * 1024 * 1024:
        raise NonRetryableFetchError(f"implausible safetensors header length {hdr_len} in {shard}")
    with http_get(url, 8, 8 + hdr_len, token, allow_mirror_token=allow_mirror_token) as r:
        if r.status == 200:
            raise NonRetryableFetchError("server ignored Range header (HTTP 200); aborting partial range fetch")
        if r.status != 206:
            raise NonRetryableFetchError(f"unexpected HTTP status {r.status} for header JSON Range on {shard} (expected 206)")
        verify_content_range(r, 8, 8 + hdr_len, f"{shard} header JSON")
        hdr_raw = read_exact(r, hdr_len, f"{shard} header JSON")
        hdr = json.loads(hdr_raw.decode("utf-8"))
    if not isinstance(hdr, dict):
        raise NonRetryableFetchError(f"safetensors header in {shard} is not a JSON object")
    return 8 + hdr_len, hdr


def sha256_file_stream(path: Path, offset: int = 0, length: Optional[int] = None) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        if offset > 0:
            f.seek(offset)
        rem = length
        while rem is None or rem > 0:
            step = 4 * 1024 * 1024 if rem is None else min(4 * 1024 * 1024, rem)
            buf = f.read(step)
            if not buf:
                if rem is not None and rem > 0:
                    raise RuntimeError(f"unexpected EOF in {path} ({rem} bytes remaining)")
                break
            h.update(buf)
            if rem is not None:
                rem -= len(buf)
    return h.hexdigest()


def shape_numel(shape: list, name: str) -> int:
    if not isinstance(shape, list) or not shape:
        raise NonRetryableFetchError(f"tensor {name!r} has invalid shape {shape!r}")
    elems = 1
    for dim in shape:
        if not isinstance(dim, int) or dim <= 0:
            raise NonRetryableFetchError(f"tensor {name!r} has non-positive dimension {dim!r}")
        elems *= dim
    return elems


def resolve_confined_file(base_dir: Path, rel_name: str, tensor_name: str) -> Path:
    if not rel_name:
        raise NonRetryableFetchError(f"manifest entry {tensor_name!r} has empty file path")
    rel = Path(rel_name)
    if rel.is_absolute() or ".." in rel.parts:
        raise NonRetryableFetchError(f"manifest entry {tensor_name!r} escapes directory: {rel_name!r}")
    base_res = base_dir.resolve()
    cand_res = (base_dir / rel).resolve()
    if cand_res != base_res and base_res not in cand_res.parents:
        raise NonRetryableFetchError(f"manifest entry {tensor_name!r} escapes directory: {rel_name!r}")
    return base_dir / rel


def verify_shards_dir(hf_dir: Path, repo: str, rev: str, prefix: str, enforce_pinned: bool) -> int:
    idx_path = hf_dir / "model.safetensors.index.json"
    if not idx_path.is_file():
        print(f"[verify-shards] missing index file: {idx_path}", file=sys.stderr)
        return 1
    try:
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        wmap = idx["weight_map"]
    except Exception as e:
        print(f"[verify-shards] invalid index JSON {idx_path}: {e}", file=sys.stderr)
        return 1

    wanted = sorted((t, s) for t, s in wmap.items() if t.startswith(prefix))
    if not wanted:
        print(f"[verify-shards] no tensors matching prefix {prefix!r} in {idx_path}", file=sys.stderr)
        return 1

    if enforce_pinned and prefix == "mtp.":
        found_names = {t for t, _ in wanted}
        expected_names = set(PINNED_DE4B8E4D_SHA256.keys())
        if found_names != expected_names:
            missing = sorted(expected_names - found_names)
            extra = sorted(found_names - expected_names)
            print(f"[verify-shards] tensor set mismatch against pinned {DEFAULT_REV}: "
                  f"missing={missing}, unexpected={extra}", file=sys.stderr)
            return 1

    shard_headers: Dict[str, Tuple[int, dict, int]] = {}
    for _, shard in wanted:
        if shard in shard_headers:
            continue
        try:
            sp = resolve_confined_file(hf_dir, shard, shard)
        except Exception as e:
            print(f"[verify-shards] unsafe shard path {shard!r}: {e}", file=sys.stderr)
            return 1
        if not sp.is_file():
            print(f"[verify-shards] missing shard file: {sp}", file=sys.stderr)
            return 1
        fsz = sp.stat().st_size
        if fsz < 8:
            print(f"[verify-shards] truncated shard file: {sp}", file=sys.stderr)
            return 1
        try:
            with sp.open("rb") as f:
                (hdr_len,) = struct.unpack("<Q", f.read(8))
                if hdr_len == 0 or hdr_len > 64 * 1024 * 1024 or 8 + hdr_len > fsz:
                    print(f"[verify-shards] invalid header length {hdr_len} in {sp}", file=sys.stderr)
                    return 1
                hdr = json.loads(f.read(hdr_len).decode("utf-8"))
            if not isinstance(hdr, dict):
                print(f"[verify-shards] header JSON in {sp} is not an object", file=sys.stderr)
                return 1
        except Exception as e:
            print(f"[verify-shards] failed reading shard header {sp}: {e}", file=sys.stderr)
            return 1
        shard_headers[shard] = (8 + hdr_len, hdr, fsz)

    ok = 0
    bad = 0
    total_bytes = 0
    for name, shard in wanted:
        data_base, hdr, fsz = shard_headers[shard]
        if name not in hdr or not isinstance(hdr[name], dict):
            print(f"  FAIL {name}: missing from shard header {shard}", file=sys.stderr)
            bad += 1
            continue
        meta = hdr[name]
        dtype = meta.get("dtype", "")
        shape = meta.get("shape", [])
        offsets = meta.get("data_offsets")
        try:
            if not isinstance(offsets, list) or len(offsets) != 2:
                raise ValueError(f"invalid data_offsets {offsets!r}")
            off0, off1 = offsets
            if not isinstance(off0, int) or not isinstance(off1, int):
                raise TypeError(f"non-integer data_offsets {offsets!r}")
            nbytes = off1 - off0
            elems = shape_numel(shape, name)
        except Exception as e:
            print(f"  FAIL {name}: malformed metadata ({e})", file=sys.stderr)
            bad += 1
            continue
        if dtype != "BF16" or off0 < 0 or off1 <= off0 or nbytes != elems * 2 or data_base + off1 > fsz:
            print(f"  FAIL {name}: invalid BF16 slice metadata (dtype={dtype}, shape={shape}, offsets={[off0, off1]})",
                  file=sys.stderr)
            bad += 1
            continue
        sp = hf_dir / shard
        got = sha256_file_stream(sp, offset=data_base + off0, length=nbytes).lower()
        want = PINNED_DE4B8E4D_SHA256.get(name) if enforce_pinned else None
        if enforce_pinned and want is None:
            print(f"  FAIL {name}: tensor not in pinned {DEFAULT_REV} table", file=sys.stderr)
            bad += 1
            continue
        if want is not None and got != want:
            print(f"  FAIL {name}: sha256 {got} != pinned {want}", file=sys.stderr)
            bad += 1
            continue
        ok += 1
        total_bytes += nbytes
        print(f"  OK   {name:58s} {nbytes:12,d} B  sha256={got}  ({shard})")

    print(f"[verify-shards] {ok} ok, {bad} bad, {total_bytes / 1e9:.3f} GB "
          f"({'pinned ' + DEFAULT_REV if enforce_pinned else 'unpinned slice check'})")
    return 0 if (bad == 0 and ok > 0) else 1


def verify_manifest_dir(
    out_dir: Path,
    custom_hashes_ok: bool,
    expected_repo: str = DEFAULT_REPO,
    expected_rev: str = DEFAULT_REV,
) -> int:
    if not out_dir.is_dir():
        print(f"[verify-manifest] directory does not exist: {out_dir}", file=sys.stderr)
        return 1
    mans = sorted(out_dir.glob("manifest*.json"))
    if not mans:
        print(f"[verify-manifest] no manifest*.json found in {out_dir}", file=sys.stderr)
        return 1

    use_pinned = is_pinned_target(expected_repo, expected_rev) and not custom_hashes_ok
    entries: List[dict] = []
    for mp in mans:
        try:
            doc = json.loads(mp.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[verify-manifest] invalid JSON in {mp}: {e}", file=sys.stderr)
            return 1
        if isinstance(doc, dict):
            raw_repo = doc.get("repo", expected_repo)
            raw_rev = doc.get("rev", expected_rev)
            if not isinstance(raw_repo, str) or not isinstance(raw_rev, str):
                print(f"[verify-manifest] non-string repo/rev in {mp}", file=sys.stderr)
                return 1
            if use_pinned and not is_pinned_target(raw_repo, raw_rev):
                print(
                    f"[verify-manifest] unexpected manifest repo/rev ({raw_repo!r} @ {raw_rev!r}) "
                    f"for pinned {DEFAULT_REV} verification in {mp}",
                    file=sys.stderr,
                )
                return 1
            if not use_pinned and is_pinned_target(raw_repo, raw_rev) and not custom_hashes_ok:
                use_pinned = True
            items = doc.get("tensors", [])
        elif isinstance(doc, list):
            if not custom_hashes_ok:
                use_pinned = True
            items = doc
        else:
            print(f"[verify-manifest] malformed manifest root in {mp}", file=sys.stderr)
            return 1
        if not isinstance(items, list):
            print(f"[verify-manifest] malformed tensors array in {mp}", file=sys.stderr)
            return 1
        for item in items:
            if not isinstance(item, dict):
                print(f"[verify-manifest] malformed tensor entry in {mp}", file=sys.stderr)
                return 1
            entries.append(item)

    if not entries:
        print(f"[verify-manifest] manifest tensor list is empty in {out_dir}", file=sys.stderr)
        return 1

    entry_names = [str(e.get("name", "")) for e in entries]
    if len(set(entry_names)) != len(entry_names):
        print(f"[verify-manifest] duplicate tensor entries in manifest(s) under {out_dir}", file=sys.stderr)
        return 1

    if use_pinned:
        seen_names = set(entry_names)
        expected_names = set(PINNED_DE4B8E4D_SHA256.keys())
        if seen_names != expected_names:
            missing = sorted(expected_names - seen_names)
            extra = sorted(seen_names - expected_names)
            print(f"[verify-manifest] tensor set mismatch against pinned {DEFAULT_REV}: "
                  f"missing={missing}, unexpected={extra}", file=sys.stderr)
            return 1

    ok = 0
    bad = 0
    total_bytes = 0
    for entry in entries:
        name = str(entry.get("name", ""))
        rel_file = str(entry.get("file", f"{name}.bin"))
        rec_sha = str(entry.get("sha256", "")).lower()
        try:
            fp = resolve_confined_file(out_dir, rel_file, name)
        except Exception as e:
            print(f"  FAIL {name}: {e}", file=sys.stderr)
            bad += 1
            continue
        if not fp.is_file():
            print(f"  FAIL {name}: missing file {fp}", file=sys.stderr)
            bad += 1
            continue
        try:
            offset = int(entry.get("offset", 0))
            has_offset = "offset" in entry
            want_nbytes: Optional[int] = int(entry["nbytes"]) if "nbytes" in entry else None
        except (ValueError, TypeError) as e:
            print(f"  FAIL {name}: malformed offset/nbytes ({e})", file=sys.stderr)
            bad += 1
            continue
        if "shape" in entry:
            try:
                shape_bytes = shape_numel(entry["shape"], name) * 2
            except Exception as e:
                print(f"  FAIL {name}: {e}", file=sys.stderr)
                bad += 1
                continue
            if want_nbytes is not None and want_nbytes != shape_bytes:
                print(f"  FAIL {name}: manifest nbytes={want_nbytes} != BF16 shape bytes {shape_bytes}",
                      file=sys.stderr)
                bad += 1
                continue
            want_nbytes = shape_bytes
        fsz = fp.stat().st_size
        if want_nbytes is not None:
            if offset < 0 or want_nbytes < 0 or offset + want_nbytes > fsz or (not has_offset and fsz != want_nbytes):
                print(f"  FAIL {name}: file size {fsz} B mismatches expected {want_nbytes} B", file=sys.stderr)
                bad += 1
                continue
        elif offset < 0 or offset > fsz:
            print(f"  FAIL {name}: offset {offset} outside file size {fsz}", file=sys.stderr)
            bad += 1
            continue
        got = sha256_file_stream(fp, offset=offset, length=want_nbytes).lower()
        want = PINNED_DE4B8E4D_SHA256.get(name, "") if use_pinned else rec_sha
        if len(want) != 64 or got != want or (len(rec_sha) == 64 and got != rec_sha):
            print(f"  FAIL {name}: sha256 {got} != expected {want or rec_sha}", file=sys.stderr)
            bad += 1
            continue
        ok += 1
        total_bytes += want_nbytes if want_nbytes is not None else fsz

    print(f"[verify-manifest] {out_dir} ({len(mans)} manifest file(s)): "
          f"{ok} ok, {bad} bad, {total_bytes / 1e9:.3f} GB")
    return 0 if (bad == 0 and ok > 0) else 1


def load_known_sha256(out: Path, repo: str, rev: str, enforce_pinned: bool) -> Dict[str, str]:
    known: Dict[str, str] = {}
    if out.is_dir():
        for mp in sorted(out.glob("manifest*.json")):
            try:
                doc = json.loads(mp.read_text(encoding="utf-8"))
                items = doc.get("tensors", []) if isinstance(doc, dict) else doc
                if isinstance(items, list):
                    for entry in items:
                        if isinstance(entry, dict):
                            name = entry.get("name", "")
                            digest = entry.get("sha256", "")
                            if isinstance(name, str) and isinstance(digest, str) and len(digest) == 64:
                                known[name] = digest.lower()
            except Exception:
                continue
    # Authoritative upstream digests override any self-recorded local manifest for the pinned revision.
    if enforce_pinned and is_pinned_target(repo, rev):
        known.update(PINNED_DE4B8E4D_SHA256)
    return known


def stream_range(url: str, start: int, end_excl: int, dst: Path, token: Optional[str],
                 expected_sha256: Optional[str] = None, allow_mirror_token: bool = False) -> str:
    expected = end_excl - start
    if expected < 0:
        raise NonRetryableFetchError(f"negative byte range [{start}, {end_excl}) for {dst.name}")
    tmp_raw = dst.with_suffix(dst.suffix + ".part")
    if tmp_raw.is_symlink():
        raise NonRetryableFetchError(f"refusing symlink temporary file {tmp_raw}")
    tmp = resolve_confined_file(dst.parent, tmp_raw.name, tmp_raw.name)
    if expected == 0:
        got_empty = hashlib.sha256().hexdigest()
        if expected_sha256 is not None and got_empty.lower() != expected_sha256.lower():
            if tmp.exists():
                tmp.unlink()
            raise NonRetryableFetchError(f"downloaded {dst.name} sha256 {got_empty} != expected sha256 {expected_sha256}")
        tmp.write_bytes(b"")
        os.replace(tmp, dst)
        return got_empty
    done = tmp.stat().st_size if tmp.exists() else 0
    if done > expected:
        tmp.unlink()
        done = 0
    h = hashlib.sha256()
    if done:
        with tmp.open("rb") as f:
            while True:
                chunk = f.read(4 * 1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
    mode = "ab" if done else "wb"
    max_retries = 8
    attempt = 0
    while done < expected:
        try:
            with http_get(url, start + done, end_excl, token, retries=1, allow_mirror_token=allow_mirror_token) as r:
                if r.status == 200:
                    raise NonRetryableFetchError("server ignored Range header (HTTP 200); aborting partial range fetch")
                if r.status != 206:
                    raise RuntimeError(f"unexpected HTTP status {r.status} for Range request (expected 206)")
                verify_content_range(r, start + done, end_excl, dst.name)
                with tmp.open(mode) as f:
                    while done < expected:
                        want_now = min(4 * 1024 * 1024, expected - done)
                        buf = r.read(want_now)
                        if not buf:
                            break
                        if len(buf) > expected - done:
                            f.close()
                            if tmp.exists():
                                tmp.unlink()
                            raise NonRetryableFetchError(f"server sent oversized response on {dst.name}")
                        f.write(buf)
                        h.update(buf)
                        done += len(buf)
                    if done == expected:
                        extra = r.read(1)
                        if extra:
                            f.close()
                            if tmp.exists():
                                tmp.unlink()
                            raise NonRetryableFetchError(f"server sent extra bytes beyond requested range on {dst.name}")
            mode = "ab"
            if done < expected:
                if attempt >= max_retries:
                    raise RuntimeError(f"premature EOF after {max_retries} retries on {dst.name} ({done}/{expected})")
                wait = min(16, 2 ** attempt)
                attempt += 1
                print(f"  [resume {attempt}/{max_retries} at {done}/{expected}] premature EOF -> sleep {wait}s", flush=True)
                time.sleep(wait)
        except NonRetryableFetchError:
            raise
        except urllib.error.HTTPError as e:
            if e.code in (400, 401, 403, 404, 410, 416):
                raise NonRetryableFetchError(f"HTTP {e.code} on {url}: {e}") from e
            if attempt >= max_retries:
                raise RuntimeError(f"range fetch failed after {max_retries} retries on {dst.name}: {e}") from e
            wait = min(16, 2 ** attempt)
            attempt += 1
            print(f"  [resume {attempt}/{max_retries} at {done}/{expected}] {e} -> sleep {wait}s", flush=True)
            time.sleep(wait)
            mode = "ab"
        except Exception as e:
            if attempt >= max_retries:
                raise RuntimeError(f"range fetch failed after {max_retries} retries on {dst.name}: {e}") from e
            wait = min(16, 2 ** attempt)
            attempt += 1
            print(f"  [resume {attempt}/{max_retries} at {done}/{expected}] {e} -> sleep {wait}s", flush=True)
            time.sleep(wait)
            mode = "ab"
    if done != expected:
        raise RuntimeError(f"short read on {dst.name}: {done} != {expected}")
    digest = h.hexdigest()
    if expected_sha256 is not None and digest.lower() != expected_sha256.lower():
        if tmp.exists():
            tmp.unlink()
        raise NonRetryableFetchError(f"downloaded {dst.name} sha256 {digest} != expected sha256 {expected_sha256}")
    os.replace(tmp, dst)
    return digest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out_pos", nargs="?", help="output directory")
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--rev", default=DEFAULT_REV)
    ap.add_argument("--prefix", default="mtp.", help="tensor name prefix to fetch")
    ap.add_argument("--out", required=False, help="output directory")
    ap.add_argument("--conns", type=int, default=8, help="concurrent download workers (1..32)")
    ap.add_argument("--part", default="0/1", help="k/n shard of tensor list for multi-line split")
    ap.add_argument("--yes", "-y", action="store_true", help="non-interactive confirmation flag")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-hf-token", action="store_true",
                    help="ignore HF_TOKEN and HUGGING_FACE_HUB_TOKEN environment variables")
    ap.add_argument("--base-url", default=os.environ.get("VX_MTP_BASE_URL", DEFAULT_BASE_URL),
                    help="upstream base URL (default: VX_MTP_BASE_URL or https://huggingface.co)")
    ap.add_argument("--allow-custom-manifest-hashes", action="store_true",
                    help="allow non-pinned SHA-256 digests when fetching from a loopback --base-url")
    ap.add_argument("--skip-pinned-hash-check", action="store_true",
                    help="skip pinned de4b8e4d SHA-256 check for synthetic tiny tensors in offline/loopback tests")
    ap.add_argument("--verify-shards", metavar="LOCAL_HF_DIR",
                    help="recompute and verify all mtp.* tensor slices from local safetensors shards offline")
    ap.add_argument("--verify-manifest", metavar="OUT_DIR",
                    help="recompute and verify downloaded raw tensor files against manifest and pinned digests")
    args = ap.parse_args()

    loopback = is_loopback_base_url(args.base_url)
    if args.allow_custom_manifest_hashes and not loopback:
        ap.error("--allow-custom-manifest-hashes is only permitted with a loopback --base-url (http://127.0.0.1:...)")

    if args.verify_shards and args.verify_manifest:
        ap.error("--verify-shards and --verify-manifest are mutually exclusive")

    if args.verify_shards:
        enforce_pinned = (
            is_pinned_target(args.repo, args.rev)
            and not args.skip_pinned_hash_check
            and not (args.allow_custom_manifest_hashes and loopback)
        )
        return verify_shards_dir(Path(args.verify_shards), args.repo, args.rev, args.prefix, enforce_pinned)

    if args.verify_manifest:
        custom_ok = bool(args.skip_pinned_hash_check or (args.allow_custom_manifest_hashes and loopback))
        return verify_manifest_dir(
            Path(args.verify_manifest),
            custom_hashes_ok=custom_ok,
            expected_repo=args.repo,
            expected_rev=args.rev,
        )

    if args.skip_pinned_hash_check and not loopback and is_pinned_target(args.repo, args.rev):
        ap.error("--skip-pinned-hash-check requires a loopback --base-url when fetching a pinned revision")

    try:
        validate_fetch_url(args.base_url, "--base-url")
    except NonRetryableFetchError as e:
        ap.error(str(e))

    out_arg = args.out if args.out else args.out_pos
    if args.out and args.out_pos and Path(args.out) != Path(args.out_pos):
        ap.error("conflicting positional OUT_DIR and --out")
    if not out_arg:
        ap.error("output directory is required (pass OUT_DIR or --out OUT_DIR)")
    if args.conns < 1:
        ap.error("--conns must be >= 1")

    parts = args.part.split("/")
    if len(parts) != 2:
        ap.error("--part must have form k/n (e.g. 0/1)")
    try:
        k, n = int(parts[0]), int(parts[1])
    except ValueError:
        ap.error("--part must contain integer k/n (e.g. 0/1)")
    if not (0 <= k < n):
        ap.error("--part must satisfy 0 <= k < n")

    no_token = args.no_hf_token or os.environ.get("VX_NO_HF_TOKEN", "") == "1"
    official_hf = is_official_hf_origin(args.base_url)
    if no_token:
        token = None
        using_mirror_token = False
    elif official_hf:
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        using_mirror_token = False
    else:
        # Never send Hugging Face credentials to a custom mirror; require a dedicated mirror token if auth is needed.
        token = os.environ.get("VX_MTP_MIRROR_TOKEN") or None
        using_mirror_token = bool(token)
    out = Path(out_arg)
    out.mkdir(parents=True, exist_ok=True)

    custom_hashes_ok = bool(loopback and (args.allow_custom_manifest_hashes or args.skip_pinned_hash_check))
    enforce_pinned = is_pinned_target(args.repo, args.rev) and not custom_hashes_ok

    idx_url = hf_url(args.base_url, args.repo, args.rev, "model.safetensors.index.json")
    print(f"[index] {idx_url}", flush=True)
    max_index_bytes = 64 * 1024 * 1024
    with http_get(idx_url, token=token, allow_mirror_token=using_mirror_token) as r:
        raw_idx = r.read(max_index_bytes + 1)
        if len(raw_idx) > max_index_bytes:
            raise NonRetryableFetchError(f"model.safetensors.index.json exceeds {max_index_bytes} bytes limit")
        idx = json.loads(raw_idx.decode("utf-8"))
    if not isinstance(idx, dict) or not isinstance(idx.get("weight_map"), dict):
        raise NonRetryableFetchError("model.safetensors.index.json missing valid weight_map object")
    wmap: Dict[str, str] = idx["weight_map"]
    wanted = sorted((t, validate_shard_path(s)) for t, s in wmap.items() if t.startswith(args.prefix))
    print(f"[index] {len(wanted)} tensors matching {args.prefix!r} across "
          f"{len({s for _, s in wanted})} shard(s)", flush=True)

    if enforce_pinned and args.prefix == "mtp.":
        found_names = {t for t, _ in wanted}
        expected_names = set(PINNED_DE4B8E4D_SHA256.keys())
        if found_names != expected_names:
            missing = sorted(expected_names - found_names)
            extra = sorted(found_names - expected_names)
            raise NonRetryableFetchError(
                f"index tensor set mismatch against pinned {DEFAULT_REV}: missing={missing}, unexpected={extra}"
            )

    shards = sorted({s for _, s in wanted})
    headers: Dict[str, Tuple[int, dict]] = {}
    for s in shards:
        headers[s] = fetch_shard_header(args.base_url, args.repo, args.rev, s, token, allow_mirror_token=using_mirror_token)

    manifest: List[dict] = []
    seen_files = set()
    total = 0
    for name, shard in wanted:
        safe_base = "".join("_" if (ch in '/\\<>:"|?*' or ord(ch) < 32) else ch for ch in name)
        if not safe_base or ".." in safe_base or os.path.basename(safe_base) != safe_base:
            raise NonRetryableFetchError(f"unsafe tensor filename derived from {name!r}: {safe_base!r}")
        out_file = safe_base + ".bin"
        if out_file.lower() in seen_files:
            raise NonRetryableFetchError(f"colliding output filename {out_file!r} for tensor {name!r}")
        seen_files.add(out_file.lower())
        data_base, hdr = headers[shard]
        if name not in hdr or not isinstance(hdr[name], dict):
            raise NonRetryableFetchError(f"tensor {name!r} missing from shard header {shard}")
        meta = hdr[name]
        dtype = meta.get("dtype")
        shape = meta.get("shape")
        offsets = meta.get("data_offsets")
        if dtype != "BF16":
            raise NonRetryableFetchError(f"tensor {name!r} has unsupported dtype {dtype!r} (expected 'BF16')")
        if (not isinstance(offsets, list) or len(offsets) != 2 or
                not isinstance(offsets[0], int) or not isinstance(offsets[1], int)):
            raise NonRetryableFetchError(f"tensor {name!r} has invalid data_offsets {offsets!r}")
        off0, off1 = offsets
        nbytes = off1 - off0
        elems = shape_numel(shape, name)
        if off0 < 0 or off1 <= off0 or nbytes != elems * 2:
            raise NonRetryableFetchError(
                f"tensor {name!r} has invalid BF16 byte slice offsets={offsets!r} for shape={shape!r}"
            )
        total += nbytes
        manifest.append({
            "name": name, "shard": shard, "dtype": dtype, "shape": shape,
            "byte_start": data_base + off0, "byte_end": data_base + off1, "nbytes": nbytes,
            "file": out_file,
        })
    print(f"[plan] total {total / 1e9:.3f} GB ({total:,} B); part {k}/{n}", flush=True)
    if args.dry_run:
        for m in manifest:
            print(f"  {m['name']:52s} {str(m['shape']):22s} {m['dtype']:5s} {m['nbytes']/1e6:9.2f} MB  ({m['shard']})")
        return 0

    mine: List[dict] = [m for i, m in enumerate(manifest) if i % n == k]
    known_sha = load_known_sha256(out, args.repo, args.rev, enforce_pinned=enforce_pinned)
    t0 = time.time()
    done_bytes = 0
    print_lock = threading.Lock()

    def fetch_one(idx_and_m: Tuple[int, dict]) -> int:
        i, m = idx_and_m
        dst = out / m["file"]
        if dst.is_symlink():
            raise NonRetryableFetchError(f"refusing symlink output file {dst}")
        dst = resolve_confined_file(out, m["file"], m["name"])
        expected_sha = known_sha.get(m["name"])
        if enforce_pinned and expected_sha is None:
            raise NonRetryableFetchError(f"missing pinned digest for {m['name']!r}")
        if dst.exists() and dst.stat().st_size == m["nbytes"] and expected_sha is not None:
            h = sha256_file_stream(dst)
            if h.lower() == expected_sha:
                m["sha256"] = h
                with print_lock:
                    print(f"[{i}/{len(mine)}] skip {m['name']} ({m['nbytes']/1e6:.1f} MB, verified sha256={h[:12]})", flush=True)
                return 0
            with print_lock:
                print(f"[{i}/{len(mine)}] redownload {m['name']} (existing file sha256 {h[:12]} != expected {expected_sha[:12]})", flush=True)
            dst.unlink()
        elif dst.exists():
            # Stale file without an authoritative or recorded digest (or mismatched byte size): re-fetch cleanly.
            dst.unlink()
        url = hf_url(args.base_url, args.repo, args.rev, m["shard"])
        ts = time.time()
        h = stream_range(
            url, m["byte_start"], m["byte_end"], dst, token,
            expected_sha256=expected_sha, allow_mirror_token=using_mirror_token,
        )
        dt = max(1e-3, time.time() - ts)
        m["sha256"] = h
        with print_lock:
            print(f"[{i}/{len(mine)}] ok   {m['name']} ({m['nbytes']/1e6:.1f} MB in {dt:.1f}s = "
                  f"{m['nbytes']/1e6/dt:.2f} MB/s, sha256={h[:12]})", flush=True)
        return int(m["nbytes"])

    workers = max(1, min(32, int(args.conns)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for fetched_b in ex.map(fetch_one, enumerate(mine, 1)):
            done_bytes += fetched_b

    manifest_name = "manifest.json" if (k == 0 and n == 1) else f"manifest_part{k}of{n}.json"
    mf_path = out / manifest_name
    mf_doc = {
        "repo": args.repo,
        "rev": args.rev,
        "part": args.part,
    }
    if loopback:
        mf_doc["base_url"] = args.base_url
        if not enforce_pinned:
            mf_doc["custom_hashes"] = True
    mf_doc["tensors"] = mine
    if mf_path.is_symlink():
        raise NonRetryableFetchError(f"refusing symlink manifest file {mf_path}")
    mf_path = resolve_confined_file(out, mf_path.name, mf_path.name)
    tmp_mf = mf_path.with_suffix(".json.tmp")
    if tmp_mf.is_symlink():
        raise NonRetryableFetchError(f"refusing symlink temporary file {tmp_mf}")
    tmp_mf = resolve_confined_file(out, tmp_mf.name, tmp_mf.name)
    tmp_mf.write_text(json.dumps(mf_doc, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_mf, mf_path)
    el = max(1e-3, time.time() - t0)
    print(f"[done] part {k}/{n}: fetched {done_bytes/1e6:.1f} MB in {el:.1f}s -> {mf_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
