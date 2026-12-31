# SPDX-License-Identifier: MIT
"""Shared stdlib-first helpers for the CUDAXceed v1.0.0 Real-World E2E Test Suite.

Design goals:
- Runs out-of-the-box on Python 3.9+ (Linux & Windows) with ZERO mandatory third-party deps.
- Automatically bridges to `httpx`, `openai`, `anthropic`, and `jsonschema` when installed.
- Supports BOTH unified `vx serve` and dense `vx dense serve` lifecycle, health polling,
  Prometheus metrics, slot polling, raw TCP mid-stream abort, and clean SIGINT/CTRL_BREAK/CTRL_C
  teardown with full stdout/stderr diagnostics on failure.
- Generates valid PNG/JPEG images, corrupt/LFS/truncated GGUF & FITQ files, and valid
  GPT-2 byte-level BPE mock tokenizer directories programmatically (zero external blobs).
"""

from __future__ import annotations

import base64
import collections
import concurrent.futures
import dataclasses
import http.client
import importlib.util
import json
import os
import platform
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import zlib
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Iterable, List, Optional, Sequence, Tuple

IS_WINDOWS = platform.system() == "Windows"
REPLACEMENT_CHAR = "\ufffd"

# Standard leaked reasoning/tool markers that must NEVER appear inside OpenAI `content`
# when reasoning/tool separation is active.
LEAKED_THINK_MARKERS = (
    "<think>",
    "</think>",
    "[THINK]",
    "[/THINK]",
    "<|channel>thought",
    "<channel|>",
    "<think:opensource>",
    "</think:opensource>",
    "<|start|>assistant to=self",
)

LEAKED_DSML_MARKERS = (
    "<\uff5cDSML\uff5ccalls>",
    "</\uff5cDSML\uff5ccalls>",
    "<\uff5cDSML\uff5cinvoke",
)


# ---------------------------------------------------------------------------
# Optional third-party capability probes
# ---------------------------------------------------------------------------

def has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def has_httpx() -> bool:
    return has_module("httpx")


def has_openai_sdk() -> bool:
    return has_module("openai")


def has_anthropic_sdk() -> bool:
    return has_module("anthropic")


def has_jsonschema() -> bool:
    return has_module("jsonschema")


# ---------------------------------------------------------------------------
# UTF-8 / Korean / CJK / Emoji safety assertions
# ---------------------------------------------------------------------------

def assert_zero_replacement_char(text: str, *, context: str = "") -> None:
    """Assert that `text` contains zero U+FFFD replacement characters."""
    idx = text.find(REPLACEMENT_CHAR)
    if idx != -1:
        snippet = text[max(0, idx - 24) : idx + 24]
        prefix = f"[{context}] " if context else ""
        raise AssertionError(
            f"{prefix}Found U+FFFD replacement character at index {idx} in snippet {snippet!r}"
        )


def assert_valid_utf8_bytes(raw: bytes, *, context: str = "") -> str:
    """Strictly decode `raw` as UTF-8 and ensure zero U+FFFD characters."""
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        prefix = f"[{context}] " if context else ""
        raise AssertionError(f"{prefix}Invalid UTF-8 byte sequence: {exc}") from exc
    assert_zero_replacement_char(text, context=context)
    return text


def contains_hangul(text: str) -> bool:
    return any("\uac00" <= ch <= "\ud7a3" or "\u3131" <= ch <= "\u318e" for ch in text)


def contains_non_ascii_multibyte(text: str) -> bool:
    return any(ord(ch) >= 0x800 for ch in text)


# ---------------------------------------------------------------------------
# Built-in JSON Schema validator (with automatic `jsonschema` upgrade)
# ---------------------------------------------------------------------------

def _validate_json_schema_builtin(instance: Any, schema: Dict[str, Any], path: str = "$") -> None:
    if not isinstance(schema, dict):
        return
    if "enum" in schema:
        if instance not in schema["enum"]:
            raise AssertionError(f"{path}: {instance!r} not in enum {schema['enum']!r}")
    if "const" in schema:
        if instance != schema["const"]:
            raise AssertionError(f"{path}: {instance!r} != const {schema['const']!r}")
    if "anyOf" in schema:
        errors: List[str] = []
        for sub in schema["anyOf"]:
            try:
                _validate_json_schema_builtin(instance, sub, path)
                errors.clear()
                break
            except AssertionError as exc:
                errors.append(str(exc))
        if errors:
            raise AssertionError(f"{path}: failed all anyOf branches: {errors}")

    expected_type = schema.get("type")
    if expected_type is not None:
        types = expected_type if isinstance(expected_type, list) else [expected_type]
        matched = False
        for t in types:
            if t == "null" and instance is None:
                matched = True
            elif t == "boolean" and isinstance(instance, bool):
                matched = True
            elif t == "integer" and isinstance(instance, int) and not isinstance(instance, bool):
                matched = True
            elif t == "number" and isinstance(instance, (int, float)) and not isinstance(instance, bool):
                matched = True
            elif t == "string" and isinstance(instance, str):
                matched = True
            elif t == "array" and isinstance(instance, list):
                matched = True
            elif t == "object" and isinstance(instance, dict):
                matched = True
        if not matched:
            raise AssertionError(
                f"{path}: expected type {expected_type!r}, got {type(instance).__name__} ({instance!r})"
            )

    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            raise AssertionError(f"{path}: {instance} < minimum {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            raise AssertionError(f"{path}: {instance} > maximum {schema['maximum']}")

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < schema["minLength"]:
            raise AssertionError(f"{path}: len({instance!r}) < minLength {schema['minLength']}")
        if "maxLength" in schema and len(instance) > schema["maxLength"]:
            raise AssertionError(f"{path}: len({instance!r}) > maxLength {schema['maxLength']}")
        if "pattern" in schema and re.search(schema["pattern"], instance) is None:
            raise AssertionError(f"{path}: {instance!r} does not match pattern {schema['pattern']!r}")

    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < schema["minItems"]:
            raise AssertionError(f"{path}: len={len(instance)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            raise AssertionError(f"{path}: len={len(instance)} > maxItems {schema['maxItems']}")
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, item in enumerate(instance):
                _validate_json_schema_builtin(item, item_schema, f"{path}[{idx}]")

    if isinstance(instance, dict):
        props = schema.get("properties", {})
        for req_key in schema.get("required", []):
            if req_key not in instance:
                raise AssertionError(f"{path}: missing required property {req_key!r}")
        for key, val in instance.items():
            if key in props:
                _validate_json_schema_builtin(val, props[key], f"{path}.{key}")
            elif schema.get("additionalProperties") is False:
                raise AssertionError(f"{path}: unexpected additional property {key!r}")
            elif isinstance(schema.get("additionalProperties"), dict):
                _validate_json_schema_builtin(val, schema["additionalProperties"], f"{path}.{key}")


def validate_json_schema(instance: Any, schema: Dict[str, Any]) -> None:
    """Validate `instance` against JSON Schema using `jsonschema` if installed, else built-in."""
    if has_jsonschema():
        import jsonschema  # type: ignore

        try:
            jsonschema.validate(instance=instance, schema=schema)
        except jsonschema.ValidationError as exc:
            raise AssertionError(str(exc)) from exc
    else:
        _validate_json_schema_builtin(instance, schema)


# ---------------------------------------------------------------------------
# Programmatic binary & text fixtures (zero external blobs)
# ---------------------------------------------------------------------------

def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def make_minimal_png_bytes(
    width: int = 1,
    height: int = 1,
    rgb: Tuple[int, int, int] = (220, 40, 40),
) -> bytes:
    """Generate a valid RGB PNG image purely via stdlib `struct` + `zlib`."""
    if width < 1 or height < 1:
        raise ValueError("PNG width and height must be >= 1")
    r, g, b = (int(c) & 0xFF for c in rgb)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)  # 8-bit RGB
    row = b"\x00" + bytes([r, g, b]) * width
    raw = row * height
    idat = zlib.compress(raw, level=6)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


def make_minimal_jpeg_bytes() -> bytes:
    """Generate a valid 1x1 3-component baseline SOF0 JFIF JPEG purely programmatically.

    All 3 components (Y, Cb, Cr) share DQT 0 (all 1s), DC Huffman table 0 (code `0` -> diff 0),
    and AC Huffman table 0 (code `0` -> EOB). The 3 MCUs encode as 6 zero-bits padded with two
    one-bits (`0b00000011` = `0x03`), matching ITU-T T.81 / JFIF 1.01 and accepted by stb_image,
    Pillow, OpenCV, GDI+, and browsers.
    """
    soi = b"\xff\xd8"
    app0 = b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    dqt = b"\xff\xdb" + struct.pack(">H", 67) + b"\x00" + bytes([1] * 64)
    sof0 = (
        b"\xff\xc0"
        + struct.pack(">HBHHB", 17, 8, 1, 1, 3)
        + bytes([1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0])
    )
    dht_dc = b"\xff\xc4" + struct.pack(">H", 20) + b"\x00" + bytes([1] + [0] * 15) + b"\x00"
    dht_ac = b"\xff\xc4" + struct.pack(">H", 20) + b"\x10" + bytes([1] + [0] * 15) + b"\x00"
    sos = (
        b"\xff\xda"
        + struct.pack(">HB", 12, 3)
        + bytes([1, 0x00, 2, 0x00, 3, 0x00])
        + bytes([0x00, 0x3F, 0x00])
    )
    scan_data = b"\x03"
    eoi = b"\xff\xd9"
    return soi + app0 + dqt + sof0 + dht_dc + dht_ac + sos + scan_data + eoi


def make_png_data_uri(
    width: int = 2,
    height: int = 2,
    rgb: Tuple[int, int, int] = (220, 40, 40),
) -> Tuple[str, str]:
    """Return `(base64_str, data_uri)` for a programmatic PNG."""
    b64 = base64.b64encode(make_minimal_png_bytes(width=width, height=height, rgb=rgb)).decode("ascii")
    return b64, f"data:image/png;base64,{b64}"


def make_jpeg_data_uri() -> Tuple[str, str]:
    """Return `(base64_str, data_uri)` for a programmatic JPEG."""
    b64 = base64.b64encode(make_minimal_jpeg_bytes()).decode("ascii")
    return b64, f"data:image/jpeg;base64,{b64}"


def write_corrupt_fixtures(dest_dir: Path) -> Dict[str, Path]:
    """Create corrupt/LFS/truncated GGUF and FITQ fixture files in `dest_dir`."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    files: Dict[str, bytes] = {
        "corrupt_lfs_pointer.gguf": (
            b"version https://git-lfs.github.com/spec/v1\n"
            b"oid sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\n"
            b"size 19876543210\n"
        ),
        "truncated_header.gguf": b"GGUF\x03\x00\x00\x00\x01\x00\x00\x00",
        "zero_byte.gguf": b"",
        "bad_magic.fitq": b"BAD!\x01\x00\x00\x00" + (b"\x00" * 56),
        "truncated_fitq.fitq": b"FITQ\x01\x00\x00\x00\x40\x00\x00\x00",
    }
    paths: Dict[str, Path] = {}
    for name, payload in files.items():
        p = dest_dir / name
        p.write_bytes(payload)
        paths[name] = p
    return paths


def write_mock_tok_dir(dest_dir: Path, *, model_name: str = "mock-qwen4") -> Path:
    """Create a complete valid tokenizer directory matching `load_vocab_dir_impl` (`src/serve/tokenizer.cpp`).

    Contains the exact 256-entry GPT-2 byte-level alphabet plus Qwen/ChatML special tokens,
    `vocab.json`, `merges.txt`, `token_type.json`, `tokenizer.json`, and `chat_template.jinja`.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    tokens: List[str] = []
    types: List[int] = []
    extra = 0
    for b in range(256):
        printable = (0x21 <= b <= 0x7E) or (0xA1 <= b <= 0xAC) or (b >= 0xAE)
        cp = b if printable else (256 + extra)
        if not printable:
            extra += 1
        tokens.append(chr(cp))
        types.append(1)  # kTokNormal

    specials = [
        ("<|endoftext|>", 3),  # kTokControl
        ("<|im_start|>", 3),
        ("<|im_end|>", 3),
        ("<think>", 4),        # kTokUserDefined
        ("</think>", 4),
        ("<tool_call>", 4),
        ("</tool_call>", 4),
    ]
    eos_id = -1
    for tok_str, tok_type in specials:
        idx = len(tokens)
        tokens.append(tok_str)
        types.append(tok_type)
        if tok_str == "<|im_end|>":
            eos_id = idx

    vocab_map = {tok: idx for idx, tok in enumerate(tokens)}
    (dest_dir / "vocab.json").write_text(
        json.dumps(vocab_map, ensure_ascii=False), encoding="utf-8"
    )
    (dest_dir / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
    (dest_dir / "token_type.json").write_text(json.dumps(types), encoding="utf-8")
    (dest_dir / "tokenizer.json").write_text(
        json.dumps(
            {
                "model": "gpt2",
                "pre": "qwen35",
                "add_bos_token": False,
                "ignore_merges": False,
                "special_ids": {
                    "tokenizer.ggml.bos_token_id": -1,
                    "tokenizer.ggml.eos_token_id": eos_id,
                    "tokenizer.ggml.padding_token_id": 256,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    chat_template = (
        "{% for message in messages %}"
        "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
        "{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n"
        "{% if enable_thinking is defined and not enable_thinking %}<think>\n\n</think>\n\n{% endif %}"
        "{% endif %}"
    )
    (dest_dir / "chat_template.jinja").write_text(chat_template, encoding="utf-8")
    (dest_dir / "config.json").write_text(
        json.dumps({"model_type": "mock", "name": model_name, "vocab_size": len(tokens)}),
        encoding="utf-8",
    )
    return dest_dir


def write_mock_router_models_dir(dest_dir: Path, names: Sequence[str] = ("model-a", "model-b")) -> Path:
    """Scaffold a Router Mode `--models-dir` containing multiple mock model bundles."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        write_mock_tok_dir(dest_dir / name, model_name=name)
    return dest_dir


# ---------------------------------------------------------------------------
# Safe temp directory helper (prefers D:\ on Windows to avoid OS C: SSD)
# ---------------------------------------------------------------------------

def get_safe_temp_root() -> Path:
    """Choose a temp root avoiding `C:` on Windows whenever `D:` is available."""
    env_dir = os.environ.get("E2E_TEMP_DIR")
    if env_dir:
        p = Path(env_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p
    if IS_WINDOWS and Path("D:\\").exists():
        p = Path("D:\\xceed-v1\\campaign\\e2e_realworld_staging\\.tmp")
        p.mkdir(parents=True, exist_ok=True)
        return p
    p = Path(tempfile.gettempdir()) / "vx_e2e_realworld"
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------------------
# Stdlib HTTP + SSE + Raw TCP Client
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class HttpResponse:
    status: int
    reason: str
    headers: Dict[str, str]  # lower-cased header names
    body: bytes
    elapsed_s: float = 0.0

    def header(self, name: str, default: str = "") -> str:
        return self.headers.get(name.lower(), default)

    @property
    def text(self) -> str:
        return self.body.decode("utf-8", errors="replace")

    def json(self) -> Any:
        return json.loads(self.body.decode("utf-8"))


@dataclasses.dataclass
class SseEvent:
    event: Optional[str]
    data: str
    raw_bytes: bytes

    def json(self) -> Any:
        return json.loads(self.data)


@dataclasses.dataclass
class SseStreamResult:
    status: int
    reason: str
    headers: Dict[str, str]
    events: List[SseEvent]
    raw_body: bytes
    done_received: bool
    elapsed_s: float

    def header(self, name: str, default: str = "") -> str:
        return self.headers.get(name.lower(), default)

    def json_body_on_error(self) -> Optional[Any]:
        try:
            return json.loads(self.raw_body.decode("utf-8"))
        except Exception:
            return None


def parse_sse_bytes(raw: bytes) -> Tuple[List[SseEvent], bool]:
    """Parse SSE wire bytes into structured `SseEvent` entries with strict UTF-8 validation."""
    text = assert_valid_utf8_bytes(raw, context="sse_stream")
    events: List[SseEvent] = []
    done_received = False
    cur_event: Optional[str] = None
    cur_data: List[str] = []

    def flush() -> None:
        nonlocal cur_event, cur_data, done_received
        if cur_event is None and not cur_data:
            return
        payload = "\n".join(cur_data)
        if payload == "[DONE]":
            done_received = True
        else:
            ev_bytes = payload.encode("utf-8")
            events.append(SseEvent(event=cur_event, data=payload, raw_bytes=ev_bytes))
        cur_event = None
        cur_data = []

    for line in text.splitlines():
        if line == "":
            flush()
            continue
        if line.startswith(":"):
            # SSE comment / keepalive ping
            continue
        if line.startswith("event:"):
            cur_event = line[6:].strip()
        elif line.startswith("data:"):
            val = line[5:]
            if val.startswith(" "):
                val = val[1:]
            cur_data.append(val)
    flush()
    return events, done_received


class SimpleHttpClient:
    """Zero-dependency HTTP/1.1 + SSE client built on `http.client`."""

    def __init__(
        self,
        base_url: str,
        *,
        api_key: Optional[str] = None,
        timeout_s: float = 120.0,
    ) -> None:
        parsed = urllib.parse.urlparse(base_url.rstrip("/"))
        if parsed.scheme not in ("http", "https"):
            raise ValueError(f"Unsupported base_url scheme: {base_url!r}")
        self.base_url = base_url.rstrip("/")
        self.scheme = parsed.scheme
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or (443 if self.scheme == "https" else 80)
        self.base_path = parsed.path.rstrip("/")
        self.api_key = api_key
        self.timeout_s = timeout_s

    def _connect(self, timeout_s: Optional[float] = None) -> http.client.HTTPConnection:
        to = self.timeout_s if timeout_s is None else timeout_s
        if self.scheme == "https":
            return http.client.HTTPSConnection(self.host, self.port, timeout=to)
        return http.client.HTTPConnection(self.host, self.port, timeout=to)

    def _full_path(self, path: str) -> str:
        if not path.startswith("/"):
            path = "/" + path
        return self.base_path + path

    def _merge_headers(
        self,
        headers: Optional[Dict[str, str]],
        *,
        include_auth: bool = True,
        content_type: Optional[str] = None,
    ) -> Dict[str, str]:
        merged: Dict[str, str] = {}
        if content_type:
            merged["Content-Type"] = content_type
        if include_auth and self.api_key:
            merged["Authorization"] = f"Bearer {self.api_key}"
        if headers:
            merged.update(headers)
        return merged

    def request(
        self,
        method: str,
        path: str,
        *,
        json_body: Any = None,
        raw_body: Optional[bytes] = None,
        headers: Optional[Dict[str, str]] = None,
        include_auth: bool = True,
        timeout_s: Optional[float] = None,
    ) -> HttpResponse:
        body: Optional[bytes] = raw_body
        ctype: Optional[str] = None
        if json_body is not None:
            body = json.dumps(json_body, ensure_ascii=False).encode("utf-8")
            ctype = "application/json"
        req_headers = self._merge_headers(headers, include_auth=include_auth, content_type=ctype)
        t0 = time.monotonic()
        conn = self._connect(timeout_s=timeout_s)
        try:
            conn.request(method.upper(), self._full_path(path), body=body, headers=req_headers)
            resp = conn.getresponse()
            data = resp.read()
            hdrs = {k.lower(): v for k, v in resp.getheaders()}
            return HttpResponse(
                status=resp.status,
                reason=resp.reason,
                headers=hdrs,
                body=data,
                elapsed_s=time.monotonic() - t0,
            )
        finally:
            conn.close()

    def get(self, path: str, **kwargs: Any) -> HttpResponse:
        return self.request("GET", path, **kwargs)

    def post_json(self, path: str, payload: Any, **kwargs: Any) -> HttpResponse:
        return self.request("POST", path, json_body=payload, **kwargs)

    def delete(self, path: str, **kwargs: Any) -> HttpResponse:
        return self.request("DELETE", path, **kwargs)

    def options(self, path: str, **kwargs: Any) -> HttpResponse:
        return self.request("OPTIONS", path, **kwargs)

    def stream_sse(
        self,
        path: str,
        payload: Any,
        *,
        headers: Optional[Dict[str, str]] = None,
        include_auth: bool = True,
        timeout_s: Optional[float] = None,
    ) -> SseStreamResult:
        """POST JSON and consume an SSE response incrementally, checking UTF-8 frame-by-frame."""
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req_headers = self._merge_headers(
            headers,
            include_auth=include_auth,
            content_type="application/json",
        )
        req_headers.setdefault("Accept", "text/event-stream")
        t0 = time.monotonic()
        conn = self._connect(timeout_s=timeout_s)
        try:
            conn.request("POST", self._full_path(path), body=body, headers=req_headers)
            resp = conn.getresponse()
            hdrs = {k.lower(): v for k, v in resp.getheaders()}
            raw_chunks: List[bytes] = []
            if resp.status != 200:
                err_raw = resp.read()
                return SseStreamResult(
                    status=resp.status,
                    reason=resp.reason,
                    headers=hdrs,
                    events=[],
                    raw_body=err_raw,
                    done_received=False,
                    elapsed_s=time.monotonic() - t0,
                )

            # Read line-by-line so incomplete UTF-8 at SSE frame boundaries is caught immediately
            events: List[SseEvent] = []
            done_received = False
            cur_event: Optional[str] = None
            cur_data: List[str] = []

            def flush_event() -> None:
                nonlocal cur_event, cur_data, done_received
                if cur_event is None and not cur_data:
                    return
                data_str = "\n".join(cur_data)
                assert_zero_replacement_char(data_str, context=f"sse_frame:{cur_event or 'data'}")
                if data_str == "[DONE]":
                    done_received = True
                else:
                    events.append(
                        SseEvent(
                            event=cur_event,
                            data=data_str,
                            raw_bytes=data_str.encode("utf-8"),
                        )
                    )
                cur_event = None
                cur_data = []

            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                raw_chunks.append(raw_line)
                line = assert_valid_utf8_bytes(raw_line, context="sse_line").rstrip("\r\n")
                if line == "":
                    flush_event()
                    continue
                if line.startswith(":"):
                    continue
                if line.startswith("event:"):
                    cur_event = line[6:].strip()
                elif line.startswith("data:"):
                    val = line[5:]
                    if val.startswith(" "):
                        val = val[1:]
                    cur_data.append(val)
            flush_event()

            return SseStreamResult(
                status=resp.status,
                reason=resp.reason,
                headers=hdrs,
                events=events,
                raw_body=b"".join(raw_chunks),
                done_received=done_received,
                elapsed_s=time.monotonic() - t0,
            )
        finally:
            conn.close()


def raw_http_sse_and_abort(
    host: str,
    port: int,
    path: str,
    payload: Dict[str, Any],
    *,
    headers: Optional[Dict[str, str]] = None,
    min_data_lines: int = 3,
    hard_rst: bool = True,
    timeout_s: float = 30.0,
) -> Tuple[int, Dict[str, str], List[str]]:
    """Open a raw TCP socket, send an SSE POST request, read `min_data_lines`, then abort TCP."""
    body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req_hdrs = {
        "Host": f"{host}:{port}",
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Content-Length": str(len(body_bytes)),
        "Connection": "close",
    }
    if headers:
        req_hdrs.update(headers)
    head_lines = [f"POST {path} HTTP/1.1"] + [f"{k}: {v}" for k, v in req_hdrs.items()]
    raw_req = ("\r\n".join(head_lines) + "\r\n\r\n").encode("utf-8") + body_bytes

    sock = socket.create_connection((host, port), timeout=timeout_s)
    try:
        sock.settimeout(timeout_s)
        sock.sendall(raw_req)
        buf = b""
        header_end = -1
        while header_end == -1:
            chunk = sock.recv(4096)
            if not chunk:
                break
            buf += chunk
            header_end = buf.find(b"\r\n\r\n")
        if header_end == -1:
            raise AssertionError(f"Server closed connection before HTTP headers: {buf!r}")

        header_raw = buf[:header_end].decode("iso-8859-1")
        body_buf = buf[header_end + 4 :]
        lines = header_raw.split("\r\n")
        status_parts = lines[0].split(" ", 2)
        status_code = int(status_parts[1])
        resp_headers: Dict[str, str] = {}
        for hline in lines[1:]:
            if ":" in hline:
                k, v = hline.split(":", 1)
                resp_headers[k.strip().lower()] = v.strip()

        collected_data: List[str] = []
        deadline = time.monotonic() + timeout_s
        while len(collected_data) < min_data_lines and time.monotonic() < deadline:
            # Extract any `data:` lines already buffered
            while b"\n" in body_buf:
                raw_ln, body_buf = body_buf.split(b"\n", 1)
                ln = raw_ln.decode("utf-8", errors="replace").strip()
                if ln.startswith("data:"):
                    collected_data.append(ln[5:].strip())
                    if len(collected_data) >= min_data_lines:
                        break
            if len(collected_data) >= min_data_lines:
                break
            try:
                more = sock.recv(4096)
            except socket.timeout:
                break
            if not more:
                break
            body_buf += more

        if hard_rst:
            # Trigger immediate TCP RST on close (simulates abrupt client crash / network drop)
            try:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            except OSError:
                pass
        return status_code, resp_headers, collected_data
    finally:
        try:
            sock.close()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Metrics, Slots, and GPU VRAM helpers
# ---------------------------------------------------------------------------

def parse_prometheus_metrics(text: str) -> Dict[str, float]:
    """Parse Prometheus exposition format into `{metric_name: float_value}` (first/unlabeled)."""
    metrics: Dict[str, float] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        key_raw, val_raw = parts[0], parts[1]
        base_key = key_raw.split("{", 1)[0]
        try:
            val = float(val_raw)
        except ValueError:
            continue
        metrics[key_raw] = val
        metrics.setdefault(base_key, val)
    return metrics


def extract_spec_accept_length(
    metrics_text: Optional[str] = None,
    usage_obj: Optional[Dict[str, Any]] = None,
) -> Optional[float]:
    """Extract mean accepted tokens E[tau] from Prometheus `/metrics` or `usage.vx`."""
    if metrics_text:
        m = parse_prometheus_metrics(metrics_text)
        for key in (
            "axd_spec_accept_length",
            "vx_spec_accept_length",
            "vx_mean_accept_length",
        ):
            if key in m and m[key] > 0.0:
                return m[key]
        # Unified vx serve exposes decode_rows and decode_windows counters
        if "vx_decode_rows_total" in m and "vx_decode_windows_total" in m:
            if m["vx_decode_windows_total"] > 0:
                return m["vx_decode_rows_total"] / m["vx_decode_windows_total"]
    if isinstance(usage_obj, dict):
        vx = usage_obj.get("vx")
        if isinstance(vx, dict):
            comp = usage_obj.get("completion_tokens", 0)
            wins = vx.get("windows", 0)
            if isinstance(comp, (int, float)) and isinstance(wins, (int, float)) and wins > 0:
                return float(comp) / float(wins)
    return None


def get_active_slots_count(client: SimpleHttpClient) -> int:
    """Query `/slots` (and `/health` / `/metrics` fallback) for currently processing slots."""
    try:
        r = client.get("/slots", timeout_s=5.0)
        if r.status == 200:
            data = r.json()
            if isinstance(data, list):
                return sum(1 for item in data if isinstance(item, dict) and item.get("is_processing"))
    except Exception:
        pass
    try:
        r = client.get("/health", timeout_s=5.0)
        if r.status == 200:
            data = r.json()
            if isinstance(data, dict) and "active_slots" in data:
                return int(data["active_slots"])
    except Exception:
        pass
    try:
        r = client.get("/metrics", timeout_s=5.0)
        if r.status == 200:
            m = parse_prometheus_metrics(r.text)
            for k in ("axd_slots_active", "vx_requests_active"):
                if k in m:
                    return int(m[k])
    except Exception:
        pass
    return -1


def wait_for_zero_active_slots(client: SimpleHttpClient, timeout_s: float = 5.0) -> int:
    """Poll until active slots drop to 0 or timeout expires. Returns last observed count."""
    deadline = time.monotonic() + timeout_s
    last = -1
    while time.monotonic() < deadline:
        last = get_active_slots_count(client)
        if last == 0:
            return 0
        time.sleep(0.1)
    return last


def query_gpu_vram_used_mib(device_index: int = 0) -> Optional[int]:
    """Query `nvidia-smi` for current VRAM usage (MiB) on `device_index`; None if unavailable."""
    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi:
        return None
    try:
        proc = subprocess.run(
            [
                nvsmi,
                f"--id={device_index}",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode != 0:
            return None
        line = proc.stdout.strip().splitlines()[0].strip()
        return int(float(line))
    except Exception:
        return None


def is_port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def pick_free_port(host: str = "127.0.0.1") -> int:
    # Prefer ports outside Linux (32768-60999) and Windows (49152-65535) ephemeral pools
    # so outbound host connections cannot grab a freshly released test port during teardown.
    import random
    for _ in range(64):
        cand = random.randint(18000, 29999)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((host, cand))
                return cand
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def is_crash_returncode(rc: int) -> bool:
    """Return True if a subprocess exit code indicates a segfault/abort/access-violation crash."""
    if rc < 0:
        return True  # POSIX killed by signal (e.g. -11 SIGSEGV, -6 SIGABRT)
    if not IS_WINDOWS and rc >= 128:
        # Shell-style signal exit codes (134=SIGABRT, 139=SIGSEGV, 132=SIGILL, 136=SIGFPE)
        return rc in (132, 134, 135, 136, 139)
    if IS_WINDOWS:
        # NTSTATUS crash codes (0xC0000005 access violation, 0xC0000409 stack buffer, 0xC00000FD stack overflow, etc.)
        unsigned_rc = rc & 0xFFFFFFFF
        return (unsigned_rc & 0xC0000000) == 0xC0000000
    return False


# ---------------------------------------------------------------------------
# Server Lifecycle Harness (supports `vx serve`, `vx dense serve`, and fake servers)
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class ServerLaunchSpec:
    kind: str  # "unified", "dense", or "custom"
    cmd: List[str]
    host: str = "127.0.0.1"
    port: int = 0
    api_key: Optional[str] = None
    env: Optional[Dict[str, str]] = None
    cwd: Optional[str] = None
    startup_timeout_s: float = 120.0
    stop_timeout_s: float = 10.0
    port_file: Optional[Path] = None
    max_context: int = 4096
    is_mock: bool = False
    has_vision: bool = False
    has_drafter: bool = False
    model_path: Optional[str] = None
    drafter_path: Optional[str] = None
    family_hint: str = ""


class ServerProcess:
    """Manages a `vx serve` / `vx dense serve` subprocess with full log capture & clean teardown."""

    def __init__(self, spec: ServerLaunchSpec) -> None:
        self.spec = spec
        self.proc: Optional[subprocess.Popen[bytes]] = None
        self.host = spec.host
        self.port = spec.port
        self.observed_health_statuses: List[int] = []
        self._stdout_lines: Deque[str] = collections.deque(maxlen=400)
        self._stderr_lines: Deque[str] = collections.deque(maxlen=400)
        self._threads: List[threading.Thread] = []
        self._lock = threading.Lock()
        self.vram_before_mib: Optional[int] = None
        self.vram_after_stop_mib: Optional[int] = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def client(self, *, api_key: Optional[str] = None, timeout_s: float = 120.0) -> SimpleHttpClient:
        key = self.spec.api_key if api_key is None else api_key
        return SimpleHttpClient(self.base_url, api_key=key, timeout_s=timeout_s)

    def _drain_stream(self, stream: Any, dest: Deque[str]) -> None:
        try:
            for raw in iter(stream.readline, b""):
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                with self._lock:
                    dest.append(line)
        except Exception:
            pass
        finally:
            try:
                stream.close()
            except Exception:
                pass

    def dump_diagnostics(self, tail: int = 60) -> str:
        with self._lock:
            out_tail = "\n".join(list(self._stdout_lines)[-tail:])
            err_tail = "\n".join(list(self._stderr_lines)[-tail:])
        rc = self.proc.poll() if self.proc else None
        return (
            f"ServerProcess(kind={self.spec.kind}, url={self.base_url}, returncode={rc})\n"
            f"CMD: {' '.join(self.spec.cmd)}\n"
            f"--- STDOUT (last {tail} lines) ---\n{out_tail}\n"
            f"--- STDERR (last {tail} lines) ---\n{err_tail}\n"
        )

    def start(self, *, check_vram_device: Optional[int] = None) -> "ServerProcess":
        if check_vram_device is not None:
            self.vram_before_mib = query_gpu_vram_used_mib(check_vram_device)

        env = os.environ.copy()
        if self.spec.env:
            env.update(self.spec.env)

        popen_kwargs: Dict[str, Any] = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "stdin": subprocess.DEVNULL,
            "env": env,
            "cwd": self.spec.cwd,
        }
        if IS_WINDOWS:
            # Isolate console process group so CTRL_BREAK_EVENT doesn't kill pytest.
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            popen_kwargs["start_new_session"] = True

        self.proc = subprocess.Popen(self.spec.cmd, **popen_kwargs)
        assert self.proc.stdout is not None and self.proc.stderr is not None
        t_out = threading.Thread(target=self._drain_stream, args=(self.proc.stdout, self._stdout_lines), daemon=True)
        t_err = threading.Thread(target=self._drain_stream, args=(self.proc.stderr, self._stderr_lines), daemon=True)
        t_out.start()
        t_err.start()
        self._threads = [t_out, t_err]

        try:
            env_to = os.environ.get("E2E_STARTUP_TIMEOUT_S")
            timeout_s = float(env_to) if env_to else self.spec.startup_timeout_s
            self.wait_ready(timeout_s=timeout_s)
        except BaseException:
            self.stop()
            raise
        return self

    def wait_ready(self, timeout_s: float = 120.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.proc is not None and self.proc.poll() is not None:
                raise RuntimeError(
                    f"Server process exited prematurely with code {self.proc.returncode}.\n"
                    + self.dump_diagnostics()
                )
            if self.port == 0 and self.spec.port_file and self.spec.port_file.exists():
                txt = self.spec.port_file.read_text(encoding="utf-8", errors="ignore").strip()
                if txt.isdigit():
                    self.port = int(txt)
            if self.port > 0:
                try:
                    c = SimpleHttpClient(self.base_url, timeout_s=2.0)
                    r = c.get("/health", include_auth=False, timeout_s=2.0)
                    self.observed_health_statuses.append(r.status)
                    if r.status == 200:
                        try:
                            payload = r.json()
                            if isinstance(payload, dict) and payload.get("status") in ("ok", "ready", "healthy", None):
                                return
                        except Exception:
                            return
                except Exception:
                    pass
            time.sleep(0.15)
        raise TimeoutError(
            f"Server did not become healthy on {self.base_url} within {timeout_s:.1f}s.\n"
            + self.dump_diagnostics()
        )

    def send_graceful_interrupt(self) -> None:
        if self.proc is None or self.proc.poll() is not None:
            return
        if IS_WINDOWS:
            # CTRL_BREAK_EVENT cleanly targets the child's CREATE_NEW_PROCESS_GROUP without
            # signalling the pytest runner process; servers using SetConsoleCtrlHandler handle it.
            try:
                self.proc.send_signal(signal.CTRL_BREAK_EVENT)
            except Exception:
                self.proc.terminate()
        else:
            try:
                self.proc.send_signal(signal.SIGINT)
            except Exception:
                self.proc.terminate()

    def stop(self, *, check_vram_device: Optional[int] = None) -> int:
        if self.proc is None:
            return 0
        rc = self.proc.poll()
        if rc is None:
            self.send_graceful_interrupt()
            try:
                rc = self.proc.wait(timeout=self.spec.stop_timeout_s)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                try:
                    rc = self.proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    rc = self.proc.wait(timeout=5.0)
        for th in self._threads:
            th.join(timeout=1.0)
        if check_vram_device is not None:
            time.sleep(0.4)
            self.vram_after_stop_mib = query_gpu_vram_used_mib(check_vram_device)
        return int(rc)

    def __enter__(self) -> "ServerProcess":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


def build_vx_serve_spec(
    vx_bin: str,
    *,
    port: Optional[int] = None,
    host: str = "127.0.0.1",
    backend: str = "mock",
    model_path: Optional[str] = None,
    tok_dir: Optional[str] = None,
    models_dir: Optional[str] = None,
    mmproj: Optional[str] = None,
    drafter: Optional[str] = None,
    no_drafter: bool = False,
    ctx: int = 2048,
    slots: int = 8,
    api_key: Optional[str] = None,
    cors_allow_origin: Optional[str] = None,
    mode: Optional[str] = None,
    reasoning_replay: Optional[str] = None,
    extra_args: Optional[Sequence[str]] = None,
    env: Optional[Dict[str, str]] = None,
    startup_timeout_s: float = 120.0,
    stop_timeout_s: float = 10.0,
    family_hint: str = "",
) -> ServerLaunchSpec:
    chosen_port = pick_free_port(host) if port is None else port
    cmd: List[str] = [vx_bin, "serve"]
    if model_path:
        cmd.append(model_path)
    if backend == "mock":
        cmd.extend(["--backend", "mock"])
    if tok_dir:
        cmd.extend(["--tok-dir", tok_dir])
    if models_dir:
        cmd.extend(["--models-dir", models_dir])
    if mmproj:
        cmd.extend(["--mmproj", mmproj])
    if drafter:
        cmd.extend(["--drafter", drafter])
    if no_drafter:
        cmd.append("--no-drafter")
    cmd.extend(["--host", host, "--port", str(chosen_port), "--ctx", str(ctx), "--slots", str(slots)])
    if api_key:
        cmd.extend(["--api-key", api_key])
    if cors_allow_origin is not None:
        cmd.extend(["--cors-allow-origin", cors_allow_origin])
    if mode:
        cmd.extend(["--mode", mode])
    if reasoning_replay:
        cmd.extend(["--reasoning-replay", reasoning_replay])
    if extra_args:
        cmd.extend(extra_args)

    return ServerLaunchSpec(
        kind="unified",
        cmd=cmd,
        host=host,
        port=chosen_port,
        api_key=api_key,
        env=env,
        startup_timeout_s=startup_timeout_s,
        stop_timeout_s=stop_timeout_s,
        max_context=ctx,
        is_mock=(backend == "mock"),
        has_vision=bool(mmproj),
        has_drafter=(bool(drafter) and not no_drafter),
        model_path=model_path,
        drafter_path=drafter,
        family_hint=family_hint,
    )


def build_vx_dense_serve_spec(
    vx_bin: str,
    *,
    vxd_bin: Optional[str] = None,
    model_path: Optional[str] = None,
    models_dir: Optional[str] = None,
    port: Optional[int] = None,
    host: str = "127.0.0.1",
    mmproj: Optional[str] = None,
    drafter: Optional[str] = None,
    ctx: int = 4096,
    max_slots: int = 8,
    api_key: Optional[str] = None,
    cors_allow_origin: Optional[str] = None,
    model_id: Optional[str] = None,
    reasoning_replay: Optional[str] = None,
    extra_args: Optional[Sequence[str]] = None,
    env: Optional[Dict[str, str]] = None,
    startup_timeout_s: float = 180.0,
    stop_timeout_s: float = 10.0,
    family_hint: str = "",
) -> ServerLaunchSpec:
    chosen_port = pick_free_port(host) if port is None else port
    cmd: List[str] = [vxd_bin, "serve"] if vxd_bin else [vx_bin, "dense", "serve"]
    if model_path:
        cmd.extend(["--model", model_path])
    if models_dir:
        cmd.extend(["--models-dir", models_dir])
    if mmproj:
        cmd.extend(["--mmproj", mmproj])
    if drafter:
        cmd.extend(["--drafter", drafter])
    cmd.extend(["--host", host, "--port", str(chosen_port), "--ctx", str(ctx), "--max-slots", str(max_slots)])
    if api_key:
        cmd.extend(["--api-key", api_key])
    if cors_allow_origin is not None:
        cmd.extend(["--cors-allow-origin", cors_allow_origin])
    if model_id:
        cmd.extend(["--model-id", model_id])
    if reasoning_replay:
        cmd.extend(["--reasoning-replay", reasoning_replay])
    if extra_args:
        cmd.extend(extra_args)

    return ServerLaunchSpec(
        kind="dense",
        cmd=cmd,
        host=host,
        port=chosen_port,
        api_key=api_key,
        env=env,
        startup_timeout_s=startup_timeout_s,
        stop_timeout_s=stop_timeout_s,
        max_context=ctx,
        is_mock=False,
        has_vision=bool(mmproj),
        has_drafter=(bool(drafter) and drafter != "none"),
        model_path=model_path,
        drafter_path=drafter,
        family_hint=family_hint,
    )


# ---------------------------------------------------------------------------
# SDK client factories (optional; tests gracefully use SimpleHttpClient too)
# ---------------------------------------------------------------------------

def make_openai_sdk_client(base_url: str, api_key: Optional[str] = None) -> Any:
    import openai  # type: ignore

    return openai.OpenAI(
        base_url=f"{base_url.rstrip('/')}/v1",
        api_key=api_key or "sk-e2e-local",
        max_retries=0,
        timeout=90.0,
    )


def make_anthropic_sdk_client(base_url: str, api_key: Optional[str] = None) -> Any:
    import anthropic  # type: ignore

    return anthropic.Anthropic(
        base_url=base_url.rstrip("/"),
        api_key=api_key or "sk-ant-e2e-local",
        max_retries=0,
        timeout=90.0,
    )


def run_concurrent_requests(
    fn: Callable[[int], Any],
    count: int,
    *,
    max_workers: Optional[int] = None,
) -> List[Any]:
    """Run `count` callables concurrently and return results in index order."""
    workers = max_workers or count
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(fn, i) for i in range(count)]
        return [f.result() for f in futs]


# ---------------------------------------------------------------------------
# OpenAI / Anthropic stream accumulators & assertion helpers
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class OpenAIStreamSummary:
    chunks: List[Dict[str, Any]]
    content: str
    reasoning: str
    tool_calls: Dict[int, Dict[str, Any]]
    finish_reason: Optional[str]
    usage: Optional[Dict[str, Any]]
    done_received: bool
    model: Optional[str]


def collect_openai_chat_stream(sse: SseStreamResult) -> OpenAIStreamSummary:
    """Fold OpenAI `/v1/chat/completions` SSE events into structured fields with strict checks."""
    chunks: List[Dict[str, Any]] = []
    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    tool_calls: Dict[int, Dict[str, Any]] = {}
    finish_reason: Optional[str] = None
    usage: Optional[Dict[str, Any]] = None
    model: Optional[str] = None

    for idx, ev in enumerate(sse.events):
        obj = ev.json()
        assert isinstance(obj, dict), f"SSE chunk #{idx} must be a JSON object: {obj!r}"
        assert "error" not in obj, f"Unexpected inline SSE error frame: {obj!r}"
        chunks.append(obj)
        if obj.get("model"):
            model = obj["model"]
        if isinstance(obj.get("usage"), dict):
            usage = obj["usage"]
        choices = obj.get("choices")
        if not isinstance(choices, list) or not choices:
            continue
        ch0 = choices[0]
        if ch0.get("finish_reason") is not None:
            finish_reason = ch0["finish_reason"]
        delta = ch0.get("delta")
        if not isinstance(delta, dict):
            continue
        if isinstance(delta.get("content"), str):
            assert_zero_replacement_char(delta["content"], context=f"openai_delta[{idx}].content")
            content_parts.append(delta["content"])
        if isinstance(delta.get("reasoning_content"), str):
            assert_zero_replacement_char(
                delta["reasoning_content"], context=f"openai_delta[{idx}].reasoning_content"
            )
            reasoning_parts.append(delta["reasoning_content"])
        if isinstance(delta.get("tool_calls"), list):
            for tc in delta["tool_calls"]:
                t_idx = int(tc.get("index", 0))
                slot = tool_calls.setdefault(
                    t_idx,
                    {"index": t_idx, "id": "", "type": "", "name": "", "arguments": ""},
                )
                if tc.get("id"):
                    slot["id"] = tc["id"]
                if tc.get("type"):
                    slot["type"] = tc["type"]
                fn = tc.get("function")
                if isinstance(fn, dict):
                    if fn.get("name"):
                        slot["name"] += fn["name"]
                    if fn.get("arguments"):
                        slot["arguments"] += fn["arguments"]

    full_content = "".join(content_parts)
    full_reasoning = "".join(reasoning_parts)
    assert_zero_replacement_char(full_content, context="openai_concat_content")
    assert_zero_replacement_char(full_reasoning, context="openai_concat_reasoning")
    return OpenAIStreamSummary(
        chunks=chunks,
        content=full_content,
        reasoning=full_reasoning,
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        usage=usage,
        done_received=sse.done_received,
        model=model,
    )


@dataclasses.dataclass
class AnthropicStreamSummary:
    event_types: List[str]
    message_start: Optional[Dict[str, Any]]
    blocks: Dict[int, Dict[str, Any]]
    message_delta: Optional[Dict[str, Any]]
    saw_message_stop: bool
    text: str
    thinking: str
    tool_uses: List[Dict[str, Any]]
    stop_reason: Optional[str]
    stop_sequence: Optional[str]


def parse_and_validate_anthropic_stream(sse: SseStreamResult) -> AnthropicStreamSummary:
    """Validate the full Claude Code / Anthropic `/v1/messages` SSE state machine."""
    event_types: List[str] = []
    message_start: Optional[Dict[str, Any]] = None
    message_delta: Optional[Dict[str, Any]] = None
    saw_message_stop = False
    blocks: Dict[int, Dict[str, Any]] = {}
    open_blocks: set[int] = set()
    closed_blocks: set[int] = set()

    for idx, ev in enumerate(sse.events):
        obj = ev.json()
        ev_type = ev.event or obj.get("type")
        assert ev_type is not None, f"Anthropic SSE event #{idx} missing event/type: {obj!r}"
        if ev_type == "ping":
            continue
        assert obj.get("type") == ev_type, (
            f"Anthropic SSE event #{idx}: event header {ev_type!r} != body.type {obj.get('type')!r}"
        )
        event_types.append(ev_type)

        if ev_type == "message_start":
            assert message_start is None, "Duplicate message_start event"
            assert not blocks, "message_start must precede all content_block_start events"
            message_start = obj
            msg = obj.get("message")
            assert isinstance(msg, dict), f"message_start missing 'message' dict: {obj!r}"
            assert msg.get("role") == "assistant"
            assert isinstance(msg.get("usage"), dict), f"message_start missing usage: {msg!r}"
        elif ev_type == "content_block_start":
            assert message_start is not None, "content_block_start arrived before message_start"
            bidx = int(obj["index"])
            assert bidx not in blocks, f"Duplicate content_block_start for index {bidx}"
            cb = obj["content_block"]
            assert isinstance(cb, dict) and "type" in cb
            blocks[bidx] = {
                "index": bidx,
                "type": cb["type"],
                "text": cb.get("text", ""),
                "thinking": cb.get("thinking", ""),
                "signature": cb.get("signature", ""),
                "id": cb.get("id", ""),
                "name": cb.get("name", ""),
                "partial_json": "",
                "raw_start": cb,
            }
            open_blocks.add(bidx)
        elif ev_type == "content_block_delta":
            bidx = int(obj["index"])
            assert bidx in open_blocks, f"content_block_delta for non-open block index {bidx}"
            delta = obj["delta"]
            dtype = delta.get("type")
            blk = blocks[bidx]
            if dtype == "text_delta":
                assert blk["type"] == "text", f"text_delta on {blk['type']} block"
                chunk = delta.get("text", "")
                assert_zero_replacement_char(chunk, context=f"anthropic_text_delta[{idx}]")
                blk["text"] += chunk
            elif dtype == "thinking_delta":
                assert blk["type"] == "thinking", f"thinking_delta on {blk['type']} block"
                chunk = delta.get("thinking", "")
                assert_zero_replacement_char(chunk, context=f"anthropic_thinking_delta[{idx}]")
                blk["thinking"] += chunk
            elif dtype == "signature_delta":
                assert blk["type"] == "thinking", f"signature_delta on {blk['type']} block"
                blk["signature"] += delta.get("signature", "")
            elif dtype == "input_json_delta":
                assert blk["type"] == "tool_use", f"input_json_delta on {blk['type']} block"
                blk["partial_json"] += delta.get("partial_json", "")
            else:
                raise AssertionError(f"Unknown Anthropic content_block_delta type: {dtype!r}")
        elif ev_type == "content_block_stop":
            bidx = int(obj["index"])
            assert bidx in open_blocks, f"content_block_stop for non-open block index {bidx}"
            open_blocks.remove(bidx)
            closed_blocks.add(bidx)
        elif ev_type == "message_delta":
            assert message_start is not None, "message_delta before message_start"
            assert not open_blocks, f"Blocks still open at message_delta: {open_blocks}"
            message_delta = obj
        elif ev_type == "message_stop":
            assert message_start is not None, "message_stop before message_start"
            assert not open_blocks, f"Blocks still open at message_stop: {open_blocks}"
            saw_message_stop = True
        elif ev_type == "error":
            raise AssertionError(f"Unexpected Anthropic SSE error event: {obj!r}")

    assert message_start is not None, f"Missing message_start in Anthropic SSE: {event_types}"
    assert message_delta is not None, f"Missing message_delta in Anthropic SSE: {event_types}"
    assert saw_message_stop, f"Missing message_stop in Anthropic SSE: {event_types}"
    assert not open_blocks, f"Unclosed content blocks at end of stream: {open_blocks}"
    assert event_types[0] == "message_start", f"First event was {event_types[0]!r}, expected 'message_start'"
    assert event_types[-1] == "message_stop", f"Last event was {event_types[-1]!r}, expected 'message_stop'"

    ordered = [blocks[i] for i in sorted(blocks)]
    text = "".join(b["text"] for b in ordered if b["type"] == "text")
    thinking = "".join(b["thinking"] for b in ordered if b["type"] == "thinking")
    tool_uses: List[Dict[str, Any]] = []
    for b in ordered:
        if b["type"] == "tool_use":
            parsed_input = json.loads(b["partial_json"]) if b["partial_json"].strip() else {}
            tool_uses.append(
                {"id": b["id"], "name": b["name"], "input": parsed_input, "raw_json": b["partial_json"]}
            )

    delta_obj = message_delta.get("delta", {}) if isinstance(message_delta, dict) else {}
    return AnthropicStreamSummary(
        event_types=event_types,
        message_start=message_start,
        blocks=blocks,
        message_delta=message_delta,
        saw_message_stop=saw_message_stop,
        text=text,
        thinking=thinking,
        tool_uses=tool_uses,
        stop_reason=delta_obj.get("stop_reason"),
        stop_sequence=delta_obj.get("stop_sequence"),
    )


def get_primary_model_id(client: SimpleHttpClient) -> str:
    """Return the first advertised model ID from `GET /v1/models`."""
    r = client.get("/v1/models")
    assert r.status == 200, f"GET /v1/models returned {r.status}: {r.text}"
    body = r.json()
    data = body.get("data", [])
    assert isinstance(data, list) and len(data) >= 1, f"Empty /v1/models list: {body!r}"
    return str(data[0]["id"])
