# SPDX-License-Identifier: MIT
"""Self-contained harness verification using an in-process / subprocess fake HTTP server.

Exercises ALL core utilities in `helpers.py` with ZERO external binaries or GPU required:
  - Programmatic PNG & JPEG generation (structure, CRC, zlib payload, JFIF/SOF0/SOS/EOI)
  - Corrupt GGUF/FITQ & valid GPT-2 byte-level BPE mock tokenizer generator
  - Built-in JSON Schema validator & UTF-8 replacement-char assertions
  - `ServerProcess` subprocess lifecycle: startup `/health` `503 -> 200`, graceful interrupt, port release
  - `SimpleHttpClient` OpenAI SSE (`include_usage`, Korean/CJK/emoji, `charset=utf-8`, `X-Accel-Buffering: no`)
  - Anthropic `/v1/messages` SSE state machine validation (`message_start` -> `content_block_*` -> `message_stop`)
  - Raw TCP mid-stream abort (`raw_http_sse_and_abort`) + slot drain (`wait_for_zero_active_slots`)
  - Prometheus metrics parsing + `extract_spec_accept_length`
"""

from __future__ import annotations

import json
import shutil
import struct
import sys
import tempfile
import textwrap
import time
import zlib
from pathlib import Path
from typing import Optional

import helpers

try:
    import pytest
except ImportError:  # Allow standalone execution via `verify_staging.py` without pytest installed
    class _DummyMark:
        def __getattr__(self, _name: str):
            return lambda fn: fn

    class _DummyPytest:
        mark = _DummyMark()

    pytest = _DummyPytest()  # type: ignore[assignment]


FAKE_SERVER_SCRIPT = textwrap.dedent(
    """
    import http.server
    import json
    import signal
    import socketserver
    import sys
    import threading
    import time

    port = int(sys.argv[1])
    api_key = sys.argv[2] if len(sys.argv) > 2 else ""

    state = {
        "health_calls": 0,
        "active_slots": 0,
        "lock": threading.Lock(),
    }

    class FakeHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def _send_json(self, status, obj, extra_headers=None):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def _check_auth(self):
            if not api_key:
                return True
            auth = self.headers.get("Authorization", "")
            xkey = self.headers.get("x-api-key", "")
            return auth == f"Bearer {api_key}" or xkey == api_key

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, x-api-key")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            if self.path == "/health":
                with state["lock"]:
                    state["health_calls"] += 1
                    n = state["health_calls"]
                    active = state["active_slots"]
                if n == 1:
                    self._send_json(503, {"status": "loading"})
                    return
                self._send_json(200, {"status": "ok", "active_slots": active, "max_context": 2048})
                return

            if not self._check_auth():
                self._send_json(401, {"error": {"message": "unauthorized", "type": "authentication_error"}})
                return

            if self.path == "/v1/models":
                self._send_json(200, {"object": "list", "data": [{"id": "fake-vx-1.0", "object": "model"}]})
                return
            if self.path == "/slots":
                with state["lock"]:
                    active = state["active_slots"]
                self._send_json(200, [{"id": 0, "is_processing": active > 0}])
                return
            if self.path == "/metrics":
                with state["lock"]:
                    active = state["active_slots"]
                body = (
                    "# TYPE axd_slots_active gauge\\n"
                    f"axd_slots_active {active}\\n"
                    "# TYPE axd_spec_accept_length gauge\\n"
                    "axd_spec_accept_length 4.25\\n"
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self._send_json(404, {"error": {"message": "not found", "type": "invalid_request_error"}})

        def do_POST(self):
            if not self._check_auth():
                self._send_json(401, {"error": {"message": "unauthorized", "type": "authentication_error"}})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length)
            body = json.loads(raw_body.decode("utf-8"))

            if self.path == "/v1/chat/completions":
                prompt_text = json.dumps(body.get("messages", []), ensure_ascii=False)
                if len(prompt_text) > 8000:
                    self._send_json(400, {"error": {"message": "prompt exceeds context", "type": "invalid_request_error"}})
                    return
                if not body.get("stream"):
                    self._send_json(
                        200,
                        {
                            "id": "chatcmpl-fake-1",
                            "object": "chat.completion",
                            "model": "fake-vx-1.0",
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {"role": "assistant", "content": "한글 OK 🚀"},
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {
                                "prompt_tokens": 12,
                                "completion_tokens": 4,
                                "total_tokens": 16,
                                "prompt_tokens_details": {"cached_tokens": 6},
                            },
                        },
                    )
                    return

                with state["lock"]:
                    state["active_slots"] += 1
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("X-Accel-Buffering", "no")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    is_long = int(body.get("max_tokens", 16)) >= 256
                    pieces = [f"tok-{i} " for i in range(40)] if is_long else ["한글 ", "스트리밍 ", "검증 🚀✨"]
                    for piece in pieces:
                        chunk = {
                            "id": "chatcmpl-fake-stream",
                            "object": "chat.completion.chunk",
                            "model": "fake-vx-1.0",
                            "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                        }
                        self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\\n\\n".encode("utf-8"))
                        self.wfile.flush()
                        if is_long:
                            time.sleep(0.05)
                    fin = {
                        "id": "chatcmpl-fake-stream",
                        "object": "chat.completion.chunk",
                        "model": "fake-vx-1.0",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                    self.wfile.write(f"data: {json.dumps(fin)}\\n\\n".encode("utf-8"))
                    if (body.get("stream_options") or {}).get("include_usage"):
                        u_chunk = {
                            "id": "chatcmpl-fake-stream",
                            "object": "chat.completion.chunk",
                            "model": "fake-vx-1.0",
                            "choices": [],
                            "usage": {
                                "prompt_tokens": 18,
                                "completion_tokens": 6,
                                "total_tokens": 24,
                                "prompt_tokens_details": {"cached_tokens": 10},
                            },
                        }
                        self.wfile.write(f"data: {json.dumps(u_chunk)}\\n\\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\\n\\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    with state["lock"]:
                        state["active_slots"] = max(0, state["active_slots"] - 1)
                return

            if self.path == "/v1/messages":
                if not body.get("stream"):
                    self._send_json(
                        200,
                        {
                            "id": "msg_fake_1",
                            "type": "message",
                            "role": "assistant",
                            "model": "fake-vx-1.0",
                            "content": [{"type": "text", "text": "Hello Claude Code"}],
                            "stop_reason": "end_turn",
                            "stop_sequence": None,
                            "usage": {"input_tokens": 21, "output_tokens": 5, "cache_read_input_tokens": 12},
                        },
                    )
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Connection", "close")
                self.end_headers()
                frames = [
                    ("message_start", {
                        "type": "message_start",
                        "message": {
                            "id": "msg_fake_stream",
                            "type": "message",
                            "role": "assistant",
                            "model": "fake-vx-1.0",
                            "content": [],
                            "usage": {"input_tokens": 25, "output_tokens": 0, "cache_read_input_tokens": 14},
                        },
                    }),
                    ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
                    ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Plan..."}}),
                    ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                    ("content_block_start", {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}}),
                    ("content_block_delta", {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "안녕 🚀"}}),
                    ("content_block_stop", {"type": "content_block_stop", "index": 1}),
                    ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "stop_sequence", "stop_sequence": "END"}, "usage": {"input_tokens": 25, "output_tokens": 7}}),
                    ("message_stop", {"type": "message_stop"}),
                ]
                for ev_name, payload in frames:
                    line = f"event: {ev_name}\\ndata: {json.dumps(payload, ensure_ascii=False)}\\n\\n"
                    self.wfile.write(line.encode("utf-8"))
                self.wfile.flush()
                return

            self._send_json(404, {"error": {"message": "unknown path"}})

    class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    srv = Server(("127.0.0.1", port), FakeHandler)

    def _stop_handler(_signum, _frame):
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _stop_handler)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _stop_handler)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _stop_handler)

    try:
        srv.serve_forever(poll_interval=0.1)
    finally:
        srv.server_close()
    """
).strip()


@pytest.mark.selfcheck
def test_selfcheck_programmatic_fixtures_and_validators() -> None:
    # 1) Programmatic PNG validity (magic + IHDR + IDAT zlib decompress + CRC)
    png = helpers.make_minimal_png_bytes(width=4, height=3, rgb=(10, 200, 50))
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    ihdr_len = struct.unpack(">I", png[8:12])[0]
    assert ihdr_len == 13 and png[12:16] == b"IHDR"
    w, h = struct.unpack(">II", png[16:24])
    assert (w, h) == (4, 3)
    idat_off = 8 + 12 + ihdr_len
    idat_len = struct.unpack(">I", png[idat_off : idat_off + 4])[0]
    assert png[idat_off + 4 : idat_off + 8] == b"IDAT"
    raw_scanlines = zlib.decompress(png[idat_off + 8 : idat_off + 8 + idat_len])
    assert len(raw_scanlines) == 3 * (1 + 4 * 3)

    # 2) Programmatic JPEG validity (SOI + APP0 JFIF + DQT + SOF0 + DHT + SOS + EOI)
    jpg = helpers.make_minimal_jpeg_bytes()
    assert jpg.startswith(b"\xff\xd8\xff\xe0")
    assert b"JFIF\x00" in jpg[:20]
    assert b"\xff\xc0" in jpg and b"\xff\xda" in jpg
    assert jpg.endswith(b"\xff\xd9")

    # 3) UTF-8 replacement-char detection
    helpers.assert_zero_replacement_char("한글 스트리밍 검증 🚀✨")
    try:
        helpers.assert_zero_replacement_char("broken \ufffd char")
    except AssertionError:
        pass
    else:
        raise AssertionError("assert_zero_replacement_char failed to catch U+FFFD")

    # 4) Built-in JSON Schema validator
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "count": {"type": "integer", "minimum": 1}},
        "required": ["name", "count"],
        "additionalProperties": False,
    }
    helpers.validate_json_schema({"name": "vx", "count": 4}, schema)
    try:
        helpers.validate_json_schema({"name": "vx", "count": "bad"}, schema)
    except AssertionError:
        pass
    else:
        raise AssertionError("validate_json_schema failed to reject invalid type")

    # 5) Corrupt GGUF/FITQ & valid mock tokenizer directory
    work = helpers.get_safe_temp_root() / f"selfcheck_fixtures_{int(time.time() * 1000)}"
    try:
        corrupt = helpers.write_corrupt_fixtures(work / "corrupt")
        assert corrupt["corrupt_lfs_pointer.gguf"].read_text(encoding="utf-8").startswith("version https://git-lfs")
        assert len(corrupt["truncated_header.gguf"].read_bytes()) == 12
        assert corrupt["bad_magic.fitq"].read_bytes().startswith(b"BAD!")
        assert len(corrupt["zero_byte.gguf"].read_bytes()) == 0

        tok_dir = helpers.write_mock_tok_dir(work / "tok")
        vocab = json.loads((tok_dir / "vocab.json").read_text(encoding="utf-8"))
        types = json.loads((tok_dir / "token_type.json").read_text(encoding="utf-8"))
        assert len(vocab) == len(types) == 263
        assert set(vocab.values()) == set(range(263))
    finally:
        shutil.rmtree(work, ignore_errors=True)


@pytest.mark.selfcheck
def test_selfcheck_fake_server_lifecycle_sse_and_abort() -> None:
    work = helpers.get_safe_temp_root() / f"selfcheck_srv_{int(time.time() * 1000)}"
    work.mkdir(parents=True, exist_ok=True)
    srv_script = work / "fake_server.py"
    srv_script.write_text(FAKE_SERVER_SCRIPT, encoding="utf-8")
    port = helpers.pick_free_port()
    secret = "selfcheck-key-123"

    spec = helpers.ServerLaunchSpec(
        kind="custom",
        cmd=[sys.executable, str(srv_script), str(port), secret],
        host="127.0.0.1",
        port=port,
        api_key=secret,
        startup_timeout_s=15.0,
        stop_timeout_s=5.0,
    )
    proc = helpers.ServerProcess(spec)
    try:
        proc.start()
        assert 503 in proc.observed_health_statuses and 200 in proc.observed_health_statuses
        client = proc.client()

        # OpenAI SSE stream + include_usage + Korean/emoji + proxy headers
        sse = client.stream_sse(
            "/v1/chat/completions",
            {
                "model": "fake-vx-1.0",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        assert sse.status == 200
        assert "charset=utf-8" in sse.header("content-type").lower()
        assert sse.header("x-accel-buffering").lower() == "no"
        oa = helpers.collect_openai_chat_stream(sse)
        assert oa.done_received and oa.content == "한글 스트리밍 검증 🚀✨"
        assert oa.usage is not None and oa.usage["prompt_tokens"] == 18

        # Over-context HTTP 400
        r_ov = client.post_json(
            "/v1/chat/completions",
            {"model": "fake-vx-1.0", "messages": [{"role": "user", "content": "x" * 9000}], "stream": False},
        )
        assert r_ov.status == 400

        # Anthropic SSE state machine
        sse_ant = client.stream_sse(
            "/v1/messages",
            {"model": "fake-vx-1.0", "max_tokens": 32, "messages": [{"role": "user", "content": "hi"}], "stream": True},
        )
        assert sse_ant.status == 200
        ant = helpers.parse_and_validate_anthropic_stream(sse_ant)
        assert ant.saw_message_stop
        assert ant.message_start is not None and ant.message_start["message"]["usage"]["input_tokens"] == 25
        assert ant.thinking == "Plan..." and ant.text == "안녕 🚀"
        assert ant.stop_reason == "stop_sequence" and ant.stop_sequence == "END"

        # Prometheus metrics parsing
        m_resp = client.get("/metrics")
        assert m_resp.status == 200
        etau = helpers.extract_spec_accept_length(m_resp.text)
        assert etau == 4.25

        # Raw TCP mid-stream abort + slot recovery
        st, _, partial = helpers.raw_http_sse_and_abort(
            proc.host,
            proc.port,
            "/v1/chat/completions",
            {"model": "fake-vx-1.0", "messages": [{"role": "user", "content": "long"}], "max_tokens": 512, "stream": True},
            headers={"Authorization": f"Bearer {secret}"},
            min_data_lines=2,
            hard_rst=True,
        )
        assert st == 200 and len(partial) >= 2
        assert helpers.wait_for_zero_active_slots(client, timeout_s=4.0) == 0

        # Graceful teardown frees port
        proc.stop()
        deadline = time.monotonic() + 3.0
        while not helpers.is_port_free(proc.host, port) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert helpers.is_port_free(proc.host, port), f"Fake server left port {port} bound"
    finally:
        proc.stop()
        shutil.rmtree(work, ignore_errors=True)
