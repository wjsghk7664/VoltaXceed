# SPDX-License-Identifier: MIT
"""Pytest configuration, capability markers, and dual-server fixtures for CUDAXceed E2E tests.

Lanes:
  - Lane A (CPU Mock CI): `E2E_LANE=mock` (or `--lane mock`) — runs `vx serve --backend mock`
    with zero GPU required.
  - Lane B (Linux V100 Live GPU): `E2E_LANE=live_linux` — runs real MoE (`vx serve`) and/or
    Dense (`vx dense serve`) GPU models, optional DFlash2/MTP/DFly2.1 drafters, optional mmproj.
  - Lane C (Windows RTX 3060 Live GPU): `E2E_LANE=live_windows` — same plus Windows WDDM,
    D:\\ Unicode path, and CTRL_BREAK/CTRL_C lifecycle checks.

You can also point the suite at an already-running server via `E2E_BASE_URL=http://127.0.0.1:8080`
(useful for rapid local iteration).
"""

from __future__ import annotations

import dataclasses
import os
import shutil
from pathlib import Path
from typing import Dict, Generator, List, Optional

import pytest

import helpers


@dataclasses.dataclass(frozen=True)
class E2EConfig:
    lane: str
    vx_bin: Optional[str]
    vxd_bin: Optional[str]
    base_url: Optional[str]
    api_key: Optional[str]
    moe_model: Optional[str]
    dense_model: Optional[str]
    hy4_model: Optional[str]
    ds41_model: Optional[str]
    dflash_path: Optional[str]
    mtp_path: Optional[str]
    mmproj_path: Optional[str]
    tok_dir: Optional[str]
    router_models_dir: Optional[str]
    dense_router_models_dir: Optional[str]
    ctx: int
    slots: int
    cuda_visible_devices: Optional[str]
    gpu_device_index: int
    server_modes: List[str]
    sparkdash_dir: Optional[str]


def _resolve_vx_bin(cli_val: Optional[str]) -> Optional[str]:
    candidates: List[Optional[str]] = [
        cli_val,
        os.environ.get("VX_BIN"),
        os.environ.get("E2E_VX_BIN"),
        shutil.which("vx.exe" if helpers.IS_WINDOWS else "vx"),
    ]
    for cand in candidates:
        if cand and Path(cand).is_file():
            return str(Path(cand).resolve())
    return cli_val or os.environ.get("VX_BIN") or os.environ.get("E2E_VX_BIN")


def pytest_addoption(parser: pytest.Parser) -> None:
    grp = parser.getgroup("cudaxceed-e2e")
    grp.addoption(
        "--lane",
        action="store",
        default=os.environ.get("E2E_LANE", "mock"),
        choices=("mock", "live_linux", "live_windows", "live"),
        help="Execution lane: mock | live_linux | live_windows | live (default: E2E_LANE or mock)",
    )
    grp.addoption("--vx-bin", action="store", default=None, help="Path to unified `vx` binary")
    grp.addoption("--vxd-bin", action="store", default=os.environ.get("VXD_BIN"), help="Optional standalone dense binary")
    grp.addoption("--base-url", action="store", default=os.environ.get("E2E_BASE_URL"), help="Attach to running server URL")
    grp.addoption("--api-key", action="store", default=os.environ.get("E2E_API_KEY"), help="Optional API key")
    grp.addoption("--ctx", action="store", type=int, default=int(os.environ.get("E2E_CTX", "2048")), help="Context length")
    grp.addoption("--slots", action="store", type=int, default=int(os.environ.get("E2E_SLOTS", "8")), help="Max slots")


def _build_e2e_config(config: pytest.Config) -> E2EConfig:
    lane = str(config.getoption("--lane"))
    vx_bin = _resolve_vx_bin(config.getoption("--vx-bin"))
    vxd_bin = config.getoption("--vxd-bin")
    base_url = config.getoption("--base-url")
    api_key = config.getoption("--api-key")
    moe_model = os.environ.get("E2E_MOE_MODEL") or os.environ.get("E2E_MODEL")
    dense_model = os.environ.get("E2E_DENSE_MODEL")
    hy4_model = os.environ.get("E2E_HY4_MODEL")
    ds41_model = os.environ.get("E2E_DS41_MODEL")
    dflash_path = os.environ.get("E2E_DFLASH_PATH")
    mtp_path = os.environ.get("E2E_MTP_PATH")
    mmproj_path = os.environ.get("E2E_MMPROJ")
    tok_dir = os.environ.get("E2E_TOK_DIR")
    router_models_dir = os.environ.get("E2E_ROUTER_MODELS_DIR")
    dense_router_models_dir = os.environ.get("E2E_DENSE_ROUTER_MODELS_DIR")
    ctx = int(config.getoption("--ctx"))
    slots = int(config.getoption("--slots"))
    cvd = os.environ.get("E2E_CUDA_VISIBLE_DEVICES") or os.environ.get("CUDA_VISIBLE_DEVICES")
    gpu_idx = int(os.environ.get("E2E_GPU_INDEX", "0"))
    sparkdash_dir = os.environ.get("E2E_SPARKDASH_DIR")

    raw_modes = os.environ.get("E2E_SERVER_MODES", "").strip()
    if raw_modes:
        server_modes = [m.strip() for m in raw_modes.split(",") if m.strip()]
    elif base_url:
        server_modes = ["external"]
    elif lane == "mock":
        server_modes = ["unified"]
    else:
        modes: List[str] = []
        if moe_model or ds41_model or hy4_model:
            modes.append("unified")
        if dense_model:
            modes.append("dense")
        if not modes:
            modes.append("unified")
        server_modes = modes

    return E2EConfig(
        lane=lane,
        vx_bin=vx_bin,
        vxd_bin=vxd_bin,
        base_url=base_url,
        api_key=api_key,
        moe_model=moe_model,
        dense_model=dense_model,
        hy4_model=hy4_model,
        ds41_model=ds41_model,
        dflash_path=dflash_path,
        mtp_path=mtp_path,
        mmproj_path=mmproj_path,
        tok_dir=tok_dir,
        router_models_dir=router_models_dir,
        dense_router_models_dir=dense_router_models_dir,
        ctx=ctx,
        slots=slots,
        cuda_visible_devices=cvd,
        gpu_device_index=gpu_idx,
        server_modes=server_modes,
        sparkdash_dir=sparkdash_dir,
    )


def pytest_configure(config: pytest.Config) -> None:
    config._e2e_cfg = _build_e2e_config(config)  # type: ignore[attr-defined]


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    if "server_mode" in metafunc.fixturenames:
        cfg: E2EConfig = metafunc.config._e2e_cfg  # type: ignore[attr-defined]
        metafunc.parametrize("server_mode", cfg.server_modes, scope="session")


def pytest_collection_modifyitems(config: pytest.Config, items: List[pytest.Item]) -> None:
    cfg: E2EConfig = config._e2e_cfg  # type: ignore[attr-defined]
    is_live = cfg.lane in ("live", "live_linux", "live_windows")
    has_spec = bool(cfg.dflash_path or cfg.mtp_path or cfg.hy4_model)
    has_vision = bool(cfg.mmproj_path)

    for item in items:
        if item.get_closest_marker("selfcheck"):
            continue
        if item.get_closest_marker("windows") and not helpers.IS_WINDOWS:
            item.add_marker(pytest.mark.skip(reason="Windows-only test"))
        if item.get_closest_marker("live_gpu") and not is_live:
            item.add_marker(pytest.mark.skip(reason="Requires live GPU lane (--lane live_linux|live_windows)"))
        if item.get_closest_marker("spec_decode") and (not is_live or not has_spec):
            item.add_marker(
                pytest.mark.skip(
                    reason="Requires live GPU lane + E2E_DFLASH_PATH / E2E_MTP_PATH / E2E_HY4_MODEL"
                )
            )
        if item.get_closest_marker("vision") and (not is_live or not has_vision):
            item.add_marker(
                pytest.mark.skip(reason="Requires live GPU lane + E2E_MMPROJ vision projector")
            )


@pytest.fixture(scope="session")
def e2e_cfg(request: pytest.FixtureRequest) -> E2EConfig:
    return request.config._e2e_cfg  # type: ignore[attr-defined]


@pytest.fixture(scope="session")
def safe_tmp_root() -> Path:
    return helpers.get_safe_temp_root()


@pytest.fixture(scope="session")
def vx_bin(e2e_cfg: E2EConfig) -> str:
    if not e2e_cfg.vx_bin or not Path(e2e_cfg.vx_bin).is_file():
        pytest.fail(
            f"CUDAXceed `vx` binary not found (VX_BIN={e2e_cfg.vx_bin!r}). "
            "Pass --vx-bin <path> or set VX_BIN."
        )
    return e2e_cfg.vx_bin


@pytest.fixture(scope="session")
def mock_tok_dir(e2e_cfg: E2EConfig, safe_tmp_root: Path) -> Path:
    if e2e_cfg.tok_dir:
        p = Path(e2e_cfg.tok_dir)
        assert p.is_dir(), f"E2E_TOK_DIR does not exist: {p}"
        return p
    return helpers.write_mock_tok_dir(safe_tmp_root / "builtin_mock_tok")


@dataclasses.dataclass
class ActiveServer:
    mode: str  # "unified", "dense", or "external"
    base_url: str
    api_key: Optional[str]
    max_context: int
    is_mock: bool
    has_vision: bool
    has_drafter: bool
    model_id: str
    family_hint: str
    model_path: Optional[str] = None
    process: Optional[helpers.ServerProcess] = None

    @property
    def host(self) -> str:
        from urllib.parse import urlparse

        return urlparse(self.base_url).hostname or "127.0.0.1"

    @property
    def port(self) -> int:
        from urllib.parse import urlparse

        p = urlparse(self.base_url)
        return p.port or (443 if p.scheme == "https" else 80)

    def client(self, *, api_key: Optional[str] = None, timeout_s: float = 120.0) -> helpers.SimpleHttpClient:
        key = self.api_key if api_key is None else api_key
        return helpers.SimpleHttpClient(self.base_url, api_key=key, timeout_s=timeout_s)

    def dump_diagnostics(self) -> str:
        if self.process is not None:
            return self.process.dump_diagnostics()
        return f"ExternalServer(url={self.base_url}, model_id={self.model_id})"


def _is_moe_dflash_dir(path_str: str) -> bool:
    p = Path(path_str)
    return p.is_dir() and (p / "config.json").is_file()


def _is_hy4_dfly_path(path_str: str) -> bool:
    p = Path(path_str)
    low = p.name.lower()
    return p.is_file() and ("dfly" in low or "hy4" in low)


def select_drafter_for_model(
    cfg: E2EConfig,
    *,
    mode: str,
    model_path: Optional[str],
) -> Optional[str]:
    """Pair a configured drafter strictly with a compatible target model/format."""
    if mode == "dense" or (model_path and cfg.dense_model and model_path == cfg.dense_model):
        if (
            cfg.dflash_path
            and not _is_moe_dflash_dir(cfg.dflash_path)
            and not _is_hy4_dfly_path(cfg.dflash_path)
            and not cfg.dflash_path.lower().endswith(".vxd")
        ):
            return cfg.dflash_path
        return None
    if model_path and cfg.hy4_model and model_path == cfg.hy4_model:
        if cfg.dflash_path and _is_hy4_dfly_path(cfg.dflash_path):
            return cfg.dflash_path
        return None
    if model_path and cfg.ds41_model and model_path == cfg.ds41_model:
        return cfg.mtp_path
    # MoE unified target: accept MoE DFlash2 directory (config.json) or Native MTP (.vxd/.gguf);
    # never pass a Dense .gguf DFlash file alongside a dual dense+MoE configuration.
    if cfg.dflash_path and _is_moe_dflash_dir(cfg.dflash_path):
        return cfg.dflash_path
    if cfg.mtp_path:
        return cfg.mtp_path
    if cfg.dflash_path and not cfg.dense_model and not _is_hy4_dfly_path(cfg.dflash_path):
        return cfg.dflash_path
    return None


def _server_env(cfg: E2EConfig) -> Dict[str, str]:
    env: Dict[str, str] = {}
    if cfg.cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = cfg.cuda_visible_devices
    if helpers.IS_WINDOWS:
        tmp = str(helpers.get_safe_temp_root())
        env.setdefault("TMP", tmp)
        env.setdefault("TEMP", tmp)
    return env


def _server_scope(fixture_name: str, config: pytest.Config) -> str:
    """Use session scope for lightweight CPU mock; module scope on live GPU so exclusive GPU tests never collide in VRAM."""
    lane = str(config.getoption("--lane"))
    return "session" if lane == "mock" else "module"


@pytest.fixture(scope=_server_scope)
def server(
    server_mode: str,
    e2e_cfg: E2EConfig,
    mock_tok_dir: Path,
) -> Generator[ActiveServer, None, None]:
    """Primary session-scoped server parametrized across configured `server_modes`."""
    if server_mode == "external" or e2e_cfg.base_url:
        assert e2e_cfg.base_url
        client = helpers.SimpleHttpClient(e2e_cfg.base_url, api_key=e2e_cfg.api_key)
        r = client.get("/health", include_auth=False, timeout_s=5.0)
        assert r.status == 200, f"External server unhealthy ({r.status}): {r.text}"
        health = r.json() if r.body else {}
        model_id = helpers.get_primary_model_id(client)
        yield ActiveServer(
            mode="external",
            base_url=e2e_cfg.base_url.rstrip("/"),
            api_key=e2e_cfg.api_key,
            max_context=int(health.get("max_context", e2e_cfg.ctx)),
            is_mock=(e2e_cfg.lane == "mock"),
            has_vision=bool(health.get("vision", False)),
            has_drafter=bool(health.get("dflash", False)),
            model_id=model_id,
            family_hint=str(health.get("family", "")),
            process=None,
        )
        return

    if not e2e_cfg.vx_bin or not Path(e2e_cfg.vx_bin).is_file():
        pytest.fail(f"VX_BIN not found: {e2e_cfg.vx_bin!r}")

    env = _server_env(e2e_cfg)
    check_gpu = None if e2e_cfg.lane == "mock" else e2e_cfg.gpu_device_index

    active_model_path: Optional[str] = None
    if server_mode == "dense":
        assert e2e_cfg.dense_model, "dense mode requires E2E_DENSE_MODEL"
        active_model_path = e2e_cfg.dense_model
        spec = helpers.build_vx_dense_serve_spec(
            e2e_cfg.vx_bin,
            vxd_bin=e2e_cfg.vxd_bin,
            model_path=active_model_path,
            drafter=select_drafter_for_model(e2e_cfg, mode="dense", model_path=active_model_path),
            ctx=e2e_cfg.ctx,
            max_slots=e2e_cfg.slots,
            api_key=e2e_cfg.api_key,
            cors_allow_origin="*",
            env=env,
        )
    else:
        if e2e_cfg.lane == "mock":
            spec = helpers.build_vx_serve_spec(
                e2e_cfg.vx_bin,
                backend="mock",
                tok_dir=str(mock_tok_dir),
                ctx=e2e_cfg.ctx,
                slots=e2e_cfg.slots,
                api_key=e2e_cfg.api_key,
                cors_allow_origin="*",
                extra_args=["--mock-window-ms", "2"],
                env=env,
            )
        else:
            active_model_path = e2e_cfg.moe_model or e2e_cfg.ds41_model or e2e_cfg.hy4_model or e2e_cfg.dense_model
            assert active_model_path, (
                "live unified mode requires E2E_MOE_MODEL, E2E_DS41_MODEL, E2E_HY4_MODEL, "
                "E2E_MODEL, or E2E_DENSE_MODEL"
            )
            drafter = select_drafter_for_model(e2e_cfg, mode="unified", model_path=active_model_path)
            spec = helpers.build_vx_serve_spec(
                e2e_cfg.vx_bin,
                backend="gpu",
                model_path=active_model_path,
                drafter=drafter,
                ctx=e2e_cfg.ctx,
                slots=e2e_cfg.slots,
                api_key=e2e_cfg.api_key,
                cors_allow_origin="*",
                env=env,
            )

    proc = helpers.ServerProcess(spec)
    proc.start(check_vram_device=check_gpu)
    try:
        client = proc.client()
        model_id = helpers.get_primary_model_id(client)
        yield ActiveServer(
            mode=server_mode,
            base_url=proc.base_url,
            api_key=spec.api_key,
            max_context=spec.max_context,
            is_mock=spec.is_mock,
            has_vision=spec.has_vision,
            has_drafter=spec.has_drafter,
            model_id=model_id,
            family_hint=spec.family_hint,
            model_path=active_model_path,
            process=proc,
        )
    finally:
        proc.stop(check_vram_device=check_gpu)


@pytest.fixture(scope="function")
def vision_server(e2e_cfg: E2EConfig) -> Generator[ActiveServer, None, None]:
    """Dedicated live server started WITH `--mmproj` for multimodal vision tests."""
    if not e2e_cfg.mmproj_path:
        pytest.skip("E2E_MMPROJ not configured")
    if not e2e_cfg.vx_bin or not Path(e2e_cfg.vx_bin).is_file():
        pytest.fail(f"VX_BIN not found: {e2e_cfg.vx_bin!r}")

    env = _server_env(e2e_cfg)
    if e2e_cfg.dense_model:
        vision_model_path = e2e_cfg.dense_model
        spec = helpers.build_vx_dense_serve_spec(
            e2e_cfg.vx_bin,
            vxd_bin=e2e_cfg.vxd_bin,
            model_path=vision_model_path,
            mmproj=e2e_cfg.mmproj_path,
            drafter=select_drafter_for_model(e2e_cfg, mode="dense", model_path=vision_model_path),
            ctx=max(e2e_cfg.ctx, 4096),
            max_slots=min(e2e_cfg.slots, 4),
            api_key=e2e_cfg.api_key,
            cors_allow_origin="*",
            env=env,
        )
        mode = "dense"
    else:
        vision_model_path = e2e_cfg.moe_model
        assert vision_model_path, "Vision test requires E2E_DENSE_MODEL or E2E_MOE_MODEL alongside E2E_MMPROJ"
        spec = helpers.build_vx_serve_spec(
            e2e_cfg.vx_bin,
            backend="gpu",
            model_path=vision_model_path,
            mmproj=e2e_cfg.mmproj_path,
            drafter=select_drafter_for_model(e2e_cfg, mode="unified", model_path=vision_model_path),
            ctx=max(e2e_cfg.ctx, 4096),
            slots=min(e2e_cfg.slots, 4),
            api_key=e2e_cfg.api_key,
            cors_allow_origin="*",
            env=env,
        )
        mode = "unified"

    proc = helpers.ServerProcess(spec)
    proc.start(check_vram_device=e2e_cfg.gpu_device_index)
    try:
        model_id = helpers.get_primary_model_id(proc.client())
        yield ActiveServer(
            mode=mode,
            base_url=proc.base_url,
            api_key=spec.api_key,
            max_context=spec.max_context,
            is_mock=False,
            has_vision=True,
            has_drafter=spec.has_drafter,
            model_id=model_id,
            family_hint=spec.family_hint,
            model_path=vision_model_path,
            process=proc,
        )
    finally:
        proc.stop(check_vram_device=e2e_cfg.gpu_device_index)


@pytest.fixture
def tmp_work_dir(safe_tmp_root: Path, request: pytest.FixtureRequest) -> Generator[Path, None, None]:
    """Per-test temp directory under `D:\\` (Windows) or `/tmp` (Linux), auto-cleaned."""
    slug = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in request.node.name)[:48]
    path = safe_tmp_root / f"case_{slug}_{os.getpid()}"
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)
