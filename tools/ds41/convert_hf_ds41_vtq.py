#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Direct HuggingFace `DeepSeek-V4.1` (`deepseek_v41`) Safetensors -> Native VoltaXceed `VTQ 1.0` GGUF v3 Converter.

Schema parity targets (CUDAXceed):
  - `src/ds41/vxds_format.cpp` (`gguf_type_layout`, `canonicalize_gguf_name`, `map_gguf_layer_rest`, `parse_gguf_mapping`)
  - `src/ds41/ds41_config.h` (`vx::ds41::Config`)
  - `src/ds41/ds41_engine.cu` (`load_dense_layer`, `VisionEngine`, `DsparkEngine`)
  - `src/ds41/ds41_expert_pool.cu` (`pack_raw_fp4_blocks_to_mxfp4`)
  - `src/ds41/ds41_engram.cpp` (`EngramHostRuntime::init_from_shard`)

Features:
  - Emits ONLY GGML type IDs accepted by `vxds_format.cpp` (`F32=0, F16=1, Q8_0=8, I8=24, I32=26, I64=27, BF16=30, VTQ 64..69`).
  - Decodes all raw DS41 HF safetensors dtypes: `F32`, `F16`, `BF16`, `F8_E4M3` + `UE8M0` (32x32 block scale),
    and `FP4_E2M1_X2` (`I8`/`U8` adjacent nibbles `[N, K/2]`) + `UE8M0` (`[N, K/32]`).
  - Stacks routed experts into 3D canonical VTQ GGUF tensors (`blk.{l}.ffn_{gate,down,up}_exps.weight`, `ne=[K, N, E]`),
    matching zero-copy 2D expert slicing in `vxds_format.cpp:1620-1651`.
  - Supports `--split-max-gb` multi-shard GGUF output (`<stem>-00001-of-0000N.gguf` + `split.no`/`split.count`).
  - Optional sidecar extraction: `--dspark-out` (`deepseek_v41_dspark`), `--vision-out` (`deepseek_v41_vision`),
    and `--engram-out` (`deepseek_v41_engram`).
"""
from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import os
import re
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np

# Strictly allowed GGML types in `src/ds41/vxds_format.cpp:324-347`
GGML_F32 = 0
GGML_F16 = 1
GGML_Q8_0 = 8
GGML_I8 = 24
GGML_I32 = 26
GGML_I64 = 27
GGML_BF16 = 30

VTQ_TYPES: dict[str, tuple[int, int]] = {
    "VTQ_T2":   (64, 34),
    "VTQ_T2P5": (65, 42),
    "VTQ_T3":   (66, 50),
    "VTQ_T3P5": (67, 58),
    "VTQ_T4":   (68, 66),
    "VTQ_T5":   (69, 82),
}

# GGUF v3 KV value tags
VT_UINT32 = 4
VT_INT32 = 5
VT_FLOAT32 = 6
VT_BOOL = 7
VT_STRING = 8
VT_ARRAY = 9

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32

# Exact inverse of `map_gguf_layer_rest` in `src/ds41/vxds_format.cpp:376-400`
LAYER_CANON_TO_GGUF: dict[str, tuple[str, str]] = {
    "attn_norm.weight":             ("attn_norm.weight", "F32"),
    "ffn_norm.weight":              ("ffn_norm.weight", "F32"),
    "hc_attn_fn":                   ("hc_attn_fn", "F32"),
    "hc_attn_base":                 ("hc_attn_base", "F32"),
    "hc_attn_scale":                ("hc_attn_scale", "F32"),
    "hc_ffn_fn":                    ("hc_ffn_fn", "F32"),
    "hc_ffn_base":                  ("hc_ffn_base", "F32"),
    "hc_ffn_scale":                 ("hc_ffn_scale", "F32"),
    "attn.attn_sink":               ("attn_sink", "F32"),
    "attn.wq_a.weight":             ("attn_q_a.weight", "DENSE"),
    "attn.q_norm.weight":           ("attn_q_a_norm.weight", "F32"),
    "attn.wq_b.weight":             ("attn_q_b.weight", "DENSE"),
    "attn.wkv.weight":              ("attn_kv.weight", "DENSE"),
    "attn.kv_norm.weight":          ("attn_kv_norm.weight", "F32"),
    "attn.wo_a.weight":             ("attn_o_a.weight", "WO_A"),
    "attn.wo_b.weight":             ("attn_o_b.weight", "DENSE"),
    "attn.compressor.wkv.weight":   ("attn_compressor_kv.weight", "F32"),
    "attn.compressor.wgate.weight": ("attn_compressor_gate.weight", "F32"),
    "attn.compressor.norm.weight":  ("attn_compressor_norm.weight", "F32"),
    "attn.indexer.wq_b.weight":     ("indexer.q_b.weight", "DENSE"),
    "attn.indexer.weights_proj.weight": ("indexer.weights_proj.weight", "F16"),
    "attn.indexer.wk.weight":       ("indexer.k.weight", "F16"),
    "attn.indexer.k_norm.weight":   ("indexer.k_norm.weight", "F32"),
    "engram.wkv.weight":            ("engram_kv.weight", "DENSE"),
    "engram.q_weight":              ("engram_q.weight", "F32"),
    "engram.k_weight":              ("engram_k.weight", "F32"),
    "ffn.gate.weight":              ("ffn_gate_inp.weight", "F32"),
    "ffn.gate.bias":                ("ffn_gate_inp.bias", "F32"),
    "ffn.gate.bias_vl":             ("ffn_gate_inp.bias_vl", "F32"),
    "ffn.shared_experts.w1.weight": ("ffn_gate_shexp.weight", "DENSE"),
    "ffn.shared_experts.w2.weight": ("ffn_down_shexp.weight", "DENSE"),
    "ffn.shared_experts.w3.weight": ("ffn_up_shexp.weight", "DENSE"),
    # MTP-specific tensors (returned unchanged by `map_gguf_layer_rest`)
    "main_norm.weight":             ("main_norm.weight", "F32"),
    "main_proj.weight":             ("main_proj.weight", "DENSE"),
    "norm.weight":                  ("norm.weight", "F32"),
    "markov_head.embed.weight":     ("markov_head.embed.weight", "F16"),
    "markov_head.head.weight":      ("markov_head.head.weight", "DENSE"),
    "confidence_head.proj.weight":  ("confidence_head.proj.weight", "F32"),
}

EXPERT_WTAG_TO_GGUF = {
    "w1": "ffn_gate_exps.weight",
    "w2": "ffn_down_exps.weight",
    "w3": "ffn_up_exps.weight",
}


def align_up(x: int, a: int = GGUF_ALIGNMENT) -> int:
    return (x + a - 1) & ~(a - 1)


def kv_str(key: str, val: str) -> tuple[str, int, bytes]:
    b = val.encode("utf-8")
    return (key, VT_STRING, struct.pack("<Q", len(b)) + b)


def kv_u32(key: str, val: int) -> tuple[str, int, bytes]:
    return (key, VT_UINT32, struct.pack("<I", int(val)))


def kv_f32(key: str, val: float) -> tuple[str, int, bytes]:
    return (key, VT_FLOAT32, struct.pack("<f", float(val)))


def kv_bool(key: str, val: bool) -> tuple[str, int, bytes]:
    return (key, VT_BOOL, struct.pack("<B", 1 if val else 0))


def kv_arr_str(key: str, items: list[str]) -> tuple[str, int, bytes]:
    buf = bytearray(struct.pack("<IQ", VT_STRING, len(items)))
    for s in items:
        b = s.encode("utf-8")
        buf += struct.pack("<Q", len(b))
        buf += b
    return (key, VT_ARRAY, bytes(buf))


def kv_arr_i32(key: str, items: list[int]) -> tuple[str, int, bytes]:
    buf = bytearray(struct.pack("<IQ", VT_INT32, len(items)))
    if items:
        buf += struct.pack(f"<{len(items)}i", *[int(x) for x in items])
    return (key, VT_ARRAY, bytes(buf))


def _write_gguf_str(f, s: str) -> None:
    b = s.encode("utf-8")
    f.write(struct.pack("<Q", len(b)))
    f.write(b)


# ---------------------------------------------------------------------------
# Bit-exact OCP FP8 E4M3, UE8M0, MXFP4 (FP4_E2M1_X2), BF16, F16, Q8_0
# (Matches `src/quant/nvfp4.h` & `src/ds41/ds41_expert_pool.cu:153-166`)
# ---------------------------------------------------------------------------

def _build_e4m3_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        s = (b >> 7) & 1
        e = (b >> 3) & 0x0F
        m = b & 0x07
        sign = s << 31
        if e == 0:
            if m == 0:
                u = sign
            elif m == 1:
                u = sign | ((127 - 9) << 23)
            elif m == 2:
                u = sign | ((127 - 8) << 23)
            elif m == 3:
                u = sign | ((127 - 8) << 23) | (1 << 22)
            else:
                u = sign | ((127 - 7) << 23) | ((m & 3) << 21)
        elif e == 15 and m == 7:
            u = sign | 0x7FC00000
        else:
            u = sign | ((e + 120) << 23) | (m << 20)
        lut[b] = struct.unpack("<f", struct.pack("<I", u))[0]
    return lut


def _build_ue8m0_luts() -> tuple[np.ndarray, np.ndarray]:
    full = np.zeros(256, dtype=np.float32)
    half = np.zeros(256, dtype=np.float32)
    for e in range(256):
        uf = 0x00400000 if e == 0 else (0x7FC00000 if e == 0xFF else (e << 23))
        uh = (0x00200000 << e) if e < 2 else ((e - 1) << 23)
        full[e] = struct.unpack("<f", struct.pack("<I", uf))[0]
        half[e] = struct.unpack("<f", struct.pack("<I", uh))[0]
    return full, half


E4M3_LUT = _build_e4m3_lut()
UE8M0_LUT, UE8M0_HALF_LUT = _build_ue8m0_luts()
MXFP4_VAL2 = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.float32)


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    f = np.ascontiguousarray(arr, dtype="<f4")
    u = f.view("<u4")
    rounding = 0x7FFF + ((u >> 16) & 1)
    return ((u + rounding) >> 16).astype("<u2").tobytes()


def f32_to_f16_bytes(arr: np.ndarray) -> bytes:
    return np.ascontiguousarray(arr, dtype="<f2").tobytes()


def quantize_q8_0(arr: np.ndarray) -> bytes:
    f = np.ascontiguousarray(arr, dtype=np.float32)
    if f.size % 32 != 0:
        raise ValueError(f"Q8_0 requires element count divisible by 32, got shape {f.shape}")
    blks = f.reshape(-1, 32)
    amax = np.max(np.abs(blks), axis=1)
    scale = (amax / 127.0).astype("<f2")
    scale_f32 = scale.astype(np.float32)
    inv = np.where(scale_f32 > 0.0, 1.0 / np.maximum(scale_f32, 1e-30), 0.0)
    q = np.clip(np.rint(blks * inv[:, None]), -127, 127).astype(np.int8)
    out = np.empty((blks.shape[0], 34), dtype=np.uint8)
    out[:, :2] = scale.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def decode_raw_fp4_e2m1_x2(w_raw: bytes, w_shape: list[int], s_raw: bytes, s_shape: list[int]) -> np.ndarray:
    """Decode raw HF `torch.float4_e2m1fn_x2` [N, K/2] + UE8M0 scale [N, K/32] -> float32 [N, K]."""
    if len(w_shape) != 2:
        raise ValueError(f"Expected 2D FP4_E2M1_X2 weight, got {w_shape}")
    nrows, half_k = w_shape
    k_cols = half_k * 2
    if k_cols % 32 != 0:
        raise ValueError(f"MXFP4 K={k_cols} not divisible by 32")
    packed = np.frombuffer(w_raw, dtype=np.uint8).reshape(nrows, half_k)
    lo = MXFP4_VAL2[packed & 0x0F]
    hi = MXFP4_VAL2[packed >> 4]
    vals2 = np.empty((nrows, k_cols), dtype=np.float32)
    vals2[:, 0::2] = lo
    vals2[:, 1::2] = hi
    scales = UE8M0_HALF_LUT[np.frombuffer(s_raw, dtype=np.uint8)].reshape(s_shape)
    if list(scales.shape) != [nrows, k_cols // 32]:
        raise ValueError(f"MXFP4 scale shape {list(scales.shape)} != [{nrows}, {k_cols // 32}]")
    return (vals2.reshape(nrows, k_cols // 32, 32) * scales[:, :, None]).reshape(nrows, k_cols)


def decode_raw_fp8_e4m3_blk32(w_raw: bytes, w_shape: list[int], s_raw: bytes, s_shape: list[int]) -> np.ndarray:
    """Decode DS41 FP8 E4M3 [N, K] + UE8M0 32x32 block scale -> float32 [N, K] (`ds41_engine.cu:270-294`)."""
    arr = E4M3_LUT[np.frombuffer(w_raw, dtype=np.uint8)].reshape(w_shape)
    sc = UE8M0_LUT[np.frombuffer(s_raw, dtype=np.uint8)].reshape(s_shape)
    if arr.ndim == 2 and sc.ndim == 2:
        n, k = arr.shape
        sc_exp = np.repeat(np.repeat(sc, 32, axis=0), 32, axis=1)[:n, :k]
        return (arr * sc_exp).astype(np.float32, copy=False)
    return (arr * sc).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# VTQ-128 encoder bridge (GPU ctypes libvtq_encoder OR CPU vtq_codec.py)
# ---------------------------------------------------------------------------

class VtqEncoder:
    def __init__(self, backend: str = "auto", lib_path: str = "", device: int = 0, vtq_codec_path: str = ""):
        self.device = device
        self.lib = None
        self.codec = None
        self.mode = "none"

        if backend in ("auto", "gpu"):
            lp = self._find_lib(lib_path)
            if lp:
                self.lib = self._load_lib(lp)
                self.mode = f"gpu:{lp}"
                return
            if backend == "gpu":
                raise FileNotFoundError(f"Requested --backend gpu, but libvtq_encoder not found (lib_path={lib_path!r})")

        if backend in ("auto", "cpu"):
            self.codec = self._load_vtq_codec(vtq_codec_path)
            self.mode = f"cpu:{getattr(self.codec, '__file__', 'vtq_codec')}"
            return
        raise ValueError(f"Unknown backend: {backend}")

    @staticmethod
    def _find_lib(lib_path: str) -> str:
        if lib_path:
            if not Path(lib_path).exists():
                raise FileNotFoundError(f"VTQ encoder library not found: {lib_path}")
            return lib_path
        here = Path(__file__).resolve()
        for base in [here.parents[2], here.parents[1], Path.cwd()]:
            for rel in ("bin/libvtq_encoder.so", "build-cuda/libvtq_encoder.so", "build-cuda/vtq_encoder.dll", "bin/vtq_encoder.dll"):
                c = base / rel
                if c.is_file():
                    return str(c)
        return ""

    @staticmethod
    def _load_lib(lib_path: str):
        if os.name == "nt" and hasattr(os, "add_dll_directory"):
            lib_dir = str(Path(lib_path).resolve().parent)
            if os.path.isdir(lib_dir):
                os.add_dll_directory(lib_dir)
            cuda_path = os.environ.get("CUDA_PATH") or os.environ.get("CUDA_HOME")
            if cuda_path:
                for sub in ("bin", os.path.join("bin", "x64")):
                    cdir = os.path.join(cuda_path, sub)
                    if os.path.isdir(cdir):
                        os.add_dll_directory(cdir)
        lib = ctypes.CDLL(lib_path)
        for fn_name in ("vtq128_encode_bf16", "vtq128_encode_f16", "vtq128_encode_f32"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [
                ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int64,
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_double),
            ]
            fn.restype = ctypes.c_int
        return lib

    @staticmethod
    def _load_vtq_codec(explicit_path: str):
        cands: list[Path] = []
        if explicit_path:
            cands.append(Path(explicit_path))
        env_p = os.environ.get("VTQ_CODEC_PATH", "").strip()
        if env_p:
            cands.append(Path(env_p))
        here = Path(__file__).resolve()
        for p in (
            here.parent / "vtq_codec.py",
            here.parents[1] / "vtq128" / "vtq_codec.py",
            here.parents[2] / "VTQ" / "python" / "vtq_codec.py",
            here.parents[3] / "VTQ" / "python" / "vtq_codec.py",
        ):
            cands.append(p)
        for c in cands:
            if c.is_file():
                spec = importlib.util.spec_from_file_location("vtq_codec", str(c))
                if spec and spec.loader:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    return mod
        import vtq_codec
        return vtq_codec

    def encode_f32(self, mat_f32: np.ndarray, vtq_tier: str) -> tuple[bytes, float]:
        vtype, blk_bytes = VTQ_TYPES[vtq_tier]
        arr = np.ascontiguousarray(mat_f32, dtype="<f4")
        if arr.ndim != 2 or arr.shape[1] % 128 != 0:
            raise ValueError(f"VTQ requires 2D [M, K] with K % 128 == 0, got {arr.shape}")
        n_blocks = (arr.shape[0] * arr.shape[1]) // 128
        if self.lib is not None:
            out_buf = bytearray(n_blocks * blk_bytes)
            out_arr = (ctypes.c_uint8 * len(out_buf)).from_buffer(out_buf)
            sqnr = ctypes.c_double(0.0)
            rc = self.lib.vtq128_encode_f32(
                self.device, vtype, arr.ctypes.data, n_blocks, ctypes.byref(out_arr), ctypes.byref(sqnr)
            )
            if rc != 0:
                raise RuntimeError(f"vtq128_encode_f32 failed with rc={rc}")
            return bytes(out_buf), float(sqnr.value)
        blob, rec = self.codec.encode_canonical_vtq(arr, vtype)
        sig = float(np.sum(arr.astype(np.float64) ** 2))
        err = float(np.sum((arr.astype(np.float64) - rec.astype(np.float64)) ** 2))
        sqnr_db = 99.0 if err <= 1e-30 else (10.0 * np.log10(sig / err) if sig > 0.0 else 99.0)
        return blob, float(sqnr_db)


# ---------------------------------------------------------------------------
# Safetensors loading (normalizes optional `model.` prefix)
# ---------------------------------------------------------------------------

def load_safetensors_index(model_dir: Path) -> dict[str, tuple[Path, int, int, str, list[int]]]:
    idx_path = model_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        wmap = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        shard_names = sorted(set(wmap.values()))
    else:
        single = model_dir / "model.safetensors"
        if single.is_file():
            shard_names = ["model.safetensors"]
            wmap = None
        else:
            st_files = sorted(p.name for p in model_dir.glob("*.safetensors"))
            if not st_files:
                raise FileNotFoundError(f"No .safetensors found in {model_dir}")
            shard_names = st_files
            wmap = None

    tensors: dict[str, tuple[Path, int, int, str, list[int]]] = {}
    for sname in shard_names:
        spath = model_dir / sname
        with open(spath, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
        base = 8 + hlen
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            if wmap is None or wmap.get(k) == sname:
                ck = k[6:] if k.startswith("model.") else k
                tensors[ck] = (
                    spath,
                    base + int(meta["data_offsets"][0]),
                    base + int(meta["data_offsets"][1]),
                    str(meta["dtype"]),
                    [int(d) for d in meta["shape"]],
                )
    return tensors


def read_raw_bytes(entry: tuple[Path, int, int, str, list[int]]) -> bytes:
    spath, d0, d1, _, _ = entry
    with open(spath, "rb") as f:
        f.seek(d0)
        return f.read(d1 - d0)


def scale_name_for(name: str) -> str:
    return (name[:-7] + ".scale") if name.endswith(".weight") else (name + ".scale")


def read_ds41_tensor_f32(tensors: dict[str, tuple[Path, int, int, str, list[int]]], name: str) -> np.ndarray:
    entry = tensors[name]
    raw = read_raw_bytes(entry)
    dtype, shape = entry[3], entry[4]
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2")
        return (u16.astype(np.uint32) << 16).view("<f4").reshape(shape).copy()
    if dtype in ("I8", "U8") and ".experts." in name and name.endswith(".weight"):
        sname = scale_name_for(name)
        if sname not in tensors:
            raise KeyError(f"Missing UE8M0 scale '{sname}' for MXFP4 expert '{name}'")
        se = tensors[sname]
        return decode_raw_fp4_e2m1_x2(raw, shape, read_raw_bytes(se), se[4])
    if dtype in ("F8_E4M3", "I8", "U8"):
        sname = scale_name_for(name)
        if sname in tensors:
            se = tensors[sname]
            return decode_raw_fp8_e4m3_blk32(raw, shape, read_raw_bytes(se), se[4])
        return E4M3_LUT[np.frombuffer(raw, dtype=np.uint8)].reshape(shape).copy()
    raise ValueError(f"Unsupported DS41 safetensors dtype {dtype!r} on {name}")


def encode_array(arr: np.ndarray, dst_kind: str, vtq_enc: VtqEncoder | None) -> tuple[int, bytes, float | None]:
    f = np.ascontiguousarray(arr, dtype="<f4")
    if dst_kind == "F32":
        return GGML_F32, f.tobytes(), None
    if dst_kind == "F16":
        return GGML_F16, f32_to_f16_bytes(f), None
    if dst_kind == "BF16":
        return GGML_BF16, f32_to_bf16_bytes(f), None
    if dst_kind == "Q8_0":
        return GGML_Q8_0, quantize_q8_0(f), None
    if dst_kind in VTQ_TYPES:
        assert vtq_enc is not None
        blob, sqnr = vtq_enc.encode_f32(f, dst_kind)
        return VTQ_TYPES[dst_kind][0], blob, sqnr
    raise ValueError(f"Unsupported DS41 GGUF target dtype: {dst_kind}")


def gguf_ne_from_shape(shape: tuple[int, ...] | list[int]) -> list[int]:
    return [int(d) for d in reversed(shape)]


def write_gguf_file(out_path: Path, kvs: list[tuple[str, int, bytes]], encoded_tensors: list[dict[str, Any]]) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cur_off = 0
    for t in encoded_tensors:
        cur_off = align_up(cur_off, GGUF_ALIGNMENT)
        t["offset"] = cur_off
        cur_off += len(t["data"])

    with open(out_path, "wb") as f:
        f.write(GGUF_MAGIC)
        f.write(struct.pack("<IQQ", GGUF_VERSION, len(encoded_tensors), len(kvs)))
        for k, vt, payload in kvs:
            _write_gguf_str(f, k)
            f.write(struct.pack("<I", vt))
            f.write(payload)
        for t in encoded_tensors:
            _write_gguf_str(f, t["name"])
            ne = t["ne"]
            f.write(struct.pack("<I", len(ne)))
            for d in ne:
                f.write(struct.pack("<Q", int(d)))
            f.write(struct.pack("<IQ", int(t["gtype"]), int(t["offset"])))
        pos = f.tell()
        pad = align_up(pos, GGUF_ALIGNMENT) - pos
        if pad:
            f.write(b"\x00" * pad)
        data_start = f.tell()
        for t in encoded_tensors:
            target = data_start + t["offset"]
            cur = f.tell()
            if target > cur:
                f.write(b"\x00" * (target - cur))
            f.write(t["data"])
        return f.tell()


def split_and_write_gguf(
    out_path: Path,
    base_kvs: list[tuple[str, int, bytes]],
    tok_kvs: list[tuple[str, int, bytes]],
    encoded_tensors: list[dict[str, Any]],
    split_max_bytes: int,
) -> list[Path]:
    if split_max_bytes <= 0:
        write_gguf_file(out_path, base_kvs + tok_kvs, encoded_tensors)
        return [out_path]

    shards: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_sz = 0
    for t in encoded_tensors:
        tsz = align_up(len(t["data"]), GGUF_ALIGNMENT)
        if cur and cur_sz + tsz > split_max_bytes:
            shards.append(cur)
            cur = [t]
            cur_sz = tsz
        else:
            cur.append(t)
            cur_sz += tsz
    if cur:
        shards.append(cur)

    if len(shards) == 1:
        write_gguf_file(out_path, base_kvs + tok_kvs, shards[0])
        return [out_path]

    stem = out_path.name[:-5] if out_path.name.lower().endswith(".gguf") else out_path.name
    n_shards = len(shards)
    total_tensors = len(encoded_tensors)
    paths: list[Path] = []
    for si, stensors in enumerate(shards):
        sp = out_path.parent / f"{stem}-{si + 1:05d}-of-{n_shards:05d}.gguf"
        skvs = list(base_kvs)
        if si == 0:
            skvs.extend(tok_kvs)
        skvs.extend([
            kv_u32("split.no", si),
            kv_u32("split.count", n_shards),
            kv_u32("split.tensors.count", total_tensors),
        ])
        write_gguf_file(sp, skvs, stensors)
        paths.append(sp)
    return paths


def build_ds41_tokenizer_kvs(model_dir: Path, vocab_size: int) -> list[tuple[str, int, bytes]]:
    tok_json = model_dir / "tokenizer.json"
    if not tok_json.is_file():
        return []
    tj = json.loads(tok_json.read_text(encoding="utf-8"))
    model = tj.get("model", {})
    vocab_obj = model.get("vocab", {})
    added = tj.get("added_tokens", [])
    max_id = max(vocab_obj.values()) if isinstance(vocab_obj, dict) and vocab_obj else (len(vocab_obj) - 1)
    for a in added:
        max_id = max(max_id, int(a["id"]))
    vsz = max(max_id + 1, vocab_size)
    tokens = [f"<|reserved_{i}|>" for i in range(vsz)]
    ttypes = [1] * vsz
    if isinstance(vocab_obj, dict):
        for tok_str, tid in vocab_obj.items():
            tokens[int(tid)] = str(tok_str)
    else:
        for tid, entry in enumerate(vocab_obj):
            tokens[tid] = str(entry[0] if isinstance(entry, list) else entry)
    for a in added:
        tid = int(a["id"])
        tokens[tid] = str(a["content"])
        if a.get("special", False):
            ttypes[tid] = 3
    merges = [
        f"{m[0]} {m[1]}" if isinstance(m, list) else str(m)
        for m in model.get("merges", [])
    ]
    return [
        kv_str("tokenizer.ggml.model", "gpt2"),
        kv_arr_str("tokenizer.ggml.tokens", tokens),
        kv_arr_i32("tokenizer.ggml.token_type", ttypes),
        kv_arr_str("tokenizer.ggml.merges", merges),
        kv_u32("tokenizer.ggml.bos_token_id", 0),
        kv_u32("tokenizer.ggml.eos_token_id", 1),
        kv_u32("tokenizer.ggml.padding_token_id", 2),
        kv_bool("tokenizer.ggml.add_bos_token", True),
        kv_bool("tokenizer.ggml.add_space_prefix", False),
    ]


# ---------------------------------------------------------------------------
# Layer & sidecar packing helpers
# ---------------------------------------------------------------------------

def _collect_layer_and_experts(
    tensors: dict[str, tuple[Path, int, int, str, list[int]]],
    src_prefix: str,  # "layers.{l}." or "mtp.{m}."
    dst_prefix: str,  # "blk.{l}."    or "mtp.{m}."
    dense_type: str,
    wo_a_type: str,
    expert_type: str,
    expert_down_type: str,
    vtq_enc: VtqEncoder | None,
    sqnr_acc: list[float],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    # 1) Dense / norm / HC / indexer / compressor / engram / MTP-specific tensors
    for canon_rest, (gguf_rest, kind) in LAYER_CANON_TO_GGUF.items():
        src_k = src_prefix + canon_rest
        if src_k not in tensors:
            continue
        dst_kind = dense_type if kind == "DENSE" else (wo_a_type if kind == "WO_A" else kind)
        arr = read_ds41_tensor_f32(tensors, src_k)
        gtype, blob, sq = encode_array(arr, dst_kind, vtq_enc)
        if sq is not None:
            sqnr_acc.append(sq)
        out.append({
            "name": dst_prefix + gguf_rest,
            "ne": gguf_ne_from_shape(arr.shape),
            "gtype": gtype,
            "data": blob,
        })

    # 2) Routed experts -> 3D stacked canonical VTQ (`ne = [K, N, E]`)
    exp_re = re.compile(r"^" + re.escape(src_prefix) + r"ffn\.experts\.(\d+)\.(w1|w2|w3)\.weight$")
    by_tag: dict[str, dict[int, str]] = {"w1": {}, "w2": {}, "w3": {}}
    for k in tensors:
        m = exp_re.match(k)
        if m:
            by_tag[m.group(2)][int(m.group(1))] = k

    for wtag in ("w1", "w2", "w3"):
        emap = by_tag[wtag]
        if not emap:
            continue
        eids = sorted(emap.keys())
        if eids != list(range(len(eids))):
            raise ValueError(f"Non-contiguous expert IDs for {src_prefix}ffn.experts.*.{wtag}: {eids[:8]}...")
        dst_tier = expert_down_type if wtag == "w2" else expert_type
        chunks = bytearray()
        n_rows = 0
        k_cols = 0
        gtype_out = 0
        for eid in eids:
            mat = read_ds41_tensor_f32(tensors, emap[eid])
            if mat.ndim != 2:
                raise ValueError(f"Expected 2D expert matrix on {emap[eid]}, got {list(mat.shape)}")
            if eid == 0:
                n_rows, k_cols = int(mat.shape[0]), int(mat.shape[1])
            elif (int(mat.shape[0]), int(mat.shape[1])) != (n_rows, k_cols):
                raise ValueError(f"Expert shape mismatch on {emap[eid]}: {list(mat.shape)} != [{n_rows}, {k_cols}]")
            gt, b, sq = encode_array(mat, dst_tier, vtq_enc)
            gtype_out = gt
            if sq is not None:
                sqnr_acc.append(sq)
            chunks += b
        out.append({
            "name": dst_prefix + EXPERT_WTAG_TO_GGUF[wtag],
            "ne": [k_cols, n_rows, len(eids)],
            "gtype": gtype_out,
            "data": bytes(chunks),
        })
    return out


def write_ds41_dspark_sidecar(
    out_path: Path,
    model_name: str,
    tensors: dict[str, tuple[Path, int, int, str, list[int]]],
    args: argparse.Namespace,
    vtq_enc: VtqEncoder | None,
    sqnr_acc: list[float],
) -> tuple[Path, int]:
    mtp_re = re.compile(r"^mtp\.(\d+)\.")
    mtp_ids = sorted({int(m.group(1)) for k in tensors for m in [mtp_re.match(k)] if m})
    if not mtp_ids:
        raise KeyError("No mtp.* tensors found for --dspark-out")
    mtp_exp_type = args.mtp_expert_type or args.expert_type
    mtp_down_type = mtp_exp_type
    if args.expert_down_type and args.expert_down_type != mtp_exp_type:
        raise ValueError(
            f"Mixed MTP routed-expert tiers (--mtp-expert-type {mtp_exp_type} vs --expert-down-type {args.expert_down_type}) "
            "are not supported by DS41ExpertPool (w1/w2/w3 must share one uniform tier)."
        )
    enc: list[dict[str, Any]] = []
    for mid in mtp_ids:
        enc.extend(_collect_layer_and_experts(
            tensors, f"mtp.{mid}.", f"mtp.{mid}.",
            args.dense_type, args.wo_a_type, mtp_exp_type, mtp_down_type, vtq_enc, sqnr_acc,
        ))
    kvs = [
        kv_str("general.architecture", "deepseek_v41_dspark"),
        kv_str("general.name", f"{model_name}-DSpark"),
        kv_u32("general.alignment", GGUF_ALIGNMENT),
        kv_u32("deepseek_v41.mtp_layer_count", len(mtp_ids)),
    ]
    write_gguf_file(out_path, kvs, enc)
    return out_path, len(enc)


def write_ds41_vision_sidecar(
    out_path: Path,
    model_name: str,
    tensors: dict[str, tuple[Path, int, int, str, list[int]]],
) -> tuple[Path, int]:
    vis_keys = sorted(
        k for k in tensors
        if (k.startswith("vision.") or k.startswith("aligner.") or k in ("image_start", "image_end", "image_newline"))
        and not k.endswith(".scale")
    )
    if not vis_keys:
        raise KeyError("No vision.*/aligner.*/image_* tensors found for --vision-out")
    enc: list[dict[str, Any]] = []
    for k in vis_keys:
        arr = read_ds41_tensor_f32(tensors, k)
        # Match `vxds_format.cpp:1950-1955`: collapse 4D conv2d patch_embed [1024, 3, 14, 14] -> 2D [1024, 588]
        if k == "vision.patch_embed.proj.weight" and arr.ndim == 4:
            arr = arr.reshape(arr.shape[0], -1)
        is_f32 = k.endswith(".bias") or ("norm" in k)
        dst_kind = "F32" if is_f32 else "F16"
        gt, blob, _ = encode_array(arr, dst_kind, None)
        enc.append({"name": k, "ne": gguf_ne_from_shape(arr.shape), "gtype": gt, "data": blob})
    kvs = [
        kv_str("general.architecture", "deepseek_v41_vision"),
        kv_str("general.name", f"{model_name}-Vision"),
        kv_u32("general.alignment", GGUF_ALIGNMENT),
    ]
    write_gguf_file(out_path, kvs, enc)
    return out_path, len(enc)


def write_ds41_engram_sidecar(
    out_path: Path,
    model_dir: Path,
    model_name: str,
    tensors: dict[str, tuple[Path, int, int, str, list[int]]],
    engram_meta_bin: str = "",
) -> tuple[Path, int]:
    eng_re = re.compile(r"^layers\.(\d+)\.engram\.embed\.(weight|scale)$")
    enc: list[dict[str, Any]] = []
    found_layers: set[int] = set()
    for k in sorted(tensors.keys()):
        m = eng_re.match(k)
        if not m:
            continue
        lid = int(m.group(1))
        suf = m.group(2)
        found_layers.add(lid)
        entry = tensors[k]
        raw = read_raw_bytes(entry)
        if entry[3] not in ("F8_E4M3", "F8_E8M0", "I8", "U8"):
            raise ValueError(f"Expected 1-byte FP8/UE8M0 engram table on {k}, got {entry[3]}")
        enc.append({
            "name": f"blk.{lid}.engram_embed.{suf}",
            "ne": gguf_ne_from_shape(entry[4]),
            "gtype": GGML_I8,  # `vxds_format.cpp:329-335`: I8 -> FP8_E4M3 (.weight) / UE8M0 (.scale)
            "data": raw,
        })
    if not enc:
        raise KeyError("No layers.{l}.engram.embed.{weight,scale} tensors found for --engram-out")

    # Optionally bundle `engram.meta.{token_map,primes,offsets,multipliers}` from meta bin
    meta_p = Path(engram_meta_bin) if engram_meta_bin else (model_dir / "deepseek_v41_engram_meta.bin")
    if meta_p.is_file():
        blob = meta_p.read_bytes()
        k_primes_b = 2 * 3 * 8 * 8
        k_offs_b = 2 * 24 * 8
        k_mults_b = 2 * 4 * 8
        tail_b = k_primes_b + k_offs_b + k_mults_b
        if len(blob) <= tail_b or (len(blob) - tail_b) % 4 != 0:
            raise ValueError(f"Invalid deepseek_v41_engram_meta.bin size: {len(blob)}")
        map_b = len(blob) - tail_b
        vocab_n = map_b // 4
        enc.append({"name": "engram.meta.token_map", "ne": [vocab_n], "gtype": GGML_I32, "data": blob[:map_b]})
        enc.append({"name": "engram.meta.primes", "ne": [8, 3, 2], "gtype": GGML_I64, "data": blob[map_b : map_b + k_primes_b]})
        enc.append({"name": "engram.meta.offsets", "ne": [24, 2], "gtype": GGML_I64, "data": blob[map_b + k_primes_b : map_b + k_primes_b + k_offs_b]})
        enc.append({"name": "engram.meta.multipliers", "ne": [4, 2], "gtype": GGML_I64, "data": blob[map_b + k_primes_b + k_offs_b :]})

    kvs = [
        kv_str("general.architecture", "deepseek_v41_engram"),
        kv_str("general.name", f"{model_name}-Engram"),
        kv_u32("general.alignment", GGUF_ALIGNMENT),
        kv_arr_i32("deepseek_v41.engram.layers", sorted(found_layers)),
    ]
    write_gguf_file(out_path, kvs, enc)
    return out_path, len(enc)


def convert_ds41(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    model_dir = Path(args.hf_dir)
    out_path = Path(args.out_gguf)
    cfg_path = model_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    tensors = load_safetensors_index(model_dir)

    expert_type = args.expert_type
    expert_down_type = args.expert_down_type or expert_type
    if expert_down_type != expert_type:
        raise ValueError(
            f"Mixed routed-expert tiers (--expert-type {expert_type} vs --expert-down-type {expert_down_type}) "
            "are not supported by DS41ExpertPool (w1/w2/w3 must share one uniform tier)."
        )
    mtp_exp_type = args.mtp_expert_type or expert_type
    need_vtq = any(t in VTQ_TYPES for t in (expert_type, expert_down_type, mtp_exp_type))
    vtq_enc = VtqEncoder(
        backend=args.backend, lib_path=args.lib, device=args.device, vtq_codec_path=args.vtq_codec
    ) if need_vtq else None

    layer_re = re.compile(r"^layers\.(\d+)\.")
    layer_ids = sorted({int(m.group(1)) for k in tensors for m in [layer_re.match(k)] if m})
    if not layer_ids:
        raise KeyError(f"No layers.<N>.* tensors found in {model_dir}")

    encoded: list[dict[str, Any]] = []
    sqnr_acc: list[float] = []

    # 1) Global tensors (`embed.weight` -> `token_embd.weight`, `norm.weight` -> `output_norm.weight`, `head.weight` -> `output.weight`)
    emb_k = "embed.weight" if "embed.weight" in tensors else "embed_tokens.weight"
    emb_arr = read_ds41_tensor_f32(tensors, emb_k)
    gt, blob, _ = encode_array(emb_arr, args.embd_type, vtq_enc)
    encoded.append({"name": "token_embd.weight", "ne": gguf_ne_from_shape(emb_arr.shape), "gtype": gt, "data": blob})

    norm_arr = read_ds41_tensor_f32(tensors, "norm.weight")
    gt, blob, _ = encode_array(norm_arr, "F32", None)
    encoded.append({"name": "output_norm.weight", "ne": gguf_ne_from_shape(norm_arr.shape), "gtype": gt, "data": blob})

    head_k = "head.weight" if "head.weight" in tensors else "lm_head.weight"
    head_arr = read_ds41_tensor_f32(tensors, head_k)
    gt, blob, _ = encode_array(head_arr, args.head_type, vtq_enc)
    encoded.append({"name": "output.weight", "ne": gguf_ne_from_shape(head_arr.shape), "gtype": gt, "data": blob})

    # 2) Backbone layers (`layers.{l}.*` -> `blk.{l}.*`)
    for lid in layer_ids:
        encoded.extend(_collect_layer_and_experts(
            tensors, f"layers.{lid}.", f"blk.{lid}.",
            args.dense_type, args.wo_a_type, expert_type, expert_down_type, vtq_enc, sqnr_acc,
        ))

    vocab_size = int(cfg.get("vocab_size", emb_arr.shape[0]))
    dim = int(cfg.get("hidden_size", emb_arr.shape[1]))
    model_name = args.name or model_dir.name
    base_kvs = [
        kv_str("general.architecture", "deepseek_v41"),
        kv_str("general.name", model_name),
        kv_u32("general.alignment", GGUF_ALIGNMENT),
        kv_u32("deepseek_v41.block_count", len(layer_ids)),
        kv_u32("deepseek_v41.embedding_length", dim),
        kv_u32("deepseek_v41.vocab_size", vocab_size),
        kv_u32("deepseek_v41.context_length", int(cfg.get("max_position_embeddings", 1048576))),
        kv_u32("deepseek_v41.attention.head_count", int(cfg.get("num_attention_heads", 64))),
        kv_u32("deepseek_v41.attention.key_length", int(cfg.get("head_dim", 512))),
        kv_u32("deepseek_v41.attention.q_lora_rank", int(cfg.get("q_lora_rank", 1280))),
        kv_u32("deepseek_v41.attention.o_lora_rank", int(cfg.get("o_lora_rank", 1024))),
        kv_u32("deepseek_v41.attention.o_groups", int(cfg.get("o_groups", 8))),
        kv_u32("deepseek_v41.hyper_connection.count", int(cfg.get("hc_mult", 4))),
        kv_u32("deepseek_v41.expert_count", int(cfg.get("n_routed_experts", 384))),
        kv_u32("deepseek_v41.expert_used_count", int(cfg.get("num_experts_per_tok", 6))),
        kv_u32("deepseek_v41.expert_feed_forward_length", int(cfg.get("moe_intermediate_size", 2304))),
        kv_str("deepseek_v41.vtq_tier", expert_type),
    ]
    tok_kvs = build_ds41_tokenizer_kvs(model_dir, vocab_size)

    split_bytes = int(args.split_max_gb * (1024 ** 3)) if args.split_max_gb > 0 else 0
    core_paths = split_and_write_gguf(out_path, base_kvs, tok_kvs, encoded, split_bytes)

    dspark_written = None
    vision_written = None
    engram_written = None
    if args.dspark_out:
        dspark_written, _ = write_ds41_dspark_sidecar(Path(args.dspark_out), model_name, tensors, args, vtq_enc, sqnr_acc)
    if args.vision_out:
        vision_written, _ = write_ds41_vision_sidecar(Path(args.vision_out), model_name, tensors)
    if args.engram_out:
        engram_written, _ = write_ds41_engram_sidecar(Path(args.engram_out), model_dir, model_name, tensors, args.engram_meta_bin)

    dt = time.time() - t0
    avg_sqnr = float(np.mean(sqnr_acc)) if sqnr_acc else 0.0
    print(
        f"[DS41-VTQ] Done in {dt:.2f}s | backend={vtq_enc.mode if vtq_enc else 'none'} | "
        f"core_tensors={len(encoded)} | core_shards={len(core_paths)} | avg_vtq_sqnr={avg_sqnr:.2f} dB",
        flush=True,
    )
    return {
        "core_paths": core_paths,
        "dspark_path": dspark_written,
        "vision_path": vision_written,
        "engram_path": engram_written,
        "tensor_count": len(encoded),
        "avg_sqnr_db": avg_sqnr,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Direct HF DeepSeek-V4.1 Safetensors -> CUDAXceed VTQ 1.0 GGUF v3 Converter")
    ap.add_argument("hf_dir", help="Input HuggingFace DeepSeek-V4.1 safetensors directory")
    ap.add_argument("out_gguf", help="Output core GGUF path (or stem when --split-max-gb splits into multiple shards)")
    ap.add_argument("--name", default="", help="Override general.name metadata")
    ap.add_argument("--backend", default="auto", choices=("auto", "gpu", "cpu"), help="VTQ encoder backend")
    ap.add_argument("--lib", "--dll", dest="lib", default="", help="Path to libvtq_encoder.so / vtq_encoder.dll")
    ap.add_argument("--vtq-codec", default="", help="Optional path to reference vtq_codec.py for CPU backend")
    ap.add_argument("--device", type=int, default=0, help="CUDA device ID for GPU encoder")
    ap.add_argument("--expert-type", default="VTQ_T2P5", choices=list(VTQ_TYPES.keys()), help="Routed expert VTQ tier")
    ap.add_argument("--expert-down-type", default="", choices=[""] + list(VTQ_TYPES.keys()), help="Optional separate tier for ffn_down_exps (w2)")
    ap.add_argument("--mtp-expert-type", default="", choices=[""] + list(VTQ_TYPES.keys()), help="Optional separate tier for DSpark MTP routed experts")
    ap.add_argument("--dense-type", default="Q8_0", choices=("Q8_0", "F16", "BF16"), help="Dense attention/shared/engram linear format")
    ap.add_argument("--wo-a-type", default="Q8_0", choices=("Q8_0", "F16", "BF16"), help="attn_o_a.weight format")
    ap.add_argument("--embd-type", default="BF16", choices=("BF16", "F16", "Q8_0"), help="token_embd.weight format")
    ap.add_argument("--head-type", default="Q8_0", choices=("Q8_0", "BF16", "F16"), help="output.weight format")
    ap.add_argument("--split-max-gb", type=float, default=0.0, help="Split core GGUF into shards <= N GiB (0 = single file)")
    ap.add_argument("--dspark-out", default="", help="Optional output path for DSpark MTP sidecar GGUF (deepseek_v41_dspark)")
    ap.add_argument("--vision-out", default="", help="Optional output path for Vision sidecar GGUF (deepseek_v41_vision)")
    ap.add_argument("--engram-out", default="", help="Optional output path for Engram sidecar GGUF (deepseek_v41_engram)")
    ap.add_argument("--engram-meta-bin", default="", help="Optional deepseek_v41_engram_meta.bin to embed into --engram-out")
    args = ap.parse_args(argv)
    convert_ds41(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
