#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Direct HuggingFace `Hy4.1-flash` (`hy_v4_flash`) Safetensors -> Native VoltaXceed `VTQ 1.0` GGUF v3 Converter.

Schema parity targets (CUDAXceed):
  - `src/model/hy4.cpp` (`bind_hy4`)
  - `src/hy4/hy4_config.h` (`Hy4Constants`)
  - `src/hy4/hy4_engine.cu` (`Hy4Engine::load`)
  - `src/hy4/hy4_engram.cpp` (`Hy4EngramHostRuntime::init_from_gguf`)

Features:
  - Emits exact `hy_v4_flash.*` metadata keys + `tokenizer.ggml.pre = "hy_v4"` (GPT-2 BPE).
  - Supports both GPU `libvtq_encoder.so`/`vtq_encoder.dll` (`ctypes`) and CPU reference `vtq_codec.py` (`--backend auto|gpu|cpu`).
  - Handles HF safetensors inputs in `BF16`, `F16`, `F32`, and `F8_E4M3` (+ `.weight_scale_inv`/`.scale`).
  - Stacks per-expert or 3D routed LatentMoE experts into exact 3D GGUF VTQ tensors:
      * `blk.{l}.ffn_gate_exps.weight`: GGUF `ne = [moe_latent_dim, expert_ff, n_expert]`
      * `blk.{l}.ffn_up_exps.weight`:   GGUF `ne = [moe_latent_dim, expert_ff, n_expert]`
      * `blk.{l}.ffn_down_exps.weight`: GGUF `ne = [expert_ff, moe_latent_dim, n_expert]`
  - Auto-splits fused `kv_b_proj.weight` into `blk.{l}.attn_k_b.weight` and `blk.{l}.attn_v_b.weight` when needed.
  - Supports `--split-max-gb` multi-shard GGUF output (`<stem>-00001-of-0000N.gguf` + `split.no`/`split.count`).
  - Optional `--engram-out` builds the 0-VRAM Q8_0 Engram sidecar (`per_layer_token_embd.weight` `[96, N]` + hash KVs).
"""
from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import os
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# GGML tensor type IDs (`src/core/ggml_types.h`)
GGML_F32 = 0
GGML_F16 = 1
GGML_Q8_0 = 8
GGML_BF16 = 30

VTQ_TYPES: dict[str, tuple[int, int]] = {
    "VTQ_T2":   (64, 34),
    "VTQ_T2P5": (65, 42),
    "VTQ_T3":   (66, 50),
    "VTQ_T3P5": (67, 58),
    "VTQ_T4":   (68, 66),
    "VTQ_T5":   (69, 82),
}

# GGUF v3 metadata value type tags
VT_UINT32 = 4
VT_INT32 = 5
VT_FLOAT32 = 6
VT_BOOL = 7
VT_STRING = 8
VT_ARRAY = 9
VT_UINT64 = 10
VT_INT64 = 11

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32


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


def kv_arr_i64(key: str, items: list[int]) -> tuple[str, int, bytes]:
    buf = bytearray(struct.pack("<IQ", VT_INT64, len(items)))
    if items:
        buf += struct.pack(f"<{len(items)}q", *[int(x) for x in items])
    return (key, VT_ARRAY, bytes(buf))


def _write_gguf_str(f, s: str) -> None:
    b = s.encode("utf-8")
    f.write(struct.pack("<Q", len(b)))
    f.write(b)


# ---------------------------------------------------------------------------
# Exact FP8 E4M3 / UE8M0 / BF16 / F16 / Q8_0 helpers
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


E4M3_LUT = _build_e4m3_lut()


def _build_ue8m0_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for e in range(256):
        if e == 0:
            u = 0x00400000
        elif e == 0xFF:
            u = 0x7FC00000
        else:
            u = e << 23
        lut[e] = struct.unpack("<f", struct.pack("<I", u))[0]
    return lut


UE8M0_LUT = _build_ue8m0_lut()


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    f = np.ascontiguousarray(arr, dtype="<f4")
    u = f.view("<u4")
    rounding = 0x7FFF + ((u >> 16) & 1)
    bf = ((u + rounding) >> 16).astype("<u2")
    return bf.tobytes()


def f32_to_f16_bytes(arr: np.ndarray) -> bytes:
    return np.ascontiguousarray(arr, dtype="<f2").tobytes()


def quantize_q8_0(arr: np.ndarray) -> bytes:
    """GGML Q8_0 (32 elems -> 2B fp16 scale + 32B int8, row-major)."""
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
        import vtq_codec  # fallback to sys.path
        return vtq_codec

    def encode_f32(self, mat_f32: np.ndarray, vtq_tier: str) -> tuple[bytes, float]:
        """Encode 2D [M, K] (K % 128 == 0) float32 array -> canonical VTQ bytes and SQNR dB."""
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
# Safetensors reader (F32, F16, BF16, F8_E4M3 + block scale)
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
                tensors[k] = (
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


def read_tensor_f32(tensors: dict[str, tuple[Path, int, int, str, list[int]]], name: str) -> np.ndarray:
    entry = tensors[name]
    raw = read_raw_bytes(entry)
    dtype, shape = entry[3], entry[4]
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2")
        u32 = u16.astype(np.uint32) << 16
        return u32.view("<f4").reshape(shape).copy()
    if dtype in ("F8_E4M3", "U8", "I8"):
        arr = E4M3_LUT[np.frombuffer(raw, dtype=np.uint8)].reshape(shape)
        # Apply optional FP8 scale companion (.weight_scale_inv or .scale)
        scale_cands = []
        if name.endswith(".weight"):
            base = name[:-7]
            scale_cands.extend([base + ".weight_scale_inv", base + ".scale"])
        scale_cands.extend([name + "_scale_inv", name + ".scale"])
        for sk in scale_cands:
            if sk in tensors:
                se = tensors[sk]
                sraw = read_raw_bytes(se)
                if se[3] in ("F8_E8M0", "U8", "I8"):
                    sc = UE8M0_LUT[np.frombuffer(sraw, dtype=np.uint8)].reshape(se[4])
                else:
                    sc = read_tensor_f32(tensors, sk)
                if sc.ndim == 0 or sc.size == 1:
                    arr = arr * float(sc.reshape(-1)[0])
                elif arr.ndim == 2 and sc.ndim == 2:
                    br = (arr.shape[0] + sc.shape[0] - 1) // sc.shape[0]
                    bc = (arr.shape[1] + sc.shape[1] - 1) // sc.shape[1]
                    sc_exp = np.repeat(np.repeat(sc, br, axis=0), bc, axis=1)[: arr.shape[0], : arr.shape[1]]
                    arr = arr * sc_exp
                else:
                    arr = arr * sc
                break
        return arr.astype(np.float32, copy=False)
    raise ValueError(f"Unsupported safetensors dtype {dtype!r} on {name}")


# ---------------------------------------------------------------------------
# Hy4.1-flash config + tokenizer KVs
# ---------------------------------------------------------------------------

def default_hy4_is_dsa(l: int) -> bool:
    return (l == 0) or ((l - 1) % 4 == 0)


def parse_hy4_config(cfg_raw: dict[str, Any]) -> dict[str, Any]:
    tc = cfg_raw.get("text_config", cfg_raw) if isinstance(cfg_raw.get("text_config"), dict) else cfg_raw
    n_layer = int(tc.get("num_hidden_layers", 42))
    n_embd = int(tc.get("hidden_size", 3072))
    n_vocab = int(tc.get("vocab_size", 120832))
    ctx_train = int(tc.get("max_position_embeddings", 262144))
    hc_count = int(tc.get("hc_mult", tc.get("hc_expansion_rate", 4)))
    q_lora_rank = int(tc.get("q_lora_rank", 1024))
    kv_lora_rank = int(tc.get("kv_lora_rank", 512))
    qk_nope_dim = int(tc.get("qk_nope_head_dim", 192))
    qk_rope_dim = int(tc.get("qk_rope_head_dim", 64))
    key_len_mla = int(tc.get("qk_head_dim", qk_nope_dim + qk_rope_dim))
    val_len_mla = int(tc.get("v_head_dim", 256))
    n_head_dsa = int(tc.get("num_attention_heads", 32))
    n_head_swa = int(tc.get("swa_num_attention_heads", 64))
    swa_win = int(tc.get("sliding_window", 512))
    rms_eps = float(tc.get("rms_norm_eps", 1e-5))
    rope_base = float(tc.get("rope_theta", 10000000.0))
    rope_base_swa = float(tc.get("swa_rope_theta", 10000.0))
    rp = tc.get("rope_parameters")
    if isinstance(rp, dict):
        if isinstance(rp.get("deepseek_sparse_attention"), dict):
            rope_base = float(rp["deepseek_sparse_attention"].get("rope_theta", rope_base))
        if isinstance(rp.get("sliding_attention"), dict):
            rope_base_swa = float(rp["sliding_attention"].get("rope_theta", rope_base_swa))

    if isinstance(tc.get("swa_pattern"), list) and len(tc["swa_pattern"]) == n_layer:
        swa_pattern = [1 if bool(x) else 0 for x in tc["swa_pattern"]]
    elif isinstance(tc.get("layer_types"), list) and len(tc["layer_types"]) == n_layer:
        swa_pattern = [1 if str(x) == "sliding_attention" else 0 for x in tc["layer_types"]]
    else:
        swa_pattern = [0 if default_hy4_is_dsa(l) else 1 for l in range(n_layer)]
    head_counts = [n_head_swa if swa_pattern[l] else n_head_dsa for l in range(n_layer)]

    idx_heads = int(tc.get("compressed_indexer_num_attention_heads", tc.get("index_n_heads", 16)))
    idx_dim = int(tc.get("compressed_indexer_head_dim", tc.get("index_head_dim", 128)))
    idx_kpool = int(tc.get("compressed_indexer_compress_ratio", tc.get("index_compress_stride", 4)))
    idx_topk = int(tc.get("compressed_indexer_candidate_topk", tc.get("index_topk", 2048)))

    dense_ff = int(tc.get("intermediate_size", 13824))
    leading_dense = int(tc.get("first_k_dense_replace", 1))
    n_expert = int(tc.get("n_routed_experts", tc.get("num_experts", 512)))
    n_expert_used = int(tc.get("num_experts_per_tok", tc.get("moe_topk", 16)))
    moe_latent = int(tc.get("routed_expert_hidden_size", tc.get("moe_latent_size", 1536)))
    expert_ff = int(tc.get("moe_intermediate_size", 1536))
    shared_ff = int(tc.get("shared_intermediate_size", expert_ff))
    routed_scale = float(tc.get("routed_scaling_factor", 3.998))
    expert_weights_norm = 1 if bool(tc.get("norm_topk_prob", True)) else 0
    swiglu_limit = float(tc.get("swiglu_limit", 10.0))

    if isinstance(tc.get("engram_layer_ids"), list):
        ple_layers = [int(v) - 1 for v in tc["engram_layer_ids"] if 0 <= int(v) - 1 < n_layer]
    elif isinstance(tc.get("engram_layers"), list):
        ple_layers = [int(v) for v in tc["engram_layers"] if 0 <= int(v) < n_layer]
    else:
        ple_layers = [l for l in (1, 11, 21, 31) if l < n_layer]
    ple_ngram = int(tc.get("engram_max_ngram_size", 3))
    ple_heads = int(tc.get("engram_n_head_per_ngram", 8))
    ple_dim = int(tc.get("engram_n_embed_per_ngram", 768)) // max(1, ple_heads)
    pad_id = int(tc.get("pad_token_id", cfg_raw.get("pad_token_id", 120002)))
    img_id = int(tc.get("image_token_id", cfg_raw.get("image_token_id", 120120)))
    bos_id = int(tc.get("bos_token_id", cfg_raw.get("bos_token_id", 120000)))
    eos_id = tc.get("eos_token_id", cfg_raw.get("eos_token_id", 120025))
    if isinstance(eos_id, list):
        eos_id = int(eos_id[0]) if eos_id else 120025
    else:
        eos_id = int(eos_id)

    return {
        "n_layer": n_layer, "n_embd": n_embd, "n_vocab": n_vocab, "ctx_train": ctx_train,
        "hc_count": hc_count, "q_lora_rank": q_lora_rank, "kv_lora_rank": kv_lora_rank,
        "qk_nope_dim": qk_nope_dim, "qk_rope_dim": qk_rope_dim, "key_len_mla": key_len_mla,
        "val_len_mla": val_len_mla, "n_head_dsa": n_head_dsa, "n_head_swa": n_head_swa,
        "swa_win": swa_win, "rms_eps": rms_eps, "rope_base": rope_base, "rope_base_swa": rope_base_swa,
        "swa_pattern": swa_pattern, "head_counts": head_counts, "idx_heads": idx_heads,
        "idx_dim": idx_dim, "idx_kpool": idx_kpool, "idx_topk": idx_topk, "dense_ff": dense_ff,
        "leading_dense": leading_dense, "n_expert": n_expert, "n_expert_used": n_expert_used,
        "moe_latent": moe_latent, "expert_ff": expert_ff, "shared_ff": shared_ff,
        "routed_scale": routed_scale, "expert_weights_norm": expert_weights_norm,
        "swiglu_limit": swiglu_limit, "ple_layers": ple_layers, "ple_ngram": ple_ngram,
        "ple_heads": ple_heads, "ple_dim": ple_dim, "pad_id": pad_id, "img_id": img_id,
        "bos_id": bos_id, "eos_id": eos_id,
    }


def build_hy4_metadata_kvs(hp: dict[str, Any], model_name: str, engram_file: str = "", dfly_file: str = "") -> list[tuple[str, int, bytes]]:
    a = "hy_v4_flash."
    kvs = [
        kv_str("general.architecture", "hy_v4_flash"),
        kv_str("general.name", model_name),
        kv_u32("general.alignment", GGUF_ALIGNMENT),
        kv_u32(a + "block_count", hp["n_layer"]),
        kv_u32(a + "embedding_length", hp["n_embd"]),
        kv_u32(a + "context_length", hp["ctx_train"]),
        kv_u32(a + "vocab_size", hp["n_vocab"]),
        kv_u32(a + "hyper_connection.count", hp["hc_count"]),
        kv_u32(a + "attention.q_lora_rank", hp["q_lora_rank"]),
        kv_u32(a + "attention.kv_lora_rank", hp["kv_lora_rank"]),
        kv_u32(a + "rope.dimension_count", hp["qk_rope_dim"]),
        kv_u32(a + "attention.key_length_mla", hp["key_len_mla"]),
        kv_u32(a + "attention.value_length_mla", hp["val_len_mla"]),
        kv_u32(a + "attention.sliding_window", hp["swa_win"]),
        kv_f32(a + "attention.layer_norm_rms_epsilon", hp["rms_eps"]),
        kv_f32(a + "rope.freq_base", hp["rope_base"]),
        kv_f32(a + "rope.freq_base_swa", hp["rope_base_swa"]),
        kv_arr_i32(a + "attention.sliding_window_pattern", hp["swa_pattern"]),
        kv_arr_i32(a + "attention.head_count", hp["head_counts"]),
        kv_u32(a + "attention.indexer.head_count", hp["idx_heads"]),
        kv_u32(a + "attention.indexer.key_length", hp["idx_dim"]),
        kv_u32(a + "attention.indexer.kpool", hp["idx_kpool"]),
        kv_u32(a + "attention.indexer.top_k", hp["idx_topk"]),
        kv_u32(a + "feed_forward_length", hp["dense_ff"]),
        kv_u32(a + "leading_dense_block_count", hp["leading_dense"]),
        kv_u32(a + "expert_count", hp["n_expert"]),
        kv_u32(a + "expert_used_count", hp["n_expert_used"]),
        kv_u32(a + "expert_latent_length", hp["moe_latent"]),
        kv_u32(a + "expert_feed_forward_length", hp["expert_ff"]),
        kv_u32(a + "expert_shared_feed_forward_length", hp["shared_ff"]),
        kv_f32(a + "expert_weights_scale", hp["routed_scale"]),
        kv_u32(a + "expert_weights_norm", hp["expert_weights_norm"]),
        kv_f32(a + "swiglu_clamp_exp", hp["swiglu_limit"]),
        kv_arr_i32(a + "ple.layers", hp["ple_layers"]),
        kv_u32(a + "ple.ngram_size", hp["ple_ngram"]),
        kv_u32(a + "ple.heads_per_ngram", hp["ple_heads"]),
        kv_u32(a + "embedding_length_per_layer_input", hp["ple_dim"]),
        kv_u32(a + "engram.pad_token_id", hp["pad_id"]),
        kv_u32(a + "ple.image_token_id", hp["img_id"]),
    ]
    if engram_file:
        kvs.append(kv_str(a + "engram.file", engram_file))
    if dfly_file:
        kvs.append(kv_str(a + "dfly.file", dfly_file))
    return kvs


def build_hy4_tokenizer_kvs(model_dir: Path, hp: dict[str, Any]) -> list[tuple[str, int, bytes]]:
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
    vocab_size = max(max_id + 1, hp["n_vocab"])
    tokens = [f"<|reserved_{i}|>" for i in range(vocab_size)]
    ttypes = [1] * vocab_size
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
        kv_str("tokenizer.ggml.pre", "hy_v4"),
        kv_arr_str("tokenizer.ggml.tokens", tokens),
        kv_arr_i32("tokenizer.ggml.token_type", ttypes),
        kv_arr_str("tokenizer.ggml.merges", merges),
        kv_u32("tokenizer.ggml.bos_token_id", hp["bos_id"]),
        kv_u32("tokenizer.ggml.eos_token_id", hp["eos_id"]),
        kv_u32("tokenizer.ggml.padding_token_id", hp["pad_id"]),
        kv_u32("tokenizer.ggml.unknown_token_id", hp["pad_id"]),
        kv_bool("tokenizer.ggml.add_bos_token", False),
        kv_bool("tokenizer.ggml.add_space_prefix", False),
    ]


# ---------------------------------------------------------------------------
# Tensor resolution & encoding
# ---------------------------------------------------------------------------

def _pick_key(tensors: dict[str, Any], candidates: list[str], label: str) -> str:
    for c in candidates:
        if c in tensors:
            return c
    raise KeyError(f"Missing required HF tensor for '{label}' (tried: {candidates})")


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
    raise ValueError(f"Unsupported target dtype: {dst_kind}")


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


def write_hy4_engram_sidecar(
    engram_out: Path,
    model_dir: Path,
    tensors: dict[str, tuple[Path, int, int, str, list[int]]],
    hp: dict[str, Any],
    engram_meta_path: str = "",
) -> Path:
    meta_p = Path(engram_meta_path) if engram_meta_path else (model_dir / "engram_meta.json")
    if not meta_p.is_file():
        raise FileNotFoundError(f"Engram sidecar requested, but metadata file not found: {meta_p}")
    em = json.loads(meta_p.read_text(encoding="utf-8"))

    token_map = [int(x) for x in em["token_map"]]
    layer_mults = [int(x) for x in em["layer_multipliers"]]
    head_vocab_sizes = [int(x) for x in em["head_vocab_sizes"]]
    head_offsets = [int(x) for x in em["head_offsets"]]
    ple_layers = [int(x) for x in em.get("ple_layers", hp["ple_layers"])]

    # Locate Engram embedding rows ([N, 96] or per-layer tables to concatenate)
    if "per_layer_token_embd.weight" in tensors:
        tbl = read_tensor_f32(tensors, "per_layer_token_embd.weight")
    elif "engram_embeddings.weight" in tensors:
        tbl = read_tensor_f32(tensors, "engram_embeddings.weight")
    else:
        parts = []
        for l in ple_layers:
            for pfx in ("model.language_model.layers.", "model.layers.", "layers.", "blk."):
                for suf in ("engram_embeddings.weight", "engram.multi_head_embedding.weight", "engram.embeddings.weight"):
                    k = f"{pfx}{l}.{suf}"
                    if k in tensors:
                        parts.append(read_tensor_f32(tensors, k))
                        break
        if not parts:
            raise KeyError("Could not find Engram embedding table tensor(s) in HF safetensors")
        tbl = np.concatenate(parts, axis=0)

    if tbl.ndim != 2 or tbl.shape[1] != hp["ple_dim"]:
        raise ValueError(f"Engram table must be [N, {hp['ple_dim']}], got {list(tbl.shape)}")

    q8_bytes = quantize_q8_0(tbl)
    a = "hy_v4_flash."
    ekvs = [
        kv_str("general.architecture", "hy_v4_flash"),
        kv_str("general.name", f"{model_dir.name}-Engram-Q8_0"),
        kv_u32("general.alignment", GGUF_ALIGNMENT),
        kv_arr_i32(a + "engram.token_map", token_map),
        kv_u32(a + "engram.pad_token_id", int(em.get("pad_token_id", hp["pad_id"]))),
        kv_u32(a + "ple.image_token_id", int(em.get("image_token_id", hp["img_id"]))),
        kv_arr_i32(a + "ple.layers", ple_layers),
        kv_arr_i64(a + "ple.layer_multipliers", layer_mults),
        kv_arr_i64(a + "ple.head_vocab_sizes", head_vocab_sizes),
        kv_arr_i64(a + "ple.head_offsets", head_offsets),
    ]
    etensors = [{
        "name": "per_layer_token_embd.weight",
        "ne": gguf_ne_from_shape(tbl.shape),  # [96, N]
        "gtype": GGML_Q8_0,
        "data": q8_bytes,
    }]
    write_gguf_file(engram_out, ekvs, etensors)
    return engram_out


def convert_hy4_flash(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    model_dir = Path(args.hf_dir)
    out_path = Path(args.out_gguf)

    cfg_raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    hp = parse_hy4_config(cfg_raw)
    tensors = load_safetensors_index(model_dir)

    expert_type = args.expert_type
    expert_down_type = args.expert_down_type or expert_type
    if expert_down_type != expert_type:
        raise ValueError(
            f"Mixed routed-expert tiers (--expert-type {expert_type} vs --expert-down-type {expert_down_type}) "
            "are not supported by Hy4Engine (gate/up/down must share one uniform tier)."
        )
    need_vtq = (expert_type in VTQ_TYPES) or (args.dense_ffn_type in VTQ_TYPES)
    vtq_enc = VtqEncoder(
        backend=args.backend, lib_path=args.lib, device=args.device, vtq_codec_path=args.vtq_codec
    ) if need_vtq else None

    if "model.language_model.embed_tokens.weight" in tensors:
        pfx = "model.language_model."
    elif "model.embed_tokens.weight" in tensors:
        pfx = "model."
    else:
        pfx = ""

    encoded: list[dict[str, Any]] = []
    sqnr_acc: list[float] = []

    def emit(gguf_name: str, arr: np.ndarray, dst_kind: str) -> None:
        gtype, blob, sqnr = encode_array(arr, dst_kind, vtq_enc)
        if sqnr is not None:
            sqnr_acc.append(sqnr)
        encoded.append({"name": gguf_name, "ne": gguf_ne_from_shape(arr.shape), "gtype": gtype, "data": blob})

    def emit_from(hf_cands: list[str], gguf_name: str, dst_kind: str) -> None:
        k = _pick_key(tensors, hf_cands, gguf_name)
        emit(gguf_name, read_tensor_f32(tensors, k), dst_kind)

    # 1) Global tensors
    emit_from([pfx + "embed_tokens.weight", "token_embd.weight"], "token_embd.weight", args.embd_type)
    emit_from(["lm_head.weight", pfx + "lm_head.weight", "output.weight"], "output.weight", args.head_type)
    emit_from([pfx + "norm.weight", "output_norm.weight"], "output_norm.weight", "F32")
    emit_from([pfx + "output_hc_fn.weight", pfx + "hc_head.fn.weight", "output_hc_fn.weight"], "output_hc_fn.weight", "F32")
    emit_from([pfx + "output_hc_base.weight", pfx + "hc_head.base.weight", "output_hc_base.weight"], "output_hc_base.weight", "F32")
    emit_from([pfx + "output_hc_scale.weight", pfx + "hc_head.scale.weight", "output_hc_scale.weight"], "output_hc_scale.weight", "F32")

    engram_set = set(hp["ple_layers"])
    dense_type = args.dense_type

    # 2) Per-layer tensors
    for l in range(hp["n_layer"]):
        lp = f"{pfx}layers.{l}."
        bp = f"blk.{l}."
        is_dsa = (hp["swa_pattern"][l] == 0)
        is_dense = (l < hp["leading_dense"])
        n_heads_l = hp["head_counts"][l]

        # iHC (F32)
        for role, alt in (
            ("hc_attn_fn", "hc_attn.fn"), ("hc_attn_base", "hc_attn.base"), ("hc_attn_scale", "hc_attn.scale"),
            ("hc_ffn_fn", "hc_ffn.fn"), ("hc_ffn_base", "hc_ffn.base"), ("hc_ffn_scale", "hc_ffn.scale"),
        ):
            emit_from([f"{lp}{role}.weight", f"{lp}{alt}.weight", f"{bp}{role}.weight"], f"{bp}{role}.weight", "F32")

        # Norms & sinks (F32)
        emit_from([lp + "input_layernorm.weight", bp + "attn_norm.weight"], bp + "attn_norm.weight", "F32")
        emit_from([lp + "post_attention_layernorm.weight", bp + "post_attention_norm.weight"], bp + "post_attention_norm.weight", "F32")
        emit_from([lp + "pre_feedforward_layernorm.weight", lp + "ffn_norm.weight", bp + "ffn_norm.weight"], bp + "ffn_norm.weight", "F32")
        emit_from([lp + "post_feedforward_layernorm.weight", lp + "post_ffw_norm.weight", bp + "post_ffw_norm.weight"], bp + "post_ffw_norm.weight", "F32")
        emit_from([lp + "self_attn.q_a_layernorm.weight", bp + "attn_q_a_norm.weight"], bp + "attn_q_a_norm.weight", "F32")
        emit_from([lp + "self_attn.kv_a_layernorm.weight", bp + "attn_kv_a_norm.weight"], bp + "attn_kv_a_norm.weight", "F32")
        emit_from([lp + "self_attn.sinks", lp + "self_attn.attn_sinks.weight", bp + "attn_sinks.weight"], bp + "attn_sinks.weight", "F32")

        # Hybrid Gated-MLA linears
        emit_from([lp + "self_attn.q_a_proj.weight", bp + "attn_q_a.weight"], bp + "attn_q_a.weight", dense_type)
        emit_from([lp + "self_attn.q_b_proj.weight", bp + "attn_q_b.weight"], bp + "attn_q_b.weight", dense_type)
        emit_from([lp + "self_attn.kv_a_proj_with_mqa.weight", bp + "attn_kv_a_mqa.weight"], bp + "attn_kv_a_mqa.weight", dense_type)

        # attn_k_b / attn_v_b (always Q8_0 for Hy4Engine force_q8p=true fast path; supports split or fused kv_b_proj)
        kb_cands = [lp + "self_attn.k_b_proj.weight", bp + "attn_k_b.weight"]
        vb_cands = [lp + "self_attn.v_b_proj.weight", bp + "attn_v_b.weight"]
        if any(c in tensors for c in kb_cands) and any(c in tensors for c in vb_cands):
            emit_from(kb_cands, bp + "attn_k_b.weight", "Q8_0")
            emit_from(vb_cands, bp + "attn_v_b.weight", "Q8_0")
        elif (lp + "self_attn.kv_b_proj.weight") in tensors:
            kv_b = read_tensor_f32(tensors, lp + "self_attn.kv_b_proj.weight")
            nope = hp["qk_nope_dim"]
            vdim = hp["val_len_mla"]
            kv_rank = hp["kv_lora_rank"]
            kv_b3 = kv_b.reshape(n_heads_l, nope + vdim, kv_rank)
            k_b = np.ascontiguousarray(kv_b3[:, :nope, :].transpose(0, 2, 1)).reshape(n_heads_l * kv_rank, nope)
            v_b = np.ascontiguousarray(kv_b3[:, nope:, :]).reshape(n_heads_l * vdim, kv_rank)
            emit(bp + "attn_k_b.weight", k_b, "Q8_0")
            emit(bp + "attn_v_b.weight", v_b, "Q8_0")
        else:
            raise KeyError(f"Missing attn_k_b/attn_v_b or self_attn.kv_b_proj.weight at layer {l}")

        emit_from([lp + "self_attn.gate_proj.weight", lp + "self_attn.qkv_gate.weight", bp + "attn_gate.weight"], bp + "attn_gate.weight", dense_type)
        emit_from([lp + "self_attn.o_proj.weight", bp + "attn_output.weight"], bp + "attn_output.weight", dense_type)

        # Compressed DSA Indexer
        if is_dsa:
            emit_from([lp + "self_attn.indexer.wq_b.weight", lp + "self_attn.indexer.q_b_proj.weight", bp + "indexer.attn_q_b.weight"], bp + "indexer.attn_q_b.weight", dense_type)
            emit_from([lp + "self_attn.indexer.wk.weight", lp + "self_attn.indexer.k_proj.weight", bp + "indexer.attn_k.weight"], bp + "indexer.attn_k.weight", dense_type)
            emit_from([lp + "self_attn.indexer.k_norm.weight", bp + "indexer.k_norm.weight"], bp + "indexer.k_norm.weight", "F32")
            emit_from([lp + "self_attn.indexer.weights_proj.weight", lp + "self_attn.indexer.proj.weight", bp + "indexer.proj.weight"], bp + "indexer.proj.weight", "F32")
            for role, alt in (
                ("indexer_compressor_value", "self_attn.indexer.compressor.value_proj"),
                ("indexer_compressor_gate", "self_attn.indexer.compressor.gate_proj"),
                ("indexer_compressor_ape", "self_attn.indexer.compressor.ape"),
                ("indexer_compressor_norm", "self_attn.indexer.compressor.norm"),
            ):
                emit_from([f"{lp}{alt}.weight", f"{lp}{role}.weight", f"{bp}{role}.weight"], f"{bp}{role}.weight", "F32")

        # Engram GPU projection weights
        if l in engram_set:
            emit_from([lp + "engram.lookup_norm.weight", lp + "engram_lookup_norm.weight", bp + "engram_lookup_norm.weight"], bp + "engram_lookup_norm.weight", "F32")
            emit_from([lp + "engram.kv_proj.weight", lp + "engram_kv.weight", bp + "engram_kv.weight"], bp + "engram_kv.weight", dense_type)
            emit_from([lp + "engram.kv_b_proj.weight", lp + "engram_kv_b.weight", bp + "engram_kv_b.weight"], bp + "engram_kv_b.weight", "F32")
            emit_from([lp + "engram.gate.weight", lp + "engram_gate.weight", bp + "engram_gate.weight"], bp + "engram_gate.weight", "F32")
            emit_from([lp + "engram.pre_gamma.weight", lp + "engram_pre_gamma.weight", bp + "engram_pre_gamma.weight"], bp + "engram_pre_gamma.weight", "F32")
            emit_from([lp + "engram.hc_scale.weight", lp + "engram_hc_scale.weight", bp + "engram_hc_scale.weight"], bp + "engram_hc_scale.weight", "F32")

        # Dense MLP vs LatentMoE
        if is_dense:
            emit_from([lp + "mlp.gate_proj.weight", bp + "ffn_gate.weight"], bp + "ffn_gate.weight", args.dense_ffn_type)
            emit_from([lp + "mlp.up_proj.weight", bp + "ffn_up.weight"], bp + "ffn_up.weight", args.dense_ffn_type)
            emit_from([lp + "mlp.down_proj.weight", bp + "ffn_down.weight"], bp + "ffn_down.weight", args.dense_ffn_type)
        else:
            emit_from([lp + "mlp.gate.weight", bp + "ffn_gate_inp.weight"], bp + "ffn_gate_inp.weight", "F32")
            emit_from([lp + "mlp.gate.e_score_correction_bias", lp + "mlp.gate.bias", bp + "exp_probs_b.bias"], bp + "exp_probs_b.bias", "F32")
            emit_from([lp + "mlp.routed_down_proj.weight", lp + "mlp.latent_down_proj.weight", bp + "ffn_routed_down.weight"], bp + "ffn_routed_down.weight", dense_type)
            emit_from([lp + "mlp.routed_up_proj.weight", lp + "mlp.latent_up_proj.weight", bp + "ffn_routed_up.weight"], bp + "ffn_routed_up.weight", dense_type)
            emit_from([lp + "mlp.shared_experts.gate_proj.weight", bp + "ffn_gate_shexp.weight"], bp + "ffn_gate_shexp.weight", dense_type)
            emit_from([lp + "mlp.shared_experts.up_proj.weight", bp + "ffn_up_shexp.weight"], bp + "ffn_up_shexp.weight", dense_type)
            emit_from([lp + "mlp.shared_experts.down_proj.weight", bp + "ffn_down_shexp.weight"], bp + "ffn_down_shexp.weight", dense_type)

            # 3D stacked routed experts: [n_expert, out_dim, in_dim] -> GGUF ne = [in_dim, out_dim, n_expert]
            n_exp = hp["n_expert"]
            for grole, hf_proj, dst_tier, exp_out, exp_in in (
                ("ffn_gate_exps", "gate_proj", expert_type, hp["expert_ff"], hp["moe_latent"]),
                ("ffn_up_exps",   "up_proj",   expert_type, hp["expert_ff"], hp["moe_latent"]),
                ("ffn_down_exps", "down_proj", expert_down_type, hp["moe_latent"], hp["expert_ff"]),
            ):
                stacked_cands = [f"{lp}mlp.experts.{hf_proj}.weight", f"{bp}{grole}.weight"]
                stacked_key = next((c for c in stacked_cands if c in tensors), None)
                chunks = bytearray()
                gtype_out = 0
                if stacked_key is not None:
                    arr3 = read_tensor_f32(tensors, stacked_key)
                    if list(arr3.shape) != [n_exp, exp_out, exp_in]:
                        raise ValueError(f"{stacked_key} shape {list(arr3.shape)} != [{n_exp}, {exp_out}, {exp_in}]")
                    for e in range(n_exp):
                        gt, b, sq = encode_array(arr3[e], dst_tier, vtq_enc)
                        gtype_out = gt
                        if sq is not None:
                            sqnr_acc.append(sq)
                        chunks += b
                else:
                    for e in range(n_exp):
                        ek = _pick_key(tensors, [f"{lp}mlp.experts.{e}.{hf_proj}.weight"], f"{bp}{grole}[{e}]")
                        mat = read_tensor_f32(tensors, ek)
                        if list(mat.shape) != [exp_out, exp_in]:
                            raise ValueError(f"{ek} shape {list(mat.shape)} != [{exp_out}, {exp_in}]")
                        gt, b, sq = encode_array(mat, dst_tier, vtq_enc)
                        gtype_out = gt
                        if sq is not None:
                            sqnr_acc.append(sq)
                        chunks += b
                encoded.append({
                    "name": f"{bp}{grole}.weight",
                    "ne": [exp_in, exp_out, n_exp],
                    "gtype": gtype_out,
                    "data": bytes(chunks),
                })

    engram_file = Path(args.engram_out).name if args.engram_out else args.engram_file
    base_kvs = build_hy4_metadata_kvs(hp, args.name or model_dir.name, engram_file=engram_file, dfly_file=args.dfly_file)
    tok_kvs = build_hy4_tokenizer_kvs(model_dir, hp)

    split_bytes = int(args.split_max_gb * (1024 ** 3)) if args.split_max_gb > 0 else 0
    written_paths = split_and_write_gguf(out_path, base_kvs, tok_kvs, encoded, split_bytes)

    engram_written = None
    if args.engram_out:
        engram_written = write_hy4_engram_sidecar(Path(args.engram_out), model_dir, tensors, hp, args.engram_meta)

    dt = time.time() - t0
    avg_sqnr = float(np.mean(sqnr_acc)) if sqnr_acc else 0.0
    print(
        f"[Hy4-VTQ] Done in {dt:.2f}s | backend={vtq_enc.mode if vtq_enc else 'none'} | "
        f"tensors={len(encoded)} | shards={len(written_paths)} | avg_vtq_sqnr={avg_sqnr:.2f} dB",
        flush=True,
    )
    return {
        "core_paths": written_paths,
        "engram_path": engram_written,
        "tensor_count": len(encoded),
        "avg_sqnr_db": avg_sqnr,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Direct HF Hy4.1-flash Safetensors -> CUDAXceed VTQ 1.0 GGUF v3 Converter")
    ap.add_argument("hf_dir", help="Input HuggingFace Hy4.1-flash directory (config.json + *.safetensors)")
    ap.add_argument("out_gguf", help="Output GGUF path (or stem when --split-max-gb triggers multi-shard output)")
    ap.add_argument("--name", default="", help="Override general.name metadata")
    ap.add_argument("--backend", default="auto", choices=("auto", "gpu", "cpu"), help="VTQ encoder backend")
    ap.add_argument("--lib", "--dll", dest="lib", default="", help="Path to libvtq_encoder.so / vtq_encoder.dll")
    ap.add_argument("--vtq-codec", default="", help="Optional path to reference vtq_codec.py for CPU backend")
    ap.add_argument("--device", type=int, default=0, help="CUDA device ID when using GPU encoder")
    ap.add_argument("--expert-type", default="VTQ_T3", choices=list(VTQ_TYPES.keys()) + ["Q8_0"], help="Routed expert quantization tier")
    ap.add_argument("--expert-down-type", default="", choices=[""] + list(VTQ_TYPES.keys()) + ["Q8_0"], help="Optional separate tier for ffn_down_exps")
    ap.add_argument("--dense-type", default="Q8_0", choices=("Q8_0", "BF16", "F16"), help="Dense attention/shared/latent linear format")
    ap.add_argument("--dense-ffn-type", default="Q8_0", choices=("Q8_0", "BF16", "F16") + tuple(VTQ_TYPES.keys()), help="Leading dense MLP format")
    ap.add_argument("--embd-type", default="Q8_0", choices=("Q8_0", "BF16", "F16"), help="token_embd.weight format")
    ap.add_argument("--head-type", default="BF16", choices=("BF16", "Q8_0", "F16"), help="output.weight format (BF16 preferred by Hy4Engine)")
    ap.add_argument("--split-max-gb", type=float, default=0.0, help="Split output GGUF into shards <= N GiB (0 = single file)")
    ap.add_argument("--engram-out", default="", help="Optional output path for Q8_0 Engram sidecar GGUF")
    ap.add_argument("--engram-meta", default="", help="Optional engram_meta.json path for --engram-out")
    ap.add_argument("--engram-file", default="", help="Optional hy_v4_flash.engram.file metadata value")
    ap.add_argument("--dfly-file", default="", help="Optional hy_v4_flash.dfly.file metadata value")
    args = ap.parse_args(argv)
    convert_hy4_flash(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
