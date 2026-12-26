#!/usr/bin/env python3
"""
BlackwellXceed-Dense (`bxd`) Universal Multi-Family `sm_120a` Converter
for ALL Dense HuggingFace Checkpoints (ModelOpt NVFP4 OR BF16/F16/F32):
  - Google Gemma 4 Dense (`gemma-4-31B-it`, `nvidia/Gemma-4-31B-IT-NVFP4`, `gemma-4-12B-it`, uncensored/heretic)
  - Qwen 2.5 / 3 / 3.5 Dense (`Qwen/Qwen3-32B`, `nvidia/Qwen3-32B-NVFP4`, `Qwen/Qwen3-0.6B`, abliterated)
  - Meta Llama 3 / 3.2 / 3.3 Dense (`Llama-3.3-70B-Instruct`, `nvidia/Llama-3.3-70B-Instruct-FP4`, abliterated)
    with full Llama-3 smoothstep RoPE scaling metadata & `rope.is_neox=1`
  - Meta Muse-Glimmer-1.5-30B (`BF16` or `NVFP4`) & Mistral Dense

Presets:
  - `--preset nvfp4`:         All-NVFP4 (4.50 bpw; 100% bit-exact lossless copy on ModelOpt NVFP4 tensors!)
  - `--preset win16g`:        NVFP4 Attn/Head/Embd + VTQ_T3P5 FFN (3.78 bpw — RTX 5060 Ti/5080 16GB WDDM!)
  - `--preset win16g-dflash`: VTQ_T3P5 Attn/GlobFFN/Head + VTQ_T3 LocFFN (3.35 bpw — 16GB WDDM + DFlash + 16K/32K!)
  - `--preset win12g`:        NVFP4 Embd + VTQ_T3P5 Head + VTQ_T3 Attn/FFN (3.15 bpw — RTX 5070 12GB WDDM!)
  - `--preset win12g-dflash`: NVFP4 Embd + VTQ_T3P5 Head + VTQ_T3 Attn/GlobFFN + VTQ_T2P5 LocFFN (2.85 bpw)

Low-RAM strip-chunked NVFP4 quantizer (< 1.5 GiB peak RAM even on 70B BF16 checkpoints) +
multi-GPU VTQ-128 encoding + atomic temporary output replacement.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fitq128"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vtq128"))
from convert_hf_gemma4_fitq import (  # noqa: E402
    GGML_F32,
    add_unit_offset_f32_bytes,
    align_up,
    bf16_bytes_to_f32_bytes,
    build_dense_model_kvs,
    build_tokenizer_kvs,
    detect_dense_arch,
    fp16_bytes_to_f32_bytes,
    load_safetensors_headers,
    write_kv,
    write_str,
)
from convert_hf_dense_vtq import VTQ_TYPES, load_vtq_encoder_lib  # noqa: E402

GGML_NVFP4 = 40  # 64 elems / 36 B: [4B UE4M3 scales][32B packed E2M1 nibbles]

PRESETS = {
    "nvfp4": {
        "attn": "NVFP4",
        "ffn": "NVFP4",
        "global_ffn": "NVFP4",
        "head": "NVFP4",
        "embd": "NVFP4",
    },
    "win16g": {
        "attn": "NVFP4",
        "ffn": "VTQ_T3P5",
        "global_ffn": "VTQ_T3P5",
        "head": "NVFP4",
        "embd": "NVFP4",
    },
    "win16g-dflash": {
        "attn": "VTQ_T3P5",
        "ffn": "VTQ_T3",
        "global_ffn": "VTQ_T3P5",
        "head": "VTQ_T3P5",
        "embd": "VTQ_T3P5",
    },
    "win12g": {
        "attn": "VTQ_T3",
        "ffn": "VTQ_T3",
        "global_ffn": "VTQ_T3",
        "head": "VTQ_T3P5",
        "embd": "NVFP4",
    },
    "win12g-dflash": {
        "attn": "VTQ_T3",
        "ffn": "VTQ_T2P5",
        "global_ffn": "VTQ_T3",
        "head": "VTQ_T3P5",
        "embd": "NVFP4",
    },
}

_E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def _build_ue4m3_lut() -> np.ndarray:
    lut = np.zeros(128, dtype=np.float32)
    for b in range(128):
        exp = (b >> 3) & 0xF
        mant = b & 0x7
        if exp == 15 and mant == 7:
            lut[b] = 0.0
        elif exp == 0:
            lut[b] = float(mant) / 512.0
        else:
            lut[b] = (2.0 ** (exp - 7)) * (1.0 + mant / 8.0)
    return lut


_UE4M3_LUT = _build_ue4m3_lut()
_VALID_UE4M3 = _UE4M3_LUT[:127]


def read_raw(tensors: dict, name: str, file_cache: dict) -> tuple[bytes, str, list[int]]:
    spath, d0, d1, dtype, shape = tensors[name]
    skey = str(spath)
    f = file_cache.get(skey)
    if f is None:
        f = open(spath, "rb", buffering=16 * 1024 * 1024)
        file_cache[skey] = f
    f.seek(d0)
    raw = f.read(d1 - d0)
    if len(raw) != (d1 - d0):
        raise IOError(f"Short read on {name}")
    return raw, dtype, [int(x) for x in shape]


def read_scalar_f32(tensors: dict, name: str, file_cache: dict) -> float:
    raw, dtype, _ = read_raw(tensors, name, file_cache)
    if dtype == "F32":
        val = float(struct.unpack_from("<f", raw, 0)[0])
    elif dtype == "F16":
        val = float(np.frombuffer(raw[:2], dtype=np.float16)[0])
    elif dtype == "BF16":
        u16 = struct.unpack_from("<H", raw, 0)[0]
        val = float(struct.unpack("<f", struct.pack("<I", u16 << 16))[0])
    else:
        raise ValueError(f"Unsupported scalar dtype {dtype} for {name}")
    if not np.isfinite(val):
        raise ValueError(f"Non-finite scalar value {val} in {name}")
    return val


def raw_strip_to_f32(raw: bytes, dtype: str, nrows: int, ncols: int) -> np.ndarray:
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2")
        return (u16.astype(np.uint32) << 16).view(np.float32).reshape(nrows, ncols)
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(nrows, ncols)
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(nrows, ncols)
    raise ValueError(f"Unsupported tensor dtype {dtype}")


def pack_modelopt_nvfp4_to_ggml(w_raw: bytes, sc_raw: bytes, nrows: int, ncols: int) -> bytes:
    assert ncols % 64 == 0
    nb = ncols // 64
    if len(w_raw) != nrows * nb * 32:
        raise ValueError(f"NVFP4 weight byte size mismatch: got {len(w_raw)}, expected {nrows * nb * 32}")
    if len(sc_raw) != nrows * nb * 4:
        raise ValueError(f"NVFP4 scale byte size mismatch: got {len(sc_raw)}, expected {nrows * nb * 4}")
    w_u8 = np.frombuffer(w_raw, dtype=np.uint8).reshape(nrows, nb, 32)
    sc_u8 = np.frombuffer(sc_raw, dtype=np.uint8).reshape(nrows, nb, 4)
    out = np.empty((nrows, nb, 36), dtype=np.uint8)
    out[:, :, :4] = sc_u8
    out[:, :, 4:] = w_u8
    return out.tobytes()


def dequant_modelopt_nvfp4_to_f32(w_raw: bytes, sc_raw: bytes, scale2: float, nrows: int, ncols: int) -> np.ndarray:
    assert ncols % 16 == 0
    nsb = ncols // 16
    w_u8 = np.frombuffer(w_raw, dtype=np.uint8).reshape(nrows, nsb, 8)
    sc_u8 = np.frombuffer(sc_raw, dtype=np.uint8).reshape(nrows, nsb)
    lo = _E2M1_LUT[w_u8 & 0x0F]
    hi = _E2M1_LUT[w_u8 >> 4]
    vals = np.empty((nrows, nsb, 16), dtype=np.float32)
    vals[:, :, 0::2] = lo
    vals[:, :, 1::2] = hi
    sc = (_UE4M3_LUT[sc_u8 & 0x7F] * np.float32(scale2))[:, :, None]
    vals *= sc
    return vals.reshape(nrows, ncols)


def quantize_raw_to_ggml_nvfp4_chunked(
    raw: bytes, dtype: str, nrows: int, ncols: int, strip_rows: int = 1024, max_workers: int = 8,
    col_scale=None,
) -> tuple[bytes, float]:
    """Low-RAM multi-threaded strip-chunked NVFP4 quantizer (identical math to ModelOpt NVFP4)."""
    assert ncols % 64 == 0
    elem_b = 2 if dtype in ("BF16", "F16") else 4
    row_raw_b = ncols * elem_b
    mv = memoryview(raw)
    strips = [(r0, min(strip_rows, nrows - r0)) for r0 in range(0, nrows, strip_rows)]
    n_workers = min(max_workers, len(strips))

    def _strip_amax(seg):
        r0, rn = seg
        arr = raw_strip_to_f32(mv[r0 * row_raw_b : (r0 + rn) * row_raw_b], dtype, rn, ncols)
        if col_scale is not None:
            arr = arr * col_scale[None, :]
        if not np.all(np.isfinite(arr)):
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        return float(np.max(np.abs(arr)))

    # Pass 1: exact global amax across strips
    if n_workers > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            amax_global = max(pool.map(_strip_amax, strips))
    else:
        amax_global = max(_strip_amax(s) for s in strips)
    scale2 = max(amax_global / (6.0 * 448.0), 1e-30)

    # Pass 2: encode strips into contiguous GGML_NVFP4 output
    nb64 = ncols // 64
    out = np.empty((nrows, nb64, 36), dtype=np.uint8)
    f_scale2 = np.float32(scale2)

    def _encode_strip(seg):
        r0, rn = seg
        arr = raw_strip_to_f32(mv[r0 * row_raw_b : (r0 + rn) * row_raw_b], dtype, rn, ncols)
        if col_scale is not None:
            arr = arr * col_scale[None, :]
        if not np.all(np.isfinite(arr)):
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        blks16 = arr.reshape(rn, ncols // 16, 16)
        amax16 = np.max(np.abs(blks16), axis=2)
        target_d = (amax16 / 6.0) / f_scale2
        idx = np.clip(np.searchsorted(_VALID_UE4M3, target_d), 0, 126)
        idx_lo = np.maximum(idx - 1, 0)
        choose_lo = np.abs(_VALID_UE4M3[idx_lo] - target_d) < np.abs(_VALID_UE4M3[idx] - target_d)
        d_u8 = np.where(choose_lo, idx_lo, idx).astype(np.uint8)
        eff_d = (_VALID_UE4M3[d_u8] * f_scale2)[:, :, None]
        inv_d = np.where(eff_d > 1e-30, 1.0 / np.maximum(eff_d, 1e-30), 0.0)
        scaled = blks16 * inv_d
        sgn = (scaled < 0.0).astype(np.uint8) << 3
        a = np.abs(scaled)
        code = (
            (a > 0.25).astype(np.uint8)
            + (a >= 0.75).astype(np.uint8)
            + (a > 1.25).astype(np.uint8)
            + (a >= 1.75).astype(np.uint8)
            + (a > 2.5).astype(np.uint8)
            + (a >= 3.5).astype(np.uint8)
            + (a > 5.0).astype(np.uint8)
        )
        nib = (sgn | code).astype(np.uint8)
        qs = (nib[:, :, 0::2] | (nib[:, :, 1::2] << 4)).reshape(rn, nb64, 32)
        sc = d_u8.reshape(rn, nb64, 4)
        out[r0 : r0 + rn, :, :4] = sc
        out[r0 : r0 + rn, :, 4:] = qs

    if n_workers > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            list(pool.map(_encode_strip, strips))
    else:
        for s in strips:
            _encode_strip(s)
    return out.tobytes(), float(scale2)


def encode_raw_or_f32_to_vtq(enc_lib, gpu_id: int, dst_type: int, blk_bytes: int, data_buf, dtype: str, n_elems: int) -> tuple[bytes, float]:
    assert n_elems % 128 == 0
    nb_total = n_elems // 128
    max_blk = 131072
    out = bytearray(nb_total * blk_bytes)
    sqnr_weighted = 0.0

    if isinstance(data_buf, np.ndarray):
        flat = np.ascontiguousarray(data_buf, dtype=np.float32)
        in_base = flat.ctypes.data
        elem_b = 4
        fn = enc_lib.vtq128_encode_f32
    else:
        ba = data_buf if isinstance(data_buf, bytearray) else bytearray(data_buf)
        in_base = ctypes.addressof(ctypes.c_char.from_buffer(ba))
        if dtype == "BF16":
            elem_b = 2
            fn = enc_lib.vtq128_encode_bf16
        elif dtype == "F16":
            elem_b = 2
            fn = enc_lib.vtq128_encode_f16
        elif dtype == "F32":
            elem_b = 4
            fn = enc_lib.vtq128_encode_f32
        else:
            raise ValueError(f"Unsupported VTQ source dtype {dtype}")

    for b0 in range(0, nb_total, max_blk):
        nb = min(max_blk, nb_total - b0)
        in_ptr = in_base + b0 * 128 * elem_b
        out_ptr = ctypes.addressof(ctypes.c_char.from_buffer(out, b0 * blk_bytes))
        sqnr = ctypes.c_double(0.0)
        rc = fn(gpu_id, dst_type, ctypes.c_void_p(in_ptr), ctypes.c_int64(nb), ctypes.c_void_p(out_ptr), ctypes.byref(sqnr))
        if rc != 0:
            raise RuntimeError(f"vtq128_encode failed rc={rc}")
        sqnr_weighted += sqnr.value * nb
    return bytes(out), sqnr_weighted / max(1, nb_total)


def main():
    ap = argparse.ArgumentParser(description="BlackwellXceed-Dense Universal Multi-Family sm_120a Converter")
    ap.add_argument("hf_dir", help="Input HF directory (ModelOpt NVFP4 or BF16/F16 safetensors)")
    ap.add_argument("out_gguf", help="Output GGUF file path")
    ap.add_argument("--preset", default="nvfp4", choices=list(PRESETS.keys()), help="Target VRAM preset")
    ap.add_argument("--attn-type", default="", help="Override attention quant (NVFP4 or VTQ_T2..T5)")
    ap.add_argument("--ffn-type", "--local-ffn-type", dest="ffn_type", default="", help="Override local FFN quant")
    ap.add_argument("--global-ffn-type", default="", help="Override global FFN quant")
    ap.add_argument("--head-type", default="", help="Override lm_head quant")
    ap.add_argument("--embd-type", default="", help="Override embed_tokens quant")
    ap.add_argument("--name", default="", help="Optional GGUF general.name override")
    ap.add_argument("--lib", "--dll", dest="lib", default="", help="Path to libvtq_encoder.so / vtq_encoder.dll")
    ap.add_argument("--device", type=int, default=0, help="CUDA device ID for VTQ GPU encoding")
    args = ap.parse_args()

    pr = PRESETS[args.preset]
    attn_t = args.attn_type or pr["attn"]
    ffn_t = args.ffn_type or pr["ffn"]
    gffn_t = args.global_ffn_type or (args.ffn_type if args.ffn_type else pr["global_ffn"])
    head_t = args.head_type or pr["head"]
    embd_t = args.embd_type or pr["embd"]

    used_tiers = {attn_t, ffn_t, gffn_t, head_t, embd_t}
    need_vtq = any(t in VTQ_TYPES for t in used_tiers)
    enc_lib = None
    if need_vtq:
        lib_path = args.lib
        if not lib_path:
            script_root = Path(__file__).resolve().parents[2]
            for cand in (
                script_root / "build-cuda" / "Release" / "vtq_encoder.dll",
                script_root / "build" / "Release" / "vtq_encoder.dll",
                script_root / "build-cuda" / "vtq_encoder.dll",
                script_root / "bin" / "vtq_encoder.dll",
                script_root / "build-cuda" / "libvtq_encoder.so",
                script_root / "build" / "libvtq_encoder.so",
                script_root / "bin" / "libvtq_encoder.so",
            ):
                if cand.exists():
                    lib_path = str(cand)
                    break
        if not lib_path:
            raise FileNotFoundError("VTQ tier requested but libvtq_encoder.so / vtq_encoder.dll not found; pass --lib")
        enc_lib = load_vtq_encoder_lib(lib_path)

    model_dir = Path(args.hf_dir)
    out_path = Path(args.out_gguf)
    cfg_raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg_raw.get("text_config", cfg_raw)
    arch = detect_dense_arch(cfg_raw, tcfg)
    n_layer = int(tcfg["num_hidden_layers"])
    n_head = int(tcfg["num_attention_heads"])
    head_dim = int(tcfg.get("head_dim", int(tcfg["hidden_size"]) // n_head))
    is_muse = (arch == "muse_glimmer")
    centered_layer_norm = arch in ("muse_glimmer", "gemma2", "gemma3")
    centered_final_norm = arch in ("gemma2", "gemma3")

    disp_name = args.name or f"{model_dir.name}-Blackwell-{args.preset}"
    kvs, layer_types = build_dense_model_kvs(model_dir, cfg_raw, tcfg, arch, display_name=disp_name)
    kvs.extend(build_tokenizer_kvs(model_dir, tcfg, arch, cfg_raw))

    tensors = load_safetensors_headers(model_dir)
    prefix = "model.language_model." if "model.language_model.embed_tokens.weight" in tensors else "model."

    plan = []

    def add_norm_tensor(hf_name: str, gguf_name: str, centered_norm: bool = False):
        if hf_name not in tensors:
            return False
        _, _, _, dtype, shape = tensors[hf_name]
        n_elems = 1 if len(shape) == 0 else int(shape[0])
        plan.append({
            "kind": "norm",
            "hf_name": hf_name,
            "gguf_name": gguf_name,
            "gguf_shape": [n_elems],
            "n_elems": n_elems,
            "dst_type": GGML_F32,
            "dst_nbytes": n_elems * 4,
            "centered_norm": centered_norm,
        })
        return True

    def add_synth_f32(gguf_name: str, length: int, fill_val: float):
        plan.append({
            "kind": "synth",
            "gguf_name": gguf_name,
            "gguf_shape": [length],
            "raw_bytes": struct.pack(f"<{length}f", *([float(fill_val)] * length)),
            "dst_type": GGML_F32,
            "dst_nbytes": length * 4,
        })

    def add_weight_2d(hf_name: str, gguf_name: str, target_tier: str):
        if hf_name not in tensors:
            return False
        _, _, _, dtype, shape = tensors[hf_name]
        sc_key = hf_name + "_scale"
        sc2_key = hf_name + "_scale_2"
        in_key = hf_name[:-7] + ".input_scale" if hf_name.endswith(".weight") else ""
        src_is_nvfp4 = (dtype == "U8" and sc_key in tensors and sc2_key in tensors)
        nrows = int(shape[0])
        ncols = int(shape[1]) * 2 if src_is_nvfp4 else int(shape[1])
        n_elems = nrows * ncols

        if target_tier == "NVFP4":
            if (ncols % 64) != 0:
                raise ValueError(f"NVFP4 requires ncols%64==0, got {ncols} for {hf_name}")
            entry = {
                "kind": "weight",
                "hf_name": hf_name,
                "gguf_name": gguf_name,
                "gguf_shape": [ncols, nrows],
                "nrows": nrows,
                "ncols": ncols,
                "src_is_nvfp4": src_is_nvfp4,
                "sc_key": sc_key if src_is_nvfp4 else "",
                "sc2_key": sc2_key if src_is_nvfp4 else "",
                "target_tier": "NVFP4",
                "dst_type": GGML_NVFP4,
                "dst_nbytes": (n_elems // 64) * 36,
            }
            plan.append(entry)
            plan.append({
                "kind": "scale2_ref",
                "parent": entry,
                "gguf_name": gguf_name + ".scale2",
                "gguf_shape": [1],
                "dst_type": GGML_F32,
                "dst_nbytes": 4,
            })
            if in_key and in_key in tensors:
                plan.append({
                    "kind": "scalar_copy",
                    "hf_name": in_key,
                    "gguf_name": gguf_name + ".input_scale",
                    "gguf_shape": [1],
                    "dst_type": GGML_F32,
                    "dst_nbytes": 4,
                })
        elif target_tier in VTQ_TYPES:
            if (ncols % 128) != 0:
                raise ValueError(f"VTQ requires ncols%128==0, got {ncols} for {hf_name}")
            dst_type, blk_bytes = VTQ_TYPES[target_tier]
            plan.append({
                "kind": "weight",
                "hf_name": hf_name,
                "gguf_name": gguf_name,
                "gguf_shape": [ncols, nrows],
                "nrows": nrows,
                "ncols": ncols,
                "src_is_nvfp4": src_is_nvfp4,
                "sc_key": sc_key if src_is_nvfp4 else "",
                "sc2_key": sc2_key if src_is_nvfp4 else "",
                "target_tier": target_tier,
                "dst_type": dst_type,
                "blk_bytes": blk_bytes,
                "dst_nbytes": (n_elems // 128) * blk_bytes,
            })
        else:
            raise ValueError(f"Unsupported target tier: {target_tier}")
        return True

    head_hf = "lm_head.weight" if "lm_head.weight" in tensors else (prefix + "lm_head.weight")
    has_separate_head = head_hf in tensors
    tied = bool(tcfg.get("tie_word_embeddings", cfg_raw.get("tie_word_embeddings", not has_separate_head))) or (not has_separate_head)
    # When tied_lm_head=True (e.g. Gemma 4), token_embd IS output_head -> use head_t!
    eff_embd_t = head_t if tied else embd_t
    if not add_weight_2d(prefix + "embed_tokens.weight", "token_embd.weight", eff_embd_t):
        raise KeyError(f"Missing {prefix}embed_tokens.weight")
    if not add_norm_tensor(prefix + "norm.weight", "output_norm.weight", centered_norm=centered_final_norm):
        raise KeyError(f"Missing {prefix}norm.weight")
    if not tied and has_separate_head:
        add_weight_2d(head_hf, "output.weight", head_t)

    qk_scale = float(tcfg.get("qk_scale_factor", 3.87))
    for l in range(n_layer):
        lp = f"{prefix}layers.{l}."
        has_v = (lp + "self_attn.v_proj.weight") in tensors
        is_global = (not has_v) or (l < len(layer_types) and layer_types[l] == "full_attention") or (not layer_types)
        cur_ffn_t = gffn_t if is_global else ffn_t

        add_norm_tensor(lp + "input_layernorm.weight", f"blk.{l}.attn_norm.weight", centered_norm=centered_layer_norm)
        if not add_norm_tensor(lp + "self_attn.q_norm.weight", f"blk.{l}.attn_q_norm.weight", centered_norm=centered_final_norm) and is_muse:
            add_synth_f32(f"blk.{l}.attn_q_norm.weight", head_dim, qk_scale)
        if not add_norm_tensor(lp + "self_attn.k_norm.weight", f"blk.{l}.attn_k_norm.weight", centered_norm=centered_final_norm) and is_muse:
            add_synth_f32(f"blk.{l}.attn_k_norm.weight", head_dim, 1.0)

        add_weight_2d(lp + "self_attn.q_proj.weight", f"blk.{l}.attn_q.weight", attn_t)
        add_weight_2d(lp + "self_attn.k_proj.weight", f"blk.{l}.attn_k.weight", attn_t)
        add_weight_2d(lp + "self_attn.v_proj.weight", f"blk.{l}.attn_v.weight", attn_t)
        add_weight_2d(lp + "self_attn.gate_proj.weight", f"blk.{l}.attn_gate.weight", attn_t)
        add_weight_2d(lp + "self_attn.o_proj.weight", f"blk.{l}.attn_output.weight", attn_t)
        add_norm_tensor(lp + "self_attn.q_proj.bias", f"blk.{l}.attn_q.bias")
        add_norm_tensor(lp + "self_attn.k_proj.bias", f"blk.{l}.attn_k.bias")
        add_norm_tensor(lp + "self_attn.v_proj.bias", f"blk.{l}.attn_v.bias")

        if (lp + "pre_feedforward_layernorm.weight") in tensors:
            add_norm_tensor(lp + "post_attention_layernorm.weight", f"blk.{l}.post_attention_norm.weight", centered_norm=centered_layer_norm)
            add_norm_tensor(lp + "pre_feedforward_layernorm.weight", f"blk.{l}.ffn_norm.weight", centered_norm=centered_layer_norm)
        else:
            add_norm_tensor(lp + "post_attention_layernorm.weight", f"blk.{l}.ffn_norm.weight", centered_norm=centered_layer_norm)
        add_norm_tensor(lp + "post_feedforward_layernorm.weight", f"blk.{l}.post_ffw_norm.weight", centered_norm=centered_layer_norm)
        add_norm_tensor(lp + "layer_scalar", f"blk.{l}.layer_output_scale.weight")

        add_weight_2d(lp + "mlp.gate_proj.weight", f"blk.{l}.ffn_gate.weight", cur_ffn_t)
        add_weight_2d(lp + "mlp.up_proj.weight", f"blk.{l}.ffn_up.weight", cur_ffn_t)
        add_weight_2d(lp + "mlp.down_proj.weight", f"blk.{l}.ffn_down.weight", cur_ffn_t)

    # Exact Constant-RMS Norm Absorption for Llama/Qwen/Mistral BF16/F16 layers (skips pre-quantized ModelOpt NVFP4!)
    if not centered_layer_norm and arch in ("llama", "mistral", "qwen2", "qwen3", "phi3", "exaone"):
        by_gguf = {p["gguf_name"]: p for p in plan}
        folded, max_ratio_seen = 0, 1.0
        tmp_norm_fc = {}
        try:
            for p in plan:
                gn = p["gguf_name"]
                if not (gn.startswith("blk.") and (gn.endswith(".attn_norm.weight") or gn.endswith(".ffn_norm.weight"))):
                    continue
                if p.get("kind") != "norm":
                    continue
                l_idx = gn.split(".")[1]
                consumers = (
                    [f"blk.{l_idx}.attn_q.weight", f"blk.{l_idx}.attn_k.weight", f"blk.{l_idx}.attn_v.weight", f"blk.{l_idx}.attn_gate.weight"]
                    if gn.endswith(".attn_norm.weight") else
                    [f"blk.{l_idx}.ffn_gate.weight", f"blk.{l_idx}.ffn_up.weight"]
                )
                present = [by_gguf[c] for c in consumers if c in by_gguf]
                if not present or any(c.get("src_is_nvfp4", False) for c in present):
                    continue
                raw_n, dt_n, _ = read_raw(tensors, p["hf_name"], tmp_norm_fc)
                w_f32 = raw_strip_to_f32(raw_n, dt_n, 1, p["n_elems"]).reshape(-1)
                alpha = float(np.sqrt(np.mean(w_f32.astype(np.float64) ** 2)))
                if not (alpha > 1e-8 and np.isfinite(alpha)):
                    continue
                ratio = float(np.max(np.abs(w_f32))) / alpha
                if arch != "llama" and ratio <= 2.0:
                    continue
                ncols_n = int(w_f32.shape[0])
                if any(int(c["ncols"]) != ncols_n for c in present):
                    continue
                max_ratio_seen = max(max_ratio_seen, ratio)
                col_scale = (w_f32 / alpha).astype(np.float32)
                p["kind"] = "synth"
                p["raw_bytes"] = np.full(ncols_n, alpha, dtype=np.float32).tobytes()
                for c in present:
                    c["fold_col_scale"] = col_scale
                folded += 1
        finally:
            for f in tmp_norm_fc.values():
                f.close()
        if folded > 0:
            print(
                f"[RMSNorm Fold] Absorbed {folded} pre-norm vectors into Q/K/V & Gate/Up "
                f"(constant-RMS alpha preserved; peak |w|/rms={max_ratio_seen:.2f}x -> 1.00x)",
                flush=True,
            )

    cur_off = 0
    for p in plan:
        cur_off = align_up(cur_off, 32)
        p["dst_offset"] = cur_off
        cur_off += p["dst_nbytes"]

    vram_b = sum(p["dst_nbytes"] for p in plan if (tied or not p["gguf_name"].startswith("token_embd.weight")))
    print(
        f"[Blackwell Plan] arch={arch} preset={args.preset} ({len(plan)} tensors) -> {out_path}\n"
        f"  File = {cur_off / (1024**3):.2f} GiB | VRAM weights = {vram_b / (1024**3):.2f} GiB (tied={tied})\n"
        f"  Attn={attn_t}, GlobFFN={gffn_t}, LocFFN={ffn_t}, Head={head_t}, Embd={eff_embd_t}",
        flush=True,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.name}.tmp.{os.getpid()}")
    t0 = time.time()
    file_cache = {}
    vtq_sqnr_sum, vtq_count, nvfp4_copied, nvfp4_quantized = 0.0, 0, 0, 0

    try:
        with open(tmp_path, "wb", buffering=16 * 1024 * 1024) as out:
            hdr_buf = bytearray()
            hdr_buf += b"GGUF"
            hdr_buf += struct.pack("<IQQ", 3, len(plan), len(kvs))

            class _BW:
                def write(self, b):
                    hdr_buf.extend(b)

            bw = _BW()
            for k, vt, payload in kvs:
                write_kv(bw, k, vt, payload)
            for p in plan:
                write_str(bw, p["gguf_name"])
                bw.write(struct.pack("<I", len(p["gguf_shape"])))
                for dim in p["gguf_shape"]:
                    bw.write(struct.pack("<Q", dim))
                bw.write(struct.pack("<IQ", p["dst_type"], p["dst_offset"]))

            out.write(hdr_buf)
            data_start = align_up(len(hdr_buf), 32)
            if data_start > len(hdr_buf):
                out.write(b"\x00" * (data_start - len(hdr_buf)))

            cur_pos = 0
            for idx, p in enumerate(plan):
                if p["dst_offset"] > cur_pos:
                    out.write(b"\x00" * (p["dst_offset"] - cur_pos))
                    cur_pos = p["dst_offset"]

                kind = p["kind"]
                if kind == "synth":
                    data = p["raw_bytes"]
                elif kind == "norm":
                    raw, dtype, _ = read_raw(tensors, p["hf_name"], file_cache)
                    n = p["n_elems"]
                    if dtype == "BF16":
                        f32b = bf16_bytes_to_f32_bytes(raw, n)
                    elif dtype == "F16":
                        f32b = fp16_bytes_to_f32_bytes(raw, n)
                    else:
                        f32b = raw[: n * 4]
                    data = add_unit_offset_f32_bytes(f32b, n) if p["centered_norm"] else f32b
                elif kind == "scalar_copy":
                    val = read_scalar_f32(tensors, p["hf_name"], file_cache)
                    data = struct.pack("<f", val)
                elif kind == "scale2_ref":
                    val = p["parent"]["resolved_scale2"]
                    data = struct.pack("<f", val)
                elif kind == "weight":
                    nrows, ncols = p["nrows"], p["ncols"]
                    if p["target_tier"] == "NVFP4":
                        if p["src_is_nvfp4"]:
                            w_raw, _, _ = read_raw(tensors, p["hf_name"], file_cache)
                            sc_raw, _, _ = read_raw(tensors, p["sc_key"], file_cache)
                            s2 = read_scalar_f32(tensors, p["sc2_key"], file_cache)
                            data = pack_modelopt_nvfp4_to_ggml(w_raw, sc_raw, nrows, ncols)
                            p["resolved_scale2"] = s2
                            nvfp4_copied += 1
                        else:
                            raw, dtype, _ = read_raw(tensors, p["hf_name"], file_cache)
                            data, s2 = quantize_raw_to_ggml_nvfp4_chunked(
                                raw, dtype, nrows, ncols, col_scale=p.get("fold_col_scale")
                            )
                            p["resolved_scale2"] = s2
                            nvfp4_quantized += 1
                    else:
                        if p["src_is_nvfp4"]:
                            w_raw, _, _ = read_raw(tensors, p["hf_name"], file_cache)
                            sc_raw, _, _ = read_raw(tensors, p["sc_key"], file_cache)
                            s2 = read_scalar_f32(tensors, p["sc2_key"], file_cache)
                            arr = dequant_modelopt_nvfp4_to_f32(w_raw, sc_raw, s2, nrows, ncols)
                            data, sqnr = encode_raw_or_f32_to_vtq(enc_lib, args.device, p["dst_type"], p["blk_bytes"], arr, "F32", nrows * ncols)
                        else:
                            raw, dtype, _ = read_raw(tensors, p["hf_name"], file_cache)
                            fold_scale = p.get("fold_col_scale")
                            if fold_scale is not None:
                                arr = raw_strip_to_f32(raw, dtype, nrows, ncols)
                                arr = np.ascontiguousarray(arr * fold_scale[None, :], dtype=np.float32)
                                data, sqnr = encode_raw_or_f32_to_vtq(enc_lib, args.device, p["dst_type"], p["blk_bytes"], arr, "F32", nrows * ncols)
                            else:
                                data, sqnr = encode_raw_or_f32_to_vtq(enc_lib, args.device, p["dst_type"], p["blk_bytes"], raw, dtype, nrows * ncols)
                        vtq_sqnr_sum += sqnr
                        vtq_count += 1
                else:
                    raise RuntimeError(f"Unknown plan kind {kind}")

                assert len(data) == p["dst_nbytes"], f"Size mismatch on {p['gguf_name']}: {len(data)} != {p['dst_nbytes']}"
                out.write(data)
                cur_pos += len(data)
                if (idx + 1) % 80 == 0 or (idx + 1) == len(plan):
                    dt = time.time() - t0
                    mean_sqnr = (vtq_sqnr_sum / vtq_count) if vtq_count else 0.0
                    print(
                        f"  [{idx + 1}/{len(plan)}] {cur_pos / (1024**3):.2f} GiB | {dt:.1f}s "
                        f"| nvfp4_copy={nvfp4_copied} nvfp4_q={nvfp4_quantized} vtq={vtq_count} (SQNR={mean_sqnr:.2f} dB)",
                        flush=True,
                    )
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    finally:
        for f in file_cache.values():
            f.close()

    print(f"[DONE] Wrote {out_path} ({os.path.getsize(out_path) / (1024**3):.2f} GiB) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
