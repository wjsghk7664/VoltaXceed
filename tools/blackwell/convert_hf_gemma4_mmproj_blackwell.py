#!/usr/bin/env python3
"""
BlackwellXceed-Dense (`bxd`) Gemma 4 27L Vision Tower + Multimodal Embedder mmproj Converter
for `google/gemma-4-31B-it`, `nvidia/Gemma-4-31B-IT-NVFP4`, and compatible Gemma 4 checkpoints.

Produces a compact `gemma4_vision` GGUF consumable directly by `bxd vision-check`, `bxd run`,
and `bxd serve --mmproj`:
  - `--quant f16`   (default, ~1.07 GiB): 100% lossless FP16 weights + FP32 norms/standardization.
  - `--quant mxfp8` (~687 MiB):           Near-lossless MXFP8 (type=70, 33 B / 32 elems, cos > 0.9995,
                                          190-TFLOPS Blackwell `sm_120a` native `mxf8f6f4` GEMM) on all
                                          K=1152 projections (`attn_qkv`, `attn_out`, `ffn_gate_up`),
                                          FP16 on `ffn_down` (K=4304 % 32 != 0), `mm.projection`,
                                          `v.patch_embd`, and `v.position_embd`.
  - `--quant nvfp4` (~566 MiB):           NVFP4 (type=40, 36 B / 64 elems + `.scale2`) on all
                                          K=1152 projections (`attn_qkv`, `attn_out`, `ffn_gate_up`),
                                          FP16 on `ffn_down` (K=4304 % 64 != 0), `mm.projection`,
                                          `v.patch_embd`, and `v.position_embd`.

Copyright 2026 BlackwellXceed-Dense Contributors
SPDX-License-Identifier: Apache-2.0
"""
import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vtq128"))

from convert_hf_dense_blackwell import (  # noqa: E402
    GGML_NVFP4,
    _VALID_UE4M3,
    quantize_raw_to_ggml_nvfp4_chunked,
    raw_strip_to_f32,
    read_raw,
)

GGML_MXFP8 = 70  # 32 elems / 33 B: [1B UE8M0 exp][32B signed FP8 E4M3FN]


def quantize_f32_to_mxfp8(arr: np.ndarray) -> bytes:
    """Exact IEEE MXFP8 block quantizer (32 elems -> 1B UE8M0 + 32B E4M3FN)."""
    nrows, ncols = arr.shape
    assert ncols % 32 == 0
    nb = ncols // 32
    x = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).reshape(nrows, nb, 32)
    amax = np.max(np.abs(x), axis=2)  # [nrows, nb]
    # Choose power-of-two scale d = 2^(e - 127) >= amax / 448.0 so scaled values fit in [-448, +448].
    safe_amax = np.maximum(amax, np.float32(1e-38))
    exp_i = np.ceil(np.log2(safe_amax / np.float32(448.0))).astype(np.int32) + 127
    exp_i = np.where(amax > 0.0, np.clip(exp_i, 0, 254), 127)
    e_u8 = exp_i.astype(np.uint8)
    d = np.where(e_u8 == 0, np.float32(2.0 ** -127), np.ldexp(np.float32(1.0), exp_i - 127)).astype(np.float32)
    inv_d = np.where(amax > 0.0, np.float32(1.0) / d, np.float32(0.0))[:, :, None]
    scaled = x * inv_d
    sgn = (scaled < 0.0).astype(np.uint8) << 7
    a = np.abs(scaled)
    idx = np.clip(np.searchsorted(_VALID_UE4M3, a), 0, 126)
    idx_lo = np.maximum(idx - 1, 0)
    choose_lo = np.abs(_VALID_UE4M3[idx_lo] - a) < np.abs(_VALID_UE4M3[idx] - a)
    mag_u8 = np.where(choose_lo, idx_lo, idx).astype(np.uint8)
    q_u8 = (sgn | mag_u8).astype(np.uint8)
    out = np.empty((nrows, nb, 33), dtype=np.uint8)
    out[:, :, 0] = e_u8
    out[:, :, 1:] = q_u8
    return out.tobytes()
from convert_hf_muse_glimmer_mmproj_vtq import (  # noqa: E402
    GGML_F16,
    GGML_F32,
    align_up,
    f32_bytes_to_f16_bytes,
    kv_f32,
    kv_str,
    kv_u32,
    load_safetensors_headers,
    raw_to_f32_bytes,
    write_kv,
    write_str,
)


def pick_tensor(tensors: dict, *candidates: str) -> str:
    for name in candidates:
        if name in tensors:
            return name
    raise KeyError(f"None of candidate tensors found in safetensors: {candidates}")


def main():
    ap = argparse.ArgumentParser(description="BlackwellXceed-Dense Gemma 4 27L Vision mmproj Converter")
    ap.add_argument("hf_dir", help="Input HF Gemma 4 directory (google/gemma-4-31B-it or nvidia/Gemma-4-31B-IT-NVFP4)")
    ap.add_argument("out_gguf", help="Output gemma4_vision mmproj GGUF path")
    ap.add_argument("--quant", default="f16", choices=["f16", "mxfp8", "nvfp4"], help="Layer projection precision (f16, mxfp8, or nvfp4)")
    ap.add_argument("--name", default="", help="Optional GGUF general.name override")
    args = ap.parse_args()

    model_dir = Path(args.hf_dir)
    out_path = Path(args.out_gguf)
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    vcfg = cfg.get("vision_config")
    if not vcfg:
        raise ValueError(f"Missing 'vision_config' in {model_dir / 'config.json'}")
    tcfg = cfg.get("text_config", {})

    arch = "gemma4_vision"
    n_layer = int(vcfg["num_hidden_layers"])
    n_embd = int(vcfg["hidden_size"])
    n_ff = int(vcfg["intermediate_size"])
    n_head = int(vcfg["num_attention_heads"])
    head_dim = int(vcfg.get("head_dim", n_embd // n_head))
    patch_size = int(vcfg.get("patch_size", 16))
    pool_k = int(vcfg.get("pooling_kernel_size", 3))
    pos_emb_size = int(vcfg.get("position_embedding_size", 10240))
    rms_eps = float(vcfg.get("rms_norm_eps", 1e-6))
    rope_theta = float(vcfg.get("rope_parameters", {}).get("rope_theta", 100.0))
    standardize = 1 if bool(vcfg.get("standardize", True)) else 0
    default_out_len = int(vcfg.get("default_output_length", cfg.get("vision_soft_tokens_per_image", 280)))
    text_hidden = int(tcfg.get("hidden_size", 5376))

    image_token_id = int(cfg.get("image_token_id", 258880))
    img_start_id = int(cfg.get("boi_token_id", 255999))
    img_end_id = int(cfg.get("eoi_token_id", 258882))
    tok_json = model_dir / "tokenizer.json"
    if tok_json.exists():
        try:
            tj = json.loads(tok_json.read_text(encoding="utf-8"))
            added = {x["content"]: int(x["id"]) for x in tj.get("added_tokens", [])}
            img_start_id = added.get("<|image>", img_start_id)
            image_token_id = added.get("<|image|>", image_token_id)
            img_end_id = added.get("<image|>", img_end_id)
        except Exception:
            pass

    disp_name = args.name or f"Gemma-4-Vision-27L-{args.quant.upper()}"
    kvs = [
        kv_str("general.architecture", arch),
        kv_str("general.name", disp_name),
        kv_u32(f"{arch}.block_count", n_layer),
        kv_u32(f"{arch}.embedding_length", n_embd),
        kv_u32(f"{arch}.feed_forward_length", n_ff),
        kv_u32(f"{arch}.attention.head_count", n_head),
        kv_u32(f"{arch}.attention.head_dim", head_dim),
        kv_u32(f"{arch}.patch_size", patch_size),
        kv_u32(f"{arch}.pooling_kernel_size", pool_k),
        kv_u32(f"{arch}.position_embedding_size", pos_emb_size),
        kv_u32(f"{arch}.standardize", standardize),
        kv_f32(f"{arch}.rms_norm_eps", rms_eps),
        kv_f32(f"{arch}.rope.freq_base", rope_theta),
        kv_u32(f"{arch}.default_output_length", default_out_len),
        kv_u32(f"{arch}.text_hidden_size", text_hidden),
        kv_u32(f"{arch}.image_token_id", image_token_id),
        kv_u32(f"{arch}.image_start_token_id", img_start_id),
        kv_u32(f"{arch}.image_end_token_id", img_end_id),
    ]

    tensors = load_safetensors_headers(model_dir)
    plan = []

    def add_plain(hf_name: str, gguf_name: str, fmt: str):
        _, _, _, _, shape = tensors[hf_name]
        if len(shape) == 1:
            gguf_shape = [int(shape[0])]
            n_elems = int(shape[0])
        elif len(shape) == 2:
            gguf_shape = [int(shape[1]), int(shape[0])]
            n_elems = int(shape[0]) * int(shape[1])
        else:
            # Flatten 3D position_embedding_table `[2, 10240, 1152]` -> `[1152, 20480]`.
            ncols = int(shape[-1])
            nrows = 1
            for d in shape[:-1]:
                nrows *= int(d)
            gguf_shape = [ncols, nrows]
            n_elems = nrows * ncols
        dst_type = GGML_F32 if fmt == "F32" else GGML_F16
        dst_nbytes = n_elems * (4 if fmt == "F32" else 2)
        plan.append({
            "kind": "plain",
            "hf_names": [hf_name],
            "gguf_name": gguf_name,
            "gguf_shape": gguf_shape,
            "n_elems": n_elems,
            "fmt": fmt,
            "dst_type": dst_type,
            "dst_nbytes": dst_nbytes,
        })

    def add_concat_matrix(hf_names: list[str], gguf_name: str, quant_mode: str):
        ncols = int(tensors[hf_names[0]][4][1])
        nrows = 0
        for n in hf_names:
            shape = tensors[n][4]
            if int(shape[1]) != ncols:
                raise ValueError(f"Column mismatch on {n}: {shape[1]} != {ncols}")
            nrows += int(shape[0])
        if quant_mode == "nvfp4" and (ncols % 64 == 0):
            dst_nbytes = nrows * (ncols // 64) * 36
            plan.append({
                "kind": "concat_nvfp4",
                "hf_names": hf_names,
                "gguf_name": gguf_name,
                "gguf_shape": [ncols, nrows],
                "nrows": nrows,
                "ncols": ncols,
                "dst_type": GGML_NVFP4,
                "dst_nbytes": dst_nbytes,
            })
            plan.append({
                "kind": "pending_scale2",
                "owner_gguf": gguf_name,
                "gguf_name": gguf_name + ".scale2",
                "gguf_shape": [1],
                "dst_type": GGML_F32,
                "dst_nbytes": 4,
            })
        elif quant_mode == "mxfp8" and (ncols % 32 == 0):
            dst_nbytes = nrows * (ncols // 32) * 33
            plan.append({
                "kind": "concat_mxfp8",
                "hf_names": hf_names,
                "gguf_name": gguf_name,
                "gguf_shape": [ncols, nrows],
                "nrows": nrows,
                "ncols": ncols,
                "dst_type": GGML_MXFP8,
                "dst_nbytes": dst_nbytes,
            })
        else:
            plan.append({
                "kind": "concat_f16",
                "hf_names": hf_names,
                "gguf_name": gguf_name,
                "gguf_shape": [ncols, nrows],
                "nrows": nrows,
                "ncols": ncols,
                "dst_type": GGML_F16,
                "dst_nbytes": nrows * ncols * 2,
            })

    layer_quant = args.quant

    # Fixed vision tensors
    vt_prefix = "model.vision_tower." if "model.vision_tower.patch_embedder.input_proj.weight" in tensors else "vision_tower."
    ev_prefix = "model.embed_vision." if "model.embed_vision.embedding_projection.weight" in tensors else "embed_vision."

    add_plain(vt_prefix + "patch_embedder.input_proj.weight", "v.patch_embd.weight", "F16")
    add_plain(vt_prefix + "patch_embedder.position_embedding_table", "v.position_embd.weight", "F16")
    if standardize:
        add_plain(vt_prefix + "std_bias", "v.std_bias", "F32")
        add_plain(vt_prefix + "std_scale", "v.std_scale", "F32")
    add_concat_matrix([ev_prefix + "embedding_projection.weight"], "mm.projection.weight", quant_mode="f16")

    for l in range(n_layer):
        lp = f"{vt_prefix}encoder.layers.{l}."
        gp = f"v.blk.{l}."
        add_plain(lp + "input_layernorm.weight", gp + "input_norm.weight", "F32")
        add_plain(lp + "post_attention_layernorm.weight", gp + "post_attn_norm.weight", "F32")
        add_plain(lp + "pre_feedforward_layernorm.weight", gp + "pre_ffn_norm.weight", "F32")
        add_plain(lp + "post_feedforward_layernorm.weight", gp + "post_ffn_norm.weight", "F32")
        add_plain(lp + "self_attn.q_norm.weight", gp + "attn_q_norm.weight", "F32")
        add_plain(lp + "self_attn.k_norm.weight", gp + "attn_k_norm.weight", "F32")

        wq = pick_tensor(tensors, lp + "self_attn.q_proj.linear.weight", lp + "self_attn.q_proj.weight")
        wk = pick_tensor(tensors, lp + "self_attn.k_proj.linear.weight", lp + "self_attn.k_proj.weight")
        wv = pick_tensor(tensors, lp + "self_attn.v_proj.linear.weight", lp + "self_attn.v_proj.weight")
        wo = pick_tensor(tensors, lp + "self_attn.o_proj.linear.weight", lp + "self_attn.o_proj.weight")
        wg = pick_tensor(tensors, lp + "mlp.gate_proj.linear.weight", lp + "mlp.gate_proj.weight")
        wu = pick_tensor(tensors, lp + "mlp.up_proj.linear.weight", lp + "mlp.up_proj.weight")
        wd = pick_tensor(tensors, lp + "mlp.down_proj.linear.weight", lp + "mlp.down_proj.weight")

        add_concat_matrix([wq, wk, wv], gp + "attn_qkv.weight", quant_mode=layer_quant)
        add_concat_matrix([wo], gp + "attn_out.weight", quant_mode=layer_quant)
        add_concat_matrix([wg, wu], gp + "ffn_gate_up.weight", quant_mode=layer_quant)
        # Gemma 4 Vision intermediate_size=4304 is not divisible by 32/64, so down_proj always stays F16.
        add_concat_matrix([wd], gp + "ffn_down.weight", quant_mode=layer_quant)

    cur_off = 0
    for p in plan:
        cur_off = align_up(cur_off, 32)
        p["dst_offset"] = cur_off
        cur_off += p["dst_nbytes"]

    print(
        f"[Gemma 4 Vision Plan] {n_layer}L ({len(plan)} tensors, {cur_off / (1024**2):.1f} MiB, quant={args.quant}) -> {out_path}",
        flush=True,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.name}.tmp.{os.getpid()}")
    t0 = time.time()
    file_cache = {}
    scale2_map: dict[str, float] = {}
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
            for p in plan:
                if p["dst_offset"] > cur_pos:
                    out.write(b"\x00" * (p["dst_offset"] - cur_pos))
                    cur_pos = p["dst_offset"]

                kind = p["kind"]
                if kind == "plain":
                    raw, dtype, _ = read_raw(tensors, p["hf_names"][0], file_cache)
                    f32b = raw_to_f32_bytes(raw, dtype, p["n_elems"])
                    data = f32b if p["fmt"] == "F32" else f32_bytes_to_f16_bytes(f32b, p["n_elems"])
                elif kind == "concat_f16":
                    buf = bytearray()
                    for nm in p["hf_names"]:
                        raw, dtype, shape = read_raw(tensors, nm, file_cache)
                        ne = int(shape[0]) * int(shape[1])
                        f32b = raw_to_f32_bytes(raw, dtype, ne)
                        buf.extend(f32_bytes_to_f16_bytes(f32b, ne))
                    data = bytes(buf)
                elif kind == "concat_nvfp4":
                    parts = []
                    for nm in p["hf_names"]:
                        raw, dtype, shape = read_raw(tensors, nm, file_cache)
                        parts.append(raw_strip_to_f32(raw, dtype, int(shape[0]), int(shape[1])))
                    cat = np.ascontiguousarray(np.concatenate(parts, axis=0), dtype=np.float32)
                    data, sc2 = quantize_raw_to_ggml_nvfp4_chunked(
                        cat.tobytes(), "F32", p["nrows"], p["ncols"], strip_rows=1024, max_workers=8
                    )
                    scale2_map[p["gguf_name"]] = sc2
                elif kind == "concat_mxfp8":
                    parts = []
                    for nm in p["hf_names"]:
                        raw, dtype, shape = read_raw(tensors, nm, file_cache)
                        parts.append(raw_strip_to_f32(raw, dtype, int(shape[0]), int(shape[1])))
                    cat = np.ascontiguousarray(np.concatenate(parts, axis=0), dtype=np.float32)
                    data = quantize_f32_to_mxfp8(cat)
                elif kind == "pending_scale2":
                    sc2 = scale2_map[p["owner_gguf"]]
                    data = struct.pack("<f", sc2)
                else:
                    raise RuntimeError(f"Unknown plan kind {kind}")

                assert len(data) == p["dst_nbytes"], f"Size mismatch on {p['gguf_name']}: {len(data)} != {p['dst_nbytes']}"
                out.write(data)
                cur_pos += len(data)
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

    print(
        f"[DONE] Wrote {out_path} ({os.path.getsize(out_path) / (1024**2):.1f} MiB) in {time.time() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
