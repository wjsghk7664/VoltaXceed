#!/usr/bin/env python3
"""
BlackwellXceed-Dense (`bxd`) Bit-Exact QAT `MXFP8` + `NVFP4` 50L Vision Tower mmproj Converter
for `meta-models/Muse-Glimmer-1.5-30B-NVFP4`.

Zero re-quantization loss, pure CPU conversion in ~3 seconds (~1.63 GiB GGUF):
  - 50L `attn_qkv` (concat q/k/v), `attn_out`, `ffn_down`: 100% bit-exact `GGML_MXFP8` (type=70, 33 B / 32 elems)
  - 50L `ffn_up` (`mlp.fc1`): 100% bit-exact `GGML_NVFP4` (type=40, 36 B / 64 elems) + `.scale2`
  - `mm.adapter.fc1/fc2`, `mm.projection`, `v.patch_embd`, `v.position_embd`: exact `F16` (141 MiB)
  - All LayerNorms & biases: exact `F32` (6.1 MiB)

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

from convert_hf_muse_glimmer_blackwell import (  # noqa: E402
    GGML_MXFP8,
    GGML_NVFP4,
    pack_modelopt_nvfp4_to_ggml,
    read_raw,
    read_scalar_f32,
)
from convert_hf_muse_glimmer_mmproj_vtq import (  # noqa: E402
    GGML_F16,
    GGML_F32,
    align_up,
    f32_bytes_to_f16_bytes,
    kv_arr_u32,
    kv_f32,
    kv_str,
    kv_u32,
    load_safetensors_headers,
    raw_to_f32_bytes,
    write_kv,
    write_str,
)


def pack_modelopt_mxfp8_to_ggml(w_raw: bytes, sc_inv_raw: bytes, nrows: int, ncols: int) -> bytes:
    assert ncols % 32 == 0
    nb = ncols // 32
    if len(w_raw) != nrows * nb * 32:
        raise ValueError(f"MXFP8 weight byte size mismatch: got {len(w_raw)}, expected {nrows * nb * 32}")
    if len(sc_inv_raw) != nrows * nb:
        raise ValueError(f"MXFP8 scale_inv byte size mismatch: got {len(sc_inv_raw)}, expected {nrows * nb}")
    w_u8 = np.frombuffer(w_raw, dtype=np.uint8).reshape(nrows, nb, 32)
    sc_u8 = np.frombuffer(sc_inv_raw, dtype=np.uint8).reshape(nrows, nb, 1)
    out = np.empty((nrows, nb, 33), dtype=np.uint8)
    out[:, :, :1] = sc_u8
    out[:, :, 1:] = w_u8
    return out.tobytes()


def main():
    ap = argparse.ArgumentParser(description="BlackwellXceed-Dense Bit-Exact QAT MXFP8+NVFP4 Vision mmproj Converter")
    ap.add_argument("hf_dir", help="Input HF meta-models/Muse-Glimmer-1.5-30B-NVFP4 directory")
    ap.add_argument("out_gguf", help="Output mmproj GGUF path")
    args = ap.parse_args()

    model_dir = Path(args.hf_dir)
    out_path = Path(args.out_gguf)
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    vcfg = cfg["vision_config"]
    tcfg = cfg.get("text_config", {})
    pcfg_path = model_dir / "processor_config.json"
    pcfg = json.loads(pcfg_path.read_text(encoding="utf-8")) if pcfg_path.exists() else {}
    img_cfg = pcfg.get("image_processor", {})

    arch = "muse_glimmer_vision"
    n_layer = int(vcfg["num_hidden_layers"])
    n_embd = int(vcfg["hidden_size"])
    n_ff = int(vcfg["intermediate_size"])
    n_head = int(vcfg["num_attention_heads"])
    patch_size = int(vcfg.get("patch_size", 14))
    patch_temporal = int(vcfg.get("patch_temporal", 2))
    merge_size = int(vcfg.get("merge_size", 2))
    pos_h = int(vcfg.get("pos_emb_height", 32))
    pos_w = int(vcfg.get("pos_emb_width", 32))
    ln_eps = float(vcfg.get("layer_norm_eps", 1e-5))
    rope_theta = float(vcfg.get("rope_parameters", {}).get("rope_theta", 10000.0))
    out_hidden = int(cfg.get("out_hidden_size", n_embd * merge_size * merge_size))
    proj_hidden = int(cfg.get("projector_hidden_size", 4096))
    text_hidden = int(tcfg.get("hidden_size", 6656))
    text_rms_eps = float(tcfg.get("rms_norm_eps", 1e-5))
    image_token_id = int(cfg.get("image_token_id", 200092))
    max_image_tokens = int(img_cfg.get("max_image_tokens", 4096))

    img_start_id, img_end_id = 200080, 200081
    tok_json = model_dir / "tokenizer.json"
    if tok_json.exists():
        tj = json.loads(tok_json.read_text(encoding="utf-8"))
        added = {x["content"]: int(x["id"]) for x in tj.get("added_tokens", [])}
        img_start_id = added.get("<|image_start|>", img_start_id)
        img_end_id = added.get("<|image_end|>", img_end_id)
        image_token_id = added.get("<|patch|>", image_token_id)

    layer_types = vcfg.get("layer_types") or [
        "full_attention" if ((i + 1) % 4 == 0 or i == n_layer - 1) else "window_attention"
        for i in range(n_layer)
    ]
    layer_is_full = [1 if lt == "full_attention" else 0 for lt in layer_types]

    kvs = [
        kv_str("general.architecture", arch),
        kv_str("general.name", "Muse-Glimmer-1.5-Vision-QAT-MXFP8-NVFP4"),
        kv_u32(f"{arch}.block_count", n_layer),
        kv_u32(f"{arch}.embedding_length", n_embd),
        kv_u32(f"{arch}.feed_forward_length", n_ff),
        kv_u32(f"{arch}.attention.head_count", n_head),
        kv_u32(f"{arch}.patch_size", patch_size),
        kv_u32(f"{arch}.patch_temporal", patch_temporal),
        kv_u32(f"{arch}.merge_size", merge_size),
        kv_u32(f"{arch}.pos_emb_height", pos_h),
        kv_u32(f"{arch}.pos_emb_width", pos_w),
        kv_f32(f"{arch}.layer_norm_eps", ln_eps),
        kv_f32(f"{arch}.rope.freq_base", rope_theta),
        kv_u32(f"{arch}.out_hidden_size", out_hidden),
        kv_u32(f"{arch}.projector_hidden_size", proj_hidden),
        kv_u32(f"{arch}.text_hidden_size", text_hidden),
        kv_f32(f"{arch}.text_rms_norm_eps", text_rms_eps),
        kv_u32(f"{arch}.image_token_id", image_token_id),
        kv_u32(f"{arch}.image_start_token_id", img_start_id),
        kv_u32(f"{arch}.image_end_token_id", img_end_id),
        kv_u32(f"{arch}.max_image_tokens", max_image_tokens),
        kv_arr_u32(f"{arch}.layer_is_full", layer_is_full),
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
            # Flatten >2D patch_embedding conv weights (e.g. [out_ch, in_ch, T, H, W]) to [in_dim, out_ch].
            nrows = int(shape[0])
            ncols = 1
            for d in shape[1:]:
                ncols *= int(d)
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

    def add_concat_bias_f32(hf_names: list[str], gguf_name: str):
        total = sum(int(tensors[n][4][0]) for n in hf_names)
        plan.append({
            "kind": "concat_f32",
            "hf_names": hf_names,
            "gguf_name": gguf_name,
            "gguf_shape": [total],
            "n_elems": total,
            "dst_type": GGML_F32,
            "dst_nbytes": total * 4,
        })

    def add_mxfp8_concat(hf_names: list[str], gguf_name: str):
        ncols = int(tensors[hf_names[0]][4][1])
        nrows = 0
        for n in hf_names:
            _, _, _, w_dtype, w_shape = tensors[n]
            if int(w_shape[1]) != ncols:
                raise ValueError(f"MXFP8 concat column mismatch on {n}: {w_shape[1]} != {ncols}")
            if (n + "_scale_inv") not in tensors:
                raise KeyError(f"Missing MXFP8 scale tensor '{n}_scale_inv' (source dtype={w_dtype})")
            nrows += int(w_shape[0])
        assert ncols % 32 == 0
        plan.append({
            "kind": "mxfp8",
            "hf_names": hf_names,
            "gguf_name": gguf_name,
            "gguf_shape": [ncols, nrows],
            "nrows": nrows,
            "ncols": ncols,
            "dst_type": GGML_MXFP8,
            "dst_nbytes": nrows * (ncols // 32) * 33,
        })

    def add_nvfp4_single(hf_name: str, gguf_name: str):
        _, _, _, dtype, shape = tensors[hf_name]
        assert dtype == "U8" and (hf_name + "_scale") in tensors and (hf_name + "_scale_2") in tensors
        nrows = int(shape[0])
        ncols = int(shape[1]) * 2
        assert ncols % 64 == 0
        plan.append({
            "kind": "nvfp4",
            "hf_name": hf_name,
            "gguf_name": gguf_name,
            "gguf_shape": [ncols, nrows],
            "nrows": nrows,
            "ncols": ncols,
            "dst_type": GGML_NVFP4,
            "dst_nbytes": nrows * (ncols // 64) * 36,
        })
        plan.append({
            "kind": "scalar_f32",
            "hf_name": hf_name + "_scale_2",
            "gguf_name": gguf_name + ".scale2",
            "gguf_shape": [1],
            "dst_type": GGML_F32,
            "dst_nbytes": 4,
        })

    # Fixed tensors
    add_plain("model.vision_tower.patch_embedder.patch_embedding.weight", "v.patch_embd.weight", "F16")
    add_plain("model.vision_tower.patch_embedder.position_embedding_table.weight", "v.position_embd.weight", "F16")
    add_plain("model.vision_tower.ln_pre.weight", "v.ln_pre.weight", "F32")
    add_plain("model.vision_tower.ln_pre.bias", "v.ln_pre.bias", "F32")
    add_plain("model.vision_tower.ln_post.weight", "v.ln_post.weight", "F32")
    add_plain("model.vision_tower.ln_post.bias", "v.ln_post.bias", "F32")
    add_plain("model.vision_adapter.fc1.weight", "mm.adapter.fc1.weight", "F16")
    add_plain("model.vision_adapter.fc2.weight", "mm.adapter.fc2.weight", "F16")
    add_plain("model.vision_projection.weight", "mm.projection.weight", "F16")

    for l in range(n_layer):
        vp = f"model.vision_tower.layers.{l}."
        gp = f"v.blk.{l}."
        add_plain(vp + "norm1.weight", gp + "norm1.weight", "F32")
        add_plain(vp + "norm1.bias", gp + "norm1.bias", "F32")
        add_plain(vp + "norm2.weight", gp + "norm2.weight", "F32")
        add_plain(vp + "norm2.bias", gp + "norm2.bias", "F32")

        add_mxfp8_concat([vp + "attn.q_proj.weight", vp + "attn.k_proj.weight", vp + "attn.v_proj.weight"], gp + "attn_qkv.weight")
        add_concat_bias_f32([vp + "attn.q_proj.bias", vp + "attn.k_proj.bias", vp + "attn.v_proj.bias"], gp + "attn_qkv.bias")
        add_mxfp8_concat([vp + "attn.proj.weight"], gp + "attn_out.weight")
        add_plain(vp + "attn.proj.bias", gp + "attn_out.bias", "F32")

        add_nvfp4_single(vp + "mlp.fc1.weight", gp + "ffn_up.weight")
        add_plain(vp + "mlp.fc1.bias", gp + "ffn_up.bias", "F32")
        add_mxfp8_concat([vp + "mlp.fc2.weight"], gp + "ffn_down.weight")
        add_plain(vp + "mlp.fc2.bias", gp + "ffn_down.bias", "F32")

    cur_off = 0
    for p in plan:
        cur_off = align_up(cur_off, 32)
        p["dst_offset"] = cur_off
        cur_off += p["dst_nbytes"]

    print(
        f"[Blackwell QAT Vision Plan] {len(plan)} tensors ({cur_off / (1024**3):.2f} GiB, MXFP8 + NVFP4 + F16 adapter) -> {out_path}",
        flush=True,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.name}.tmp.{os.getpid()}")
    t0 = time.time()
    file_cache = {}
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
                elif kind == "concat_f32":
                    buf = bytearray()
                    for nm in p["hf_names"]:
                        raw, dtype, shape = read_raw(tensors, nm, file_cache)
                        buf.extend(raw_to_f32_bytes(raw, dtype, int(shape[0])))
                    data = bytes(buf)
                elif kind == "mxfp8":
                    buf = bytearray()
                    for nm in p["hf_names"]:
                        w_raw, _, shape = read_raw(tensors, nm, file_cache)
                        sc_raw, _, _ = read_raw(tensors, nm + "_scale_inv", file_cache)
                        buf.extend(pack_modelopt_mxfp8_to_ggml(w_raw, sc_raw, int(shape[0]), int(shape[1])))
                    data = bytes(buf)
                elif kind == "nvfp4":
                    w_raw, _, _ = read_raw(tensors, p["hf_name"], file_cache)
                    sc_raw, _, _ = read_raw(tensors, p["hf_name"] + "_scale", file_cache)
                    data = pack_modelopt_nvfp4_to_ggml(w_raw, sc_raw, p["nrows"], p["ncols"])
                elif kind == "scalar_f32":
                    val = read_scalar_f32(tensors, p["hf_name"], file_cache)
                    data = struct.pack("<f", val)
                else:
                    raise RuntimeError(f"Unknown kind {kind}")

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

    print(f"[DONE] Wrote {out_path} ({os.path.getsize(out_path) / (1024**3):.2f} GiB) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
