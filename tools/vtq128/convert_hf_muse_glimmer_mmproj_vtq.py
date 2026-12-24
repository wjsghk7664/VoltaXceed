#!/usr/bin/env python3
"""
Direct HuggingFace `Muse-Glimmer-1.5-30B` Vision Tower + Adapter + Projection -> Native Volta `VTQ 1.0` / `F16` mmproj GGUF Converter
for VoltaXceed-Dense (`vxd`).

Default Recipe (`--quant VTQ_T4`, 4.125 bpw, ~955 MiB total!):
  - `v.patch_embd.weight` `[1176, 1536]` & `v.position_embd.weight` `[1536, 1024]`: exact `F16` (6.45 MiB)
  - `v.ln_pre` / `v.ln_post` / `v.blk.{0..49}.norm{1,2}` + all attention/MLP biases: exact `F32` (6.1 MiB)
  - 50 Vision Encoder layers (`attn_qkv` fused `[1536, 4608]`, `attn_out` `[1536, 1536]`, `ffn_up` `[1536, 8960]`, `ffn_down` `[8960, 1536]`):
      `VTQ_T4` (~909 MiB, ~22.4 dB SQNR) or `VTQ_T5` (~1.13 GiB) or `F16` (~3.44 GiB)
  - `mm.adapter.fc1` `[6144, 4096]`, `mm.adapter.fc2` `[4096, 4096]`, `mm.projection` `[4096, 6656]`:
      `VTQ_T4` (~34 MiB) or configurable via `--adapter-quant`

Auto-Tier Runtime Placement in `vxd`:
  - Full-VRAM Resident when free VRAM after Text + KV + DFlash-2 fits the mmproj (e.g. lower bpw text, no drafter, or V100-32GB)
  - Hybrid VRAM + Pinned-RAM Async Ping-Pong Streaming when VRAM headroom is tighter (e.g. 4.125 bpw + DFlash-2 on 16GB V100)
"""
import argparse
import ctypes
import json
import os
import struct
import time
from pathlib import Path

GGML_F32 = 0
GGML_F16 = 1
VTQ_TYPES = {
    "VTQ_T2":   (64, 34),
    "VTQ_T2P5": (65, 42),
    "VTQ_T3":   (66, 50),
    "VTQ_T3P5": (67, 58),
    "VTQ_T4":   (68, 66),
    "VTQ_T5":   (69, 82),
}

# GGUF v3 value type tags
VT_UINT32 = 4
VT_INT32 = 5
VT_FLOAT32 = 6
VT_BOOL = 7
VT_STRING = 8
VT_ARRAY = 9


def align_up(x: int, a: int = 32) -> int:
    return (x + a - 1) & ~(a - 1)


def write_str(f, s: str):
    b = s.encode("utf-8")
    f.write(struct.pack("<Q", len(b)))
    f.write(b)


def write_kv(f, key: str, vtype: int, payload: bytes):
    write_str(f, key)
    f.write(struct.pack("<I", vtype))
    f.write(payload)


def kv_str(key: str, val: str):
    b = val.encode("utf-8")
    return (key, VT_STRING, struct.pack("<Q", len(b)) + b)


def kv_u32(key: str, val: int):
    return (key, VT_UINT32, struct.pack("<I", int(val)))


def kv_f32(key: str, val: float):
    return (key, VT_FLOAT32, struct.pack("<f", float(val)))


def kv_arr_u32(key: str, items: list[int]):
    buf = bytearray(struct.pack("<IQ", VT_UINT32, len(items)))
    buf += struct.pack(f"<{len(items)}I", *(int(x) for x in items))
    return (key, VT_ARRAY, bytes(buf))


def bf16_bytes_to_f32_bytes(raw: bytes, n: int) -> bytes:
    try:
        import numpy as np
        u16 = np.frombuffer(raw, dtype=np.uint16, count=n)
        u32 = u16.astype(np.uint32) << np.uint32(16)
        return u32.tobytes()
    except ImportError:
        u16s = struct.unpack_from(f"<{n}H", raw)
        return struct.pack(f"<{n}I", *(u << 16 for u in u16s))


def f32_bytes_to_f16_bytes(f32_raw: bytes, n: int) -> bytes:
    try:
        import numpy as np
        arr = np.frombuffer(f32_raw, dtype=np.float32, count=n)
        return arr.astype(np.float16).tobytes()
    except ImportError:
        vals = struct.unpack_from(f"<{n}f", f32_raw)
        return struct.pack(f"<{n}e", *vals)


def raw_to_f32_bytes(raw: bytes, dtype: str, n: int) -> bytes:
    if dtype == "F32":
        return raw[: n * 4]
    if dtype == "BF16":
        return bf16_bytes_to_f32_bytes(raw, n)
    if dtype == "F16":
        try:
            import numpy as np
            return np.frombuffer(raw, dtype=np.float16, count=n).astype(np.float32).tobytes()
        except ImportError:
            vals = struct.unpack_from(f"<{n}e", raw)
            return struct.pack(f"<{n}f", *vals)
    raise ValueError(f"Unsupported dtype: {dtype}")


def load_vtq_encoder_lib(lib_path: str):
    lib = ctypes.CDLL(lib_path)
    for fn_name in ("vtq128_encode_bf16", "vtq128_encode_f16", "vtq128_encode_f32"):
        fn = getattr(lib, fn_name)
        fn.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_double),
        ]
        fn.restype = ctypes.c_int
    return lib


def load_safetensors_headers(model_dir: Path):
    idx_path = model_dir / "model.safetensors.index.json"
    if idx_path.exists():
        wmap = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        shard_names = sorted(set(wmap.values()))
    else:
        single = model_dir / "model.safetensors"
        if not single.exists():
            raise FileNotFoundError(f"No safetensors found in {model_dir}")
        shard_names = ["model.safetensors"]
        wmap = None

    tensors = {}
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
                    base + meta["data_offsets"][0],
                    base + meta["data_offsets"][1],
                    meta["dtype"],
                    meta["shape"],
                )
    return tensors


def read_hf_tensor_raw(tensors: dict, name: str, file_cache: dict) -> tuple[bytes, str, list[int]]:
    if name not in tensors:
        raise KeyError(f"Missing required vision tensor '{name}'")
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


def encode_vtq_bytes(enc_lib, gpu_id: int, dst_type: int, blk_bytes: int, raw: bytes, dtype: str, n_elems: int) -> tuple[bytes, float]:
    assert n_elems % 128 == 0
    nb_total = n_elems // 128
    max_blk = 262144
    elem_b = 4 if dtype == "F32" else 2
    out = bytearray(nb_total * blk_bytes)
    out_mv = memoryview(out)
    in_buf = bytearray(raw)
    sqnr_sum = 0.0
    chunks = 0
    for b0 in range(0, nb_total, max_blk):
        nb = min(max_blk, nb_total - b0)
        in_off = b0 * 128 * elem_b
        out_off = b0 * blk_bytes
        in_ptr = ctypes.addressof(ctypes.c_char.from_buffer(in_buf, in_off))
        out_ptr = ctypes.addressof(ctypes.c_char.from_buffer(out, out_off))
        sqnr = ctypes.c_double(0.0)
        if dtype == "BF16":
            rc = enc_lib.vtq128_encode_bf16(gpu_id, dst_type, ctypes.c_void_p(in_ptr), ctypes.c_int64(nb), ctypes.c_void_p(out_ptr), ctypes.byref(sqnr))
        elif dtype == "F16":
            rc = enc_lib.vtq128_encode_f16(gpu_id, dst_type, ctypes.c_void_p(in_ptr), ctypes.c_int64(nb), ctypes.c_void_p(out_ptr), ctypes.byref(sqnr))
        elif dtype == "F32":
            rc = enc_lib.vtq128_encode_f32(gpu_id, dst_type, ctypes.c_void_p(in_ptr), ctypes.c_int64(nb), ctypes.c_void_p(out_ptr), ctypes.byref(sqnr))
        else:
            raise ValueError(f"Unsupported input dtype {dtype}")
        if rc != 0:
            raise RuntimeError(f"vtq128_encode failed rc={rc}")
        sqnr_sum += sqnr.value
        chunks += 1
    del out_mv
    return bytes(out), (sqnr_sum / max(1, chunks))


def main():
    ap = argparse.ArgumentParser(description="HF Muse-Glimmer-1.5 Vision Tower -> VoltaXceed-Dense VTQ/F16 mmproj GGUF")
    ap.add_argument("hf_dir", help="Input HuggingFace Muse-Glimmer-1.5-30B directory")
    ap.add_argument("out_gguf", help="Output mmproj GGUF path")
    ap.add_argument("--quant", default="VTQ_T4", choices=list(VTQ_TYPES.keys()) + ["F16"],
                    help="Quantization for 50 vision encoder layers (default: VTQ_T4, ~955 MiB)")
    ap.add_argument("--adapter-quant", default="", choices=[""] + list(VTQ_TYPES.keys()) + ["F16"],
                    help="Optional separate quantization for adapter/projection (defaults to --quant)")
    ap.add_argument("--lib", "--dll", dest="lib", default="", help="Path to libvtq_encoder.so / vtq_encoder.dll")
    ap.add_argument("--device", type=int, default=0, help="CUDA device ID for VTQ encoding")
    args = ap.parse_args()

    adapter_quant = args.adapter_quant if args.adapter_quant else args.quant
    need_vtq = (args.quant != "F16") or (adapter_quant != "F16")

    enc_lib = None
    if need_vtq:
        lib_path = args.lib
        if not lib_path:
            script_root = Path(__file__).resolve().parents[2]
            for cand in (
                script_root / "bin" / "libvtq_encoder.so",
                script_root / "build-cuda" / "libvtq_encoder.so",
                script_root / "build-cuda" / "vtq_encoder.dll",
            ):
                if cand.exists():
                    lib_path = str(cand)
                    break
        if not lib_path:
            raise FileNotFoundError("Could not locate libvtq_encoder.so; pass --lib <path>")
        enc_lib = load_vtq_encoder_lib(lib_path)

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

    # Look up image_start / image_end from tokenizer.json if present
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
        kv_str("general.name", f"{model_dir.name}-Vision"),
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

    def add_single(hf_name: str, gguf_name: str, mode: str):
        _, _, _, _, shape = tensors[hf_name]
        if len(shape) == 1:
            gguf_shape = [int(shape[0])]
            n_elems = int(shape[0])
        elif len(shape) == 2:
            gguf_shape = [int(shape[1]), int(shape[0])]
            n_elems = int(shape[0]) * int(shape[1])
        else:
            raise ValueError(f"Unsupported rank {shape} for {hf_name}")

        if mode == "F32":
            dst_type, dst_nbytes = GGML_F32, n_elems * 4
        elif mode == "F16":
            dst_type, dst_nbytes = GGML_F16, n_elems * 2
        else:
            assert len(gguf_shape) == 2 and (gguf_shape[0] % 128 == 0), f"VTQ requires K%128==0 for {gguf_name} {gguf_shape}"
            dst_type, blk_bytes = VTQ_TYPES[mode]
            dst_nbytes = (n_elems // 128) * blk_bytes

        plan.append({
            "kind": "single",
            "hf_names": [hf_name],
            "gguf_name": gguf_name,
            "gguf_shape": gguf_shape,
            "n_elems": n_elems,
            "mode": mode,
            "dst_type": dst_type,
            "dst_nbytes": dst_nbytes,
        })

    def add_concat(hf_names: list[str], gguf_name: str, mode: str):
        shapes = [tensors[n][4] for n in hf_names]
        rank = len(shapes[0])
        if rank == 1:
            total_len = sum(int(s[0]) for s in shapes)
            gguf_shape = [total_len]
            n_elems = total_len
        elif rank == 2:
            ncols = int(shapes[0][1])
            nrows = sum(int(s[0]) for s in shapes)
            for s in shapes:
                assert int(s[1]) == ncols
            gguf_shape = [ncols, nrows]
            n_elems = nrows * ncols
        else:
            raise ValueError(f"Unsupported concat rank for {gguf_name}")

        if mode == "F32":
            dst_type, dst_nbytes = GGML_F32, n_elems * 4
        elif mode == "F16":
            dst_type, dst_nbytes = GGML_F16, n_elems * 2
        else:
            assert len(gguf_shape) == 2 and (gguf_shape[0] % 128 == 0)
            dst_type, blk_bytes = VTQ_TYPES[mode]
            dst_nbytes = (n_elems // 128) * blk_bytes

        plan.append({
            "kind": "concat",
            "hf_names": hf_names,
            "gguf_name": gguf_name,
            "gguf_shape": gguf_shape,
            "n_elems": n_elems,
            "mode": mode,
            "dst_type": dst_type,
            "dst_nbytes": dst_nbytes,
        })

    # Patch embedder + pre/post norms
    add_single("model.vision_tower.patch_embedder.patch_embedding.weight", "v.patch_embd.weight", "F16")
    add_single("model.vision_tower.patch_embedder.position_embedding_table.weight", "v.position_embd.weight", "F16")
    add_single("model.vision_tower.ln_pre.weight", "v.ln_pre.weight", "F32")
    add_single("model.vision_tower.ln_pre.bias", "v.ln_pre.bias", "F32")
    add_single("model.vision_tower.ln_post.weight", "v.ln_post.weight", "F32")
    add_single("model.vision_tower.ln_post.bias", "v.ln_post.bias", "F32")

    # 50 Vision Encoder layers (Q/K/V fused into single contiguous attn_qkv matrix!)
    for l in range(n_layer):
        p = f"model.vision_tower.layers.{l}"
        g = f"v.blk.{l}"
        add_single(f"{p}.norm1.weight", f"{g}.norm1.weight", "F32")
        add_single(f"{p}.norm1.bias", f"{g}.norm1.bias", "F32")
        add_single(f"{p}.norm2.weight", f"{g}.norm2.weight", "F32")
        add_single(f"{p}.norm2.bias", f"{g}.norm2.bias", "F32")
        add_concat([f"{p}.attn.q_proj.weight", f"{p}.attn.k_proj.weight", f"{p}.attn.v_proj.weight"],
                   f"{g}.attn_qkv.weight", args.quant)
        add_concat([f"{p}.attn.q_proj.bias", f"{p}.attn.k_proj.bias", f"{p}.attn.v_proj.bias"],
                   f"{g}.attn_qkv.bias", "F32")
        add_single(f"{p}.attn.proj.weight", f"{g}.attn_out.weight", args.quant)
        add_single(f"{p}.attn.proj.bias", f"{g}.attn_out.bias", "F32")
        add_single(f"{p}.mlp.fc1.weight", f"{g}.ffn_up.weight", args.quant)
        add_single(f"{p}.mlp.fc1.bias", f"{g}.ffn_up.bias", "F32")
        add_single(f"{p}.mlp.fc2.weight", f"{g}.ffn_down.weight", args.quant)
        add_single(f"{p}.mlp.fc2.bias", f"{g}.ffn_down.bias", "F32")

    # Vision adapter + multimodal projection
    add_single("model.vision_adapter.fc1.weight", "mm.adapter.fc1.weight", adapter_quant)
    add_single("model.vision_adapter.fc2.weight", "mm.adapter.fc2.weight", adapter_quant)
    add_single("model.vision_projection.weight", "mm.projection.weight", adapter_quant)

    cur_off = 0
    for item in plan:
        cur_off = align_up(cur_off, 32)
        item["rel_off"] = cur_off
        cur_off += item["dst_nbytes"]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(
        f"[mmproj] Exporting {len(plan)} tensors ({n_layer}L, quant={args.quant}, adapter={adapter_quant}) "
        f"-> {out_path} ({cur_off / 1048576.0:.1f} MiB payload)",
        flush=True,
    )

    file_cache = {}
    sqnr_sum = 0.0
    sqnr_cnt = 0
    try:
        with open(out_path, "wb") as out:
            out.write(b"GGUF")
            out.write(struct.pack("<I", 3))
            out.write(struct.pack("<Q", len(plan)))
            out.write(struct.pack("<Q", len(kvs)))
            for k, vt, payload in kvs:
                write_kv(out, k, vt, payload)
            for item in plan:
                write_str(out, item["gguf_name"])
                sh = item["gguf_shape"]
                out.write(struct.pack("<I", len(sh)))
                for d in sh:
                    out.write(struct.pack("<Q", d))
                out.write(struct.pack("<I", item["dst_type"]))
                out.write(struct.pack("<Q", item["rel_off"]))
            pad = align_up(out.tell(), 32) - out.tell()
            if pad:
                out.write(b"\x00" * pad)
            data_base = out.tell()

            for idx, item in enumerate(plan):
                if item["kind"] == "single":
                    raw, dtype, _ = read_hf_tensor_raw(tensors, item["hf_names"][0], file_cache)
                else:
                    parts = []
                    dtype = None
                    for hn in item["hf_names"]:
                        r, dt, _ = read_hf_tensor_raw(tensors, hn, file_cache)
                        if dtype is None:
                            dtype = dt
                        elif dtype != dt:
                            raise ValueError(f"Mismatched dtypes in concat {item['gguf_name']}: {dtype} vs {dt}")
                        parts.append(r)
                    raw = b"".join(parts)

                mode = item["mode"]
                if mode == "F32":
                    payload = raw_to_f32_bytes(raw, dtype, item["n_elems"])
                elif mode == "F16":
                    if dtype == "F16":
                        payload = raw
                    else:
                        f32_b = raw_to_f32_bytes(raw, dtype, item["n_elems"])
                        payload = f32_bytes_to_f16_bytes(f32_b, item["n_elems"])
                else:
                    dst_type, blk_bytes = VTQ_TYPES[mode]
                    payload, sqnr = encode_vtq_bytes(enc_lib, args.device, dst_type, blk_bytes, raw, dtype, item["n_elems"])
                    sqnr_sum += sqnr
                    sqnr_cnt += 1

                assert len(payload) == item["dst_nbytes"], f"Size mismatch on {item['gguf_name']}: {len(payload)} vs {item['dst_nbytes']}"
                cur = out.tell()
                target_pos = data_base + item["rel_off"]
                if target_pos > cur:
                    out.write(b"\x00" * (target_pos - cur))
                out.write(payload)

                if (idx + 1) % 60 == 0 or (idx + 1) == len(plan):
                    avg_sqnr = (sqnr_sum / sqnr_cnt) if sqnr_cnt else 0.0
                    print(
                        f"  [{idx + 1:3d}/{len(plan)}] {out.tell() / 1048576.0:6.1f} MiB written "
                        f"(avg_sqnr={avg_sqnr:.2f} dB, {time.time() - t0:.1f}s)",
                        flush=True,
                    )
    finally:
        for f in file_cache.values():
            f.close()

    total_mib = out_path.stat().st_size / 1048576.0
    print(f"[mmproj] DONE: {out_path} ({total_mib:.1f} MiB) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
