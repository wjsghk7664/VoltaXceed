#!/usr/bin/env python3
"""
Fast GPU Re-Quantizer: `mmproj_f16.gguf` -> Native Volta `VTQ_T4` / `VTQ_T5` / `VTQ_T3P5` / `VTQ_T3` `mmproj` GGUF.
Preserves all GGUF metadata, keeps `v.patch_embd.weight` / `v.position_embd.weight` in exact F16 and all norms/biases
in exact F32, and encodes all 2D encoder/adapter/projection matrices (`K % 128 == 0`) with `libvtq_encoder.so`.
"""
import argparse
import ctypes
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


def align_up(x: int, a: int = 32) -> int:
    return (x + a - 1) & ~(a - 1)


def read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")


def skip_kv_val(f, vt: int):
    fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if vt in fixed:
        f.seek(fixed[vt], 1)
    elif vt == 8:
        n = struct.unpack("<Q", f.read(8))[0]
        f.seek(n, 1)
    elif vt == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        if et in fixed:
            f.seek(fixed[et] * cnt, 1)
        else:
            for _ in range(cnt):
                skip_kv_val(f, et)
    else:
        raise ValueError(f"Unknown GGUF value type {vt}")


def load_vtq_lib(path: str):
    lib = ctypes.CDLL(path)
    fn = lib.vtq128_encode_f16
    fn.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int64,
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_double),
    ]
    fn.restype = ctypes.c_int
    return lib


def main():
    ap = argparse.ArgumentParser(description="Re-quantize F16 mmproj GGUF -> Volta VTQ mmproj GGUF")
    ap.add_argument("in_gguf")
    ap.add_argument("out_gguf")
    ap.add_argument("--quant", default="VTQ_T4", choices=list(VTQ_TYPES.keys()))
    ap.add_argument("--adapter-quant", default="", choices=[""] + list(VTQ_TYPES.keys()) + ["F16"])
    ap.add_argument("--lib", default="", help="Path to libvtq_encoder.so")
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args()

    adapter_quant = args.adapter_quant or args.quant
    lib_path = args.lib
    if not lib_path:
        root = Path(__file__).resolve().parents[2]
        for c in (root / "bin" / "libvtq_encoder.so", root / "build-cuda" / "libvtq_encoder.so"):
            if c.exists():
                lib_path = str(c)
                break
    lib = load_vtq_lib(lib_path)

    t0 = time.time()
    in_path = Path(args.in_gguf)
    out_path = Path(args.out_gguf)
    with open(in_path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF"
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        kv_start = f.tell()
        for _ in range(n_kv):
            _ = read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            skip_kv_val(f, vt)
        kv_end = f.tell()
        f.seek(kv_start)
        kv_raw_bytes = f.read(kv_end - kv_start)

        tensors = []
        for _ in range(n_tensors):
            name = read_str(f)
            ndim = struct.unpack("<I", f.read(4))[0]
            shape = list(struct.unpack(f"<{ndim}Q", f.read(8 * ndim)))
            ttype, rel_off = struct.unpack("<IQ", f.read(12))
            n_elems = 1
            for d in shape:
                n_elems *= d
            src_nbytes = n_elems * (4 if ttype == GGML_F32 else 2)
            tensors.append({
                "name": name, "shape": shape, "src_type": ttype,
                "src_rel_off": rel_off, "n_elems": n_elems, "src_nbytes": src_nbytes,
            })
        src_data_base = align_up(f.tell(), 32)

        cur_off = 0
        for t in tensors:
            cur_off = align_up(cur_off, 32)
            t["dst_rel_off"] = cur_off
            name = t["name"]
            is_adapter = name.startswith("mm.")
            is_2d_enc = (len(t["shape"]) == 2 and (t["shape"][0] % 128 == 0) and t["src_type"] == GGML_F16 and
                         not name.startswith("v.patch_embd") and not name.startswith("v.position_embd"))
            mode = adapter_quant if is_adapter else args.quant
            if is_2d_enc and mode != "F16":
                dt, bb = VTQ_TYPES[mode]
                t["dst_type"] = dt
                t["blk_bytes"] = bb
                t["dst_nbytes"] = (t["n_elems"] // 128) * bb
            else:
                t["dst_type"] = t["src_type"]
                t["blk_bytes"] = 0
                t["dst_nbytes"] = t["src_nbytes"]
            cur_off += t["dst_nbytes"]

        print(f"[mmproj-vtq] Re-quantizing {n_tensors} tensors (quant={args.quant}, adapter={adapter_quant}) "
              f"-> {out_path} ({cur_off / 1048576.0:.1f} MiB)", flush=True)

        sqnr_sum, sqnr_cnt = 0.0, 0
        with open(out_path, "wb") as out:
            out.write(b"GGUF")
            out.write(struct.pack("<IQQ", ver, n_tensors, n_kv))
            out.write(kv_raw_bytes)
            for t in tensors:
                nb = t["name"].encode("utf-8")
                out.write(struct.pack("<Q", len(nb)))
                out.write(nb)
                out.write(struct.pack("<I", len(t["shape"])))
                for d in t["shape"]:
                    out.write(struct.pack("<Q", d))
                out.write(struct.pack("<IQ", t["dst_type"], t["dst_rel_off"]))
            pad = align_up(out.tell(), 32) - out.tell()
            if pad:
                out.write(b"\x00" * pad)
            dst_data_base = out.tell()

            for i, t in enumerate(tensors):
                f.seek(src_data_base + t["src_rel_off"])
                raw = bytearray(f.read(t["src_nbytes"]))
                if t["dst_type"] == t["src_type"]:
                    payload = raw
                else:
                    nb_total = t["n_elems"] // 128
                    bb = t["blk_bytes"]
                    payload = bytearray(nb_total * bb)
                    max_blk = 262144
                    for b0 in range(0, nb_total, max_blk):
                        nb = min(max_blk, nb_total - b0)
                        in_p = ctypes.addressof(ctypes.c_char.from_buffer(raw, b0 * 128 * 2))
                        out_p = ctypes.addressof(ctypes.c_char.from_buffer(payload, b0 * bb))
                        sq = ctypes.c_double(0.0)
                        rc = lib.vtq128_encode_f16(args.device, t["dst_type"], ctypes.c_void_p(in_p),
                                                   ctypes.c_int64(nb), ctypes.c_void_p(out_p), ctypes.byref(sq))
                        if rc != 0:
                            raise RuntimeError(f"vtq128_encode_f16 rc={rc}")
                        sqnr_sum += sq.value
                        sqnr_cnt += 1
                cur = out.tell()
                tgt = dst_data_base + t["dst_rel_off"]
                if tgt > cur:
                    out.write(b"\x00" * (tgt - cur))
                out.write(payload)
                if (i + 1) % 100 == 0 or (i + 1) == n_tensors:
                    print(f"  [{i+1:3d}/{n_tensors}] {out.tell()/1048576.0:6.1f} MiB "
                          f"(avg_sqnr={sqnr_sum/max(1,sqnr_cnt):.2f} dB, {time.time()-t0:.1f}s)", flush=True)

    print(f"[mmproj-vtq] DONE: {out_path} ({out_path.stat().st_size/1048576.0:.1f} MiB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
