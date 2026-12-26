#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Comprehensive synthetic unit test suite for all staged CUDAXceed converter & verification tools:
  1. scripts/fitq_strip_vision.py (FITQ 1.0 + FITQ 2.0 multi-shard & mixed-shard)
  2. tools/turing/verify_turingq_imma4.py (self-test + pack-npy/verify-tq4 + 1-bit-flip rejection)
  3. tools/hy4/convert_hf_hy4_flash_vtq.py (Hy4.1-flash VTQ GGUF + split shards + Engram sidecar)
  4. tools/ds41/convert_hf_ds41_vtq.py (DeepSeek-V4.1 MXFP4/FP8/BF16 -> VTQ GGUF + split + DSpark/Vision/Engram)
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

STAGING_ROOT = Path(__file__).resolve().parents[1]
_SCRATCH_CAND = Path(os.environ["VX_TEST_TMPDIR"]) if os.environ.get("VX_TEST_TMPDIR") else (STAGING_ROOT.parent / "scratch")
SCRATCH_ROOT: Path | None = _SCRATCH_CAND if _SCRATCH_CAND.is_dir() else None


def _find_first_existing(cands: list[Path]) -> Path | None:
    for p in cands:
        if p.is_file():
            return p
    return None


ASSEMBLER_SCRIPT = _find_first_existing([
    STAGING_ROOT.parent / "fitq-engram-assembler" / "fitq_assemble.py",
    STAGING_ROOT.parent / "quant-upgrades" / "fitq-engram-assembler" / "fitq_assemble.py",
])
VTQ_CODEC_PATH = _find_first_existing([
    *( [Path(os.environ["VTQ_CODEC_PATH"])] if os.environ.get("VTQ_CODEC_PATH") else [] ),
    STAGING_ROOT / "tools" / "vtq128" / "vtq_codec.py",
    STAGING_ROOT.parent / "VTQ" / "python" / "vtq_codec.py",
    STAGING_ROOT.parent / "quant-upgrades" / "VTQ" / "python" / "vtq_codec.py",
])

STRIP_VISION_SCRIPT = STAGING_ROOT / "scripts" / "fitq_strip_vision.py"
TURING_SCRIPT = STAGING_ROOT / "tools" / "turing" / "verify_turingq_imma4.py"
HY4_SCRIPT = STAGING_ROOT / "tools" / "hy4" / "convert_hf_hy4_flash_vtq.py"
DS41_SCRIPT = STAGING_ROOT / "tools" / "ds41" / "convert_hf_ds41_vtq.py"


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]], metadata: dict[str, str] | None = None) -> None:
    hdr: dict[str, Any] = {}
    if metadata is not None:
        hdr["__metadata__"] = metadata
    cur = 0
    blobs: list[bytes] = []
    for name, (dtype, shape, raw) in tensors.items():
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [cur, cur + len(raw)]}
        blobs.append(raw)
        cur += len(raw)
    hbytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        for b in blobs:
            f.write(b)


def _f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    u = np.ascontiguousarray(arr, dtype="<f4").view("<u4")
    return (((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2")).tobytes()


def _parse_gguf(path: Path) -> dict[str, Any]:
    """Minimal strict GGUF v3 binary parser for schema & payload verification."""
    data = path.read_bytes()
    assert data[:4] == b"GGUF", f"Bad magic in {path}"
    ver, n_tensors, n_kv = struct.unpack_from("<IQQ", data, 4)
    assert ver == 3, f"Expected GGUF v3, got {ver}"
    pos = 24

    def r_u8():
        nonlocal pos
        v = data[pos]; pos += 1; return v

    def r_i32():
        nonlocal pos
        v = struct.unpack_from("<i", data, pos)[0]; pos += 4; return v

    def r_u32():
        nonlocal pos
        v = struct.unpack_from("<I", data, pos)[0]; pos += 4; return v

    def r_f32():
        nonlocal pos
        v = struct.unpack_from("<f", data, pos)[0]; pos += 4; return v

    def r_i64():
        nonlocal pos
        v = struct.unpack_from("<q", data, pos)[0]; pos += 8; return v

    def r_u64():
        nonlocal pos
        v = struct.unpack_from("<Q", data, pos)[0]; pos += 8; return v

    def r_str():
        n = r_u64()
        nonlocal pos
        s = data[pos : pos + n].decode("utf-8")
        pos += n
        return s

    def r_val(vt: int):
        if vt == 0: return r_u8()
        if vt == 4: return r_u32()
        if vt == 5: return r_i32()
        if vt == 6: return r_f32()
        if vt == 7: return bool(r_u8())
        if vt == 8: return r_str()
        if vt == 10: return r_u64()
        if vt == 11: return r_i64()
        if vt == 9:
            et = r_u32()
            cnt = r_u64()
            return [r_val(et) for _ in range(cnt)]
        raise ValueError(f"Unsupported GGUF value type {vt}")

    kvs: dict[str, Any] = {}
    for _ in range(n_kv):
        k = r_str()
        vt = r_u32()
        kvs[k] = r_val(vt)

    align = int(kvs.get("general.alignment", 32))
    tensors: dict[str, dict[str, Any]] = {}
    for _ in range(n_tensors):
        name = r_str()
        nd = r_u32()
        ne = [r_u64() for _ in range(nd)]
        gtype = r_u32()
        rel_off = r_u64()
        tensors[name] = {"ne": ne, "gtype": gtype, "rel_off": rel_off}

    data_base = (pos + align - 1) & ~(align - 1)
    assert data_base <= len(data)
    for t in tensors.values():
        t["abs_off"] = data_base + t["rel_off"]
        assert t["abs_off"] % align == 0, f"Unaligned tensor offset {t['abs_off']}"
    return {"kvs": kvs, "tensors": tensors, "data": data, "data_base": data_base}


def _ggml_tensor_nbytes(gtype: int, ne: list[int]) -> int:
    table = {
        0: (1, 4), 1: (1, 2), 8: (32, 34), 24: (1, 1), 26: (1, 4), 27: (1, 8), 30: (1, 2),
        64: (128, 34), 65: (128, 42), 66: (128, 50), 67: (128, 58), 68: (128, 66), 69: (128, 82),
    }
    blk, bbytes = table[gtype]
    assert ne[0] % blk == 0
    rows = 1
    for d in ne[1:]:
        rows *= d
    return (ne[0] // blk) * bbytes * rows


class TestFitqStripVision(unittest.TestCase):
    def setUp(self):
        self.mod = _load_mod("fitq_strip_vision_staged", STRIP_VISION_SCRIPT)

    def _build_synthetic_v1(self, path: Path, include_vision: bool = True) -> None:
        m = self.mod
        entries = [
            ("model.layers.0.mlp.weight", "other", b"\x11" * 256, [16, 16]),
        ]
        if include_vision:
            entries.append(("model.vision_tower.encoder.weight", "vision", b"\x22" * 256, [16, 16]))
            entries.append(("model.multi_modal_projector.linear.weight", "vision", b"\x33" * 128, [8, 16]))
        entries.sort(key=lambda x: x[0])

        tmeta: dict[str, Any] = {}
        tsha: dict[str, str] = {}
        payload = bytearray()
        cur = 0
        for nm, role, blob, shp in entries:
            off = 0 if cur == 0 else m.align64(cur)
            if off > cur:
                payload += b"\x00" * (off - cur)
            payload += blob
            tmeta[nm] = {
                "kind": "raw",
                "dtype": "bf16",
                "role": role,
                "shape": shp,
                "parts": {"raw": [off, len(blob)]},
            }
            tsha[nm] = hashlib.sha256(blob).hexdigest()
            cur = off + len(blob)

        tsha_json = json.dumps(tsha, separators=(",", ":"), ensure_ascii=False, sort_keys=True)
        tensors_json = json.dumps(tmeta, separators=(",", ":"), ensure_ascii=False, sort_keys=True)
        wsha = hashlib.sha256(
            ('{"tensor_sha256":' + tsha_json + ',"tensors":' + tensors_json + "}").encode("utf-8")
        ).hexdigest()
        hdr = {
            "format": "FITQ",
            "version": 1,
            "meta": {
                "model": "synth-v1",
                "tensor_sha256": tsha,
                "weights_sha256": wsha,
                "signature": "0" * 64,
            },
            "tensors": tmeta,
        }
        h_zero = json.dumps(hdr, separators=(",", ":"), ensure_ascii=False, sort_keys=True)
        sig = hashlib.sha256(h_zero.encode("utf-8")).hexdigest()
        hdr["meta"]["signature"] = sig
        h_signed = json.dumps(hdr, separators=(",", ":"), ensure_ascii=False, sort_keys=True).encode("utf-8")
        pad = m.align64(16 + len(h_signed)) - (16 + len(h_signed))
        with open(path, "wb") as f:
            f.write(b"FITQ" + struct.pack("<IQ", 1, len(h_signed) + pad))
            f.write(h_signed + b" " * pad)
            f.write(payload)

    def _write_v2_shard_from_specs(
        self,
        shard_path: Path,
        specs: list[tuple[str, str, list[int], bytes]],
    ) -> dict[str, Any]:
        m = self.mod
        items = [(ln, "data", ln, "BF16", shp, len(blob)) for ln, _, shp, blob in specs]
        blob_map = {ln: blob for ln, _, _, blob in specs}
        layout = m._build_st_shard_layout_v2(items, snapshot="2.0")
        with open(shard_path, "wb") as f:
            f.write(layout["header_prefix"])
            data_pos = 0
            for ln, _, rel_off, nb in layout["ordered_parts"]:
                if rel_off > data_pos:
                    f.write(b"\x00" * (rel_off - data_pos))
                    data_pos = rel_off
                f.write(blob_map[ln])
                data_pos += nb
            if layout["spad"] > 0:
                f.write(b"\x00" * layout["spad"])
        return {
            "bytes": shard_path.stat().st_size,
            "data_offset": layout["data_offset"],
            "file": shard_path.name,
            "sha256": m.sha256_file(shard_path),
        }

    def _build_synthetic_v2(self, folder: Path, mixed_single_shard: bool = False) -> None:
        m = self.mod
        folder.mkdir(parents=True, exist_ok=True)
        b_txt = np.arange(128, dtype="<u2").tobytes()  # 256 B
        b_vis = (np.arange(128, dtype="<u2") + 1000).tobytes()  # 256 B
        b_mm = (np.arange(64, dtype="<u2") + 2000).tobytes()  # 128 B

        spec_txt = ("model.layers.0.mlp.weight", "other", [8, 16], b_txt)
        spec_vis = ("model.vision_tower.patch.weight", "vision", [8, 16], b_vis)
        spec_mm = ("model.multi_modal_projector.weight", "vision", [8, 8], b_mm)

        shards_meta: list[dict[str, Any]] = []
        tmeta: dict[str, Any] = {}
        tsha: dict[str, str] = {}
        wmap: dict[str, str] = {}

        if mixed_single_shard:
            groups = [("model.safetensors", [spec_txt, spec_vis, spec_mm])]
        else:
            groups = [
                ("model-00001-of-00002.safetensors", [spec_txt]),
                ("model-00002-of-00002.safetensors", [spec_vis, spec_mm]),
            ]

        for si, (sname, specs) in enumerate(groups):
            sinfo = self._write_v2_shard_from_specs(folder / sname, specs)
            shards_meta.append(sinfo)
            for ln, role, shp, blob in specs:
                tmeta[ln] = {
                    "kind": "exact",
                    "dtype": "BF16",
                    "layer": 0 if role != "vision" else None,
                    "role": role,
                    "shape": shp,
                    "shard": si,
                    "parts": {"data": ln},
                }
                tsha[ln] = hashlib.sha256(blob).hexdigest()
                wmap[ln] = sname

        total_sz = sum(len(b) for _, _, _, b in [spec_txt, spec_vis, spec_mm])
        (folder / m._index_name_v2(shards_meta)).write_bytes(m._build_st_index_v2(wmap, total_sz, "2.0"))

        signed, doc = m._sign_manifest_v2(
            tmeta,
            tsha,
            shards_meta,
            {
                "model": "synth-v2",
                "snapshot": "2.0",
                "partial": None,
                "names": {
                    "embedding": "model.embed_tokens.weight",
                    "experts": "mlp.experts",
                    "head": "lm_head.weight",
                    "layers": "model.layers",
                },
            },
        )
        (folder / "fitq_manifest.json").write_bytes(signed)
        (folder / "config.json").write_text(
            json.dumps({
                "architectures": ["SynthV2"],
                "quantization_config": {
                    "quant_method": "fitq",
                    "format_version": "2.0",
                    "weights_sha256": doc["meta"]["weights_sha256"],
                },
            }),
            encoding="utf-8",
        )

    def test_v1_strip_and_negative_no_vision(self):
        with tempfile.TemporaryDirectory(dir=SCRATCH_ROOT) as td:
            tdp = Path(td)
            src = tdp / "in.fitq"
            dst = tdp / "out.fitq"
            self._build_synthetic_v1(src, include_vision=True)
            rc = self.mod.main([str(src), str(dst)])
            self.assertEqual(rc, 0)
            self.assertTrue(dst.is_file())
            n_t, n_p = self.mod.verify_fitq_container(dst, verify_payload=True)
            self.assertEqual((n_t, n_p), (1, 1))

            # Negative: no vision tensors -> must fail cleanly
            src_novis = tdp / "novis.fitq"
            self._build_synthetic_v1(src_novis, include_vision=False)
            with self.assertRaises(ValueError):
                self.mod.strip_fitq_vision(src_novis, tdp / "novis_out.fitq", verify=False)

    def test_v2_multishard_and_mixed_shard_strip(self):
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        with tempfile.TemporaryDirectory(dir=SCRATCH_ROOT) as td:
            tdp = Path(td)
            # 1) Multi-shard: dedicated vision shard dropped, text shard hardlinked via --link-mode auto
            src_ms = tdp / "v2_ms"
            dst_ms = tdp / "v2_ms_stripped"
            self._build_synthetic_v2(src_ms, mixed_single_shard=False)
            # P0-1 regression: unrelated *.safetensors in output dir MUST NOT be deleted!
            dst_ms.mkdir(parents=True, exist_ok=True)
            unrelated_adapter = dst_ms / "adapter_model.safetensors"
            unrelated_adapter.write_bytes(b"KEEP_UNRELATED_ADAPTER")
            rc = self.mod.main([str(src_ms), str(dst_ms), "--link-mode", "auto", "--copy-companions"])
            self.assertEqual(rc, 0)
            self.assertTrue((dst_ms / "fitq_manifest.json").is_file())
            self.assertTrue((dst_ms / "config.json").is_file())
            self.assertFalse((dst_ms / "model-00002-of-00002.safetensors").exists())
            self.assertTrue(unrelated_adapter.is_file(), "Unrelated adapter_model.safetensors was deleted!")
            self.assertEqual(unrelated_adapter.read_bytes(), b"KEEP_UNRELATED_ADAPTER")
            v_res = self.mod.verify_fitq_v2_folder(dst_ms / "fitq_manifest.json", verify_payload=True)
            self.assertEqual(len(v_res["tensors"]), 1)
            self.assertEqual(len(v_res["shards"]), 1)
            # Overwriting an existing 2-shard FITQ folder cleans ONLY manifest-owned stale shards, never adapters.
            dst_ow = tdp / "v2_overwrite"
            self._build_synthetic_v2(dst_ow, mixed_single_shard=False)
            ow_adapter = dst_ow / "adapter_model.safetensors"
            ow_adapter.write_bytes(b"KEEP_OVERWRITE_ADAPTER")
            rc_ow = self.mod.main([str(src_ms), str(dst_ow), "--copy-companions"])
            self.assertEqual(rc_ow, 0)
            self.assertFalse((dst_ow / "model-00001-of-00002.safetensors").exists())
            self.assertFalse((dst_ow / "model-00002-of-00002.safetensors").exists())
            self.assertTrue((dst_ow / "model.safetensors").is_file())
            self.assertTrue(ow_adapter.is_file(), "Unrelated adapter deleted during FITQ dir overwrite!")
            self.assertEqual(ow_adapter.read_bytes(), b"KEEP_OVERWRITE_ADAPTER")
            # Cross-verify with fitq-engram-assembler v2 cryptographic verifier CLI when present!
            if ASSEMBLER_SCRIPT is not None:
                rv = subprocess.run(
                    [sys.executable, str(ASSEMBLER_SCRIPT), "verify", str(dst_ms)],
                    capture_output=True, text=True, env=env,
                )
                self.assertEqual(rv.returncode, 0, f"assembler --verify failed:\n{rv.stdout}\n{rv.stderr}")
            cfg_out = json.loads((dst_ms / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg_out["quantization_config"]["weights_sha256"], v_res["meta"]["weights_sha256"])

            # 2) Single-shard mixed: repacks text tensor with 256B + 16 KiB shard alignment
            src_mix = tdp / "v2_mix"
            dst_mix = tdp / "v2_mix_stripped"
            self._build_synthetic_v2(src_mix, mixed_single_shard=True)
            rc2 = self.mod.main([str(src_mix), str(dst_mix)])
            self.assertEqual(rc2, 0)
            v_mix = self.mod.verify_fitq_v2_folder(dst_mix / "fitq_manifest.json", verify_payload=True)
            self.assertEqual(len(v_mix["tensors"]), 1)
            self.assertEqual(v_mix["meta"]["weights_sha256"], v_res["meta"]["weights_sha256"])  # layout-invariant!
            if ASSEMBLER_SCRIPT is not None:
                rv2 = subprocess.run(
                    [sys.executable, str(ASSEMBLER_SCRIPT), "verify", str(dst_mix)],
                    capture_output=True, text=True, env=env,
                )
                self.assertEqual(rv2.returncode, 0, f"assembler --verify (mixed) failed:\n{rv2.stdout}\n{rv2.stderr}")


class TestTuringQImma4(unittest.TestCase):
    def test_self_test_and_tq4_roundtrip_and_bitflip(self):
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        r0 = subprocess.run([sys.executable, str(TURING_SCRIPT), "self-test"], capture_output=True, text=True, env=env)
        self.assertEqual(r0.returncode, 0, f"self-test failed:\n{r0.stdout}\n{r0.stderr}")
        self.assertIn("ALL SELF-TESTS PASSED", r0.stdout)

        with tempfile.TemporaryDirectory(dir=SCRATCH_ROOT) as td:
            tdp = Path(td)
            rng = np.random.default_rng(75)
            w = (rng.standard_normal((32, 256)) * 0.1).astype(np.float32)
            npy_p = tdp / "w.npy"
            tq4_p = tdp / "w.tq4"
            np.save(npy_p, w)

            r1 = subprocess.run([sys.executable, str(TURING_SCRIPT), "pack-npy", str(npy_p), str(tq4_p)], capture_output=True, text=True, env=env)
            self.assertEqual(r1.returncode, 0, r1.stderr)
            r2 = subprocess.run([sys.executable, str(TURING_SCRIPT), "verify-tq4", str(tq4_p), "--ref-npy", str(npy_p)], capture_output=True, text=True, env=env)
            self.assertEqual(r2.returncode, 0, r2.stderr)
            self.assertIn("valid TQ4", r2.stdout)

            # Negative: 1-bit flip in packed TQ4 payload MUST fail verify-tq4!
            corrupt = bytearray(tq4_p.read_bytes())
            corrupt[-17] ^= 0x04
            tq4_bad = tdp / "w_bad.tq4"
            tq4_bad.write_bytes(bytes(corrupt))
            r3 = subprocess.run([sys.executable, str(TURING_SCRIPT), "verify-tq4", str(tq4_bad)], capture_output=True, text=True, env=env)
            self.assertNotEqual(r3.returncode, 0, "Bit-flipped .tq4 MUST fail verify-tq4")


@unittest.skipIf(VTQ_CODEC_PATH is None, "vtq_codec.py not available (set VTQ_CODEC_PATH)")
class TestHy4FlashVtqConverter(unittest.TestCase):
    def setUp(self):
        self.hy4 = _load_mod("convert_hf_hy4_flash_vtq_staged", HY4_SCRIPT)
        self.vtq = _load_mod("vtq_codec_ref", VTQ_CODEC_PATH)

    def _build_synthetic_hy4_dir(self, root: Path) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(4041)
        D = 128
        V = 64
        Q_RANK = 64
        KV_RANK = 64
        NOPE = 32
        ROPE = 32
        V_DIM = 32
        H_DSA = 2
        H_SWA = 4
        IDX_H = 2
        IDX_D = 64
        DENSE_FF = 128
        LAT = 128
        EXP_FF = 128
        N_EXP = 4
        PLE_DIM = 96

        cfg = {
            "num_hidden_layers": 3,
            "hidden_size": D,
            "vocab_size": V,
            "max_position_embeddings": 4096,
            "hc_mult": 4,
            "q_lora_rank": Q_RANK,
            "kv_lora_rank": KV_RANK,
            "qk_nope_head_dim": NOPE,
            "qk_rope_head_dim": ROPE,
            "v_head_dim": V_DIM,
            "num_attention_heads": H_DSA,
            "swa_num_attention_heads": H_SWA,
            "sliding_window": 512,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000000.0,
            "swa_rope_theta": 10000.0,
            "layer_types": ["deepseek_sparse_attention", "deepseek_sparse_attention", "sliding_attention"],
            "compressed_indexer_num_attention_heads": IDX_H,
            "compressed_indexer_head_dim": IDX_D,
            "compressed_indexer_compress_ratio": 4,
            "compressed_indexer_candidate_topk": 128,
            "intermediate_size": DENSE_FF,
            "first_k_dense_replace": 1,
            "n_routed_experts": N_EXP,
            "num_experts_per_tok": 2,
            "routed_expert_hidden_size": LAT,
            "moe_intermediate_size": EXP_FF,
            "shared_intermediate_size": EXP_FF,
            "routed_scaling_factor": 3.998,
            "norm_topk_prob": True,
            "swiglu_limit": 10.0,
            "engram_layer_ids": [2],  # 1-based -> 0-based [1]
            "engram_max_ngram_size": 3,
            "engram_n_head_per_ngram": 8,
            "engram_n_embed_per_ngram": 8 * PLE_DIM,
            "pad_token_id": 2,
            "image_token_id": 5,
            "bos_token_id": 0,
            "eos_token_id": 1,
        }
        (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        (root / "tokenizer.json").write_text(json.dumps({
            "model": {"vocab": {f"tok{i}": i for i in range(V)}, "merges": ["t o", "k 0"]},
            "added_tokens": [{"id": 0, "content": "<bos>", "special": True}, {"id": 1, "content": "<eos>", "special": True}],
        }), encoding="utf-8")
        (root / "engram_meta.json").write_text(json.dumps({
            "token_map": list(range(V)),
            "pad_token_id": 2,
            "image_token_id": 5,
            "ple_layers": [1],
            "layer_multipliers": [131, 257, 521],
            "head_vocab_sizes": [11 + 2 * c for c in range(16)],
            "head_offsets": [c * 2 for c in range(16)],
        }), encoding="utf-8")

        st: dict[str, tuple[str, list[int], bytes]] = {}
        ref_mats: dict[str, np.ndarray] = {}

        def add_bf16(name: str, shape: list[int], save_ref: bool = False):
            a = (rng.standard_normal(shape) * 0.08).astype(np.float32)
            if save_ref:
                ref_mats[name] = a
            st[name] = ("BF16", shape, _f32_to_bf16_bytes(a))

        def add_f32(name: str, shape: list[int]):
            a = (rng.standard_normal(shape) * 0.1).astype("<f4")
            st[name] = ("F32", shape, a.tobytes())

        add_bf16("model.embed_tokens.weight", [V, D])
        add_bf16("lm_head.weight", [V, D])
        add_f32("model.norm.weight", [D])
        add_f32("model.output_hc_fn.weight", [4, D])
        add_f32("model.output_hc_base.weight", [4])
        add_f32("model.output_hc_scale.weight", [1])
        add_bf16("per_layer_token_embd.weight", [64, PLE_DIM])

        for l in range(3):
            lp = f"model.layers.{l}."
            is_dsa = (l in (0, 1))
            nh = H_DSA if is_dsa else H_SWA
            for role in ("hc_attn_fn", "hc_attn_base", "hc_attn_scale", "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale"):
                add_f32(f"{lp}{role}.weight", [4])
            for nm, shp in (
                ("input_layernorm.weight", [D]),
                ("post_attention_layernorm.weight", [D]),
                ("pre_feedforward_layernorm.weight", [D]),
                ("post_feedforward_layernorm.weight", [D]),
                ("self_attn.q_a_layernorm.weight", [Q_RANK]),
                ("self_attn.kv_a_layernorm.weight", [KV_RANK]),
                ("self_attn.sinks", [nh]),
            ):
                add_f32(lp + nm, shp)
            add_bf16(lp + "self_attn.q_a_proj.weight", [Q_RANK, D])
            add_bf16(lp + "self_attn.q_b_proj.weight", [nh * (NOPE + ROPE), Q_RANK])
            add_bf16(lp + "self_attn.kv_a_proj_with_mqa.weight", [KV_RANK + ROPE, D])
            if l == 1:
                # Test automatic fused kv_b_proj split + transpose!
                add_bf16(lp + "self_attn.kv_b_proj.weight", [nh * (NOPE + V_DIM), KV_RANK])
            else:
                add_bf16(lp + "self_attn.k_b_proj.weight", [nh * KV_RANK, NOPE])
                add_bf16(lp + "self_attn.v_b_proj.weight", [nh * V_DIM, KV_RANK])
            add_bf16(lp + "self_attn.gate_proj.weight", [nh * V_DIM, D])
            add_bf16(lp + "self_attn.o_proj.weight", [D, nh * V_DIM])

            if is_dsa:
                add_bf16(lp + "self_attn.indexer.wq_b.weight", [IDX_H * IDX_D, Q_RANK])
                add_bf16(lp + "self_attn.indexer.wk.weight", [IDX_D, D])
                add_f32(lp + "self_attn.indexer.k_norm.weight", [IDX_D])
                add_f32(lp + "self_attn.indexer.weights_proj.weight", [IDX_H, D])
                for r in ("value_proj", "gate_proj", "ape", "norm"):
                    add_f32(f"{lp}self_attn.indexer.compressor.{r}.weight", [IDX_D])

            if l == 1:
                add_f32(lp + "engram.lookup_norm.weight", [16 * PLE_DIM])
                add_bf16(lp + "engram.kv_proj.weight", [5 * D, 16 * PLE_DIM])
                add_f32(lp + "engram.kv_b_proj.weight", [5 * D])
                add_f32(lp + "engram.gate.weight", [D])
                add_f32(lp + "engram.pre_gamma.weight", [D])
                add_f32(lp + "engram.hc_scale.weight", [4])

            if l == 0:
                add_bf16(lp + "mlp.gate_proj.weight", [DENSE_FF, D])
                add_bf16(lp + "mlp.up_proj.weight", [DENSE_FF, D])
                add_bf16(lp + "mlp.down_proj.weight", [D, DENSE_FF])
            else:
                add_f32(lp + "mlp.gate.weight", [N_EXP, D])
                add_f32(lp + "mlp.gate.e_score_correction_bias", [N_EXP])
                add_bf16(lp + "mlp.routed_down_proj.weight", [LAT, D])
                add_bf16(lp + "mlp.routed_up_proj.weight", [D, LAT])
                add_bf16(lp + "mlp.shared_experts.gate_proj.weight", [EXP_FF, D])
                add_bf16(lp + "mlp.shared_experts.up_proj.weight", [EXP_FF, D])
                add_bf16(lp + "mlp.shared_experts.down_proj.weight", [D, EXP_FF])
                for e in range(N_EXP):
                    add_bf16(f"{lp}mlp.experts.{e}.gate_proj.weight", [EXP_FF, LAT], save_ref=(l == 1 and e == 0))
                    add_bf16(f"{lp}mlp.experts.{e}.up_proj.weight", [EXP_FF, LAT])
                    add_bf16(f"{lp}mlp.experts.{e}.down_proj.weight", [LAT, EXP_FF], save_ref=(l == 1 and e == 0))

        _write_safetensors(root / "model.safetensors", st)
        return ref_mats

    def test_convert_single_split_and_engram(self):
        with tempfile.TemporaryDirectory(dir=SCRATCH_ROOT) as td:
            tdp = Path(td)
            hf_dir = tdp / "hy4_hf"
            hf_dir.mkdir()
            refs = self._build_synthetic_hy4_dir(hf_dir)

            out_single = tdp / "hy4_vtq.gguf"
            out_engram = tdp / "Hy4.1-flash-Engram-Q8_0.gguf"
            # P0-2 regression: mixed gate/up vs down expert tiers MUST be rejected before emitting an unloadable GGUF.
            with self.assertRaises(ValueError):
                self.hy4.main([
                    str(hf_dir), str(tdp / "hy4_mixed_bad.gguf"),
                    "--backend", "cpu", "--vtq-codec", str(VTQ_CODEC_PATH),
                    "--expert-type", "VTQ_T4", "--expert-down-type", "VTQ_T3",
                ])

            rc = self.hy4.main([
                str(hf_dir), str(out_single),
                "--backend", "cpu", "--vtq-codec", str(VTQ_CODEC_PATH),
                "--expert-type", "VTQ_T3",
                "--engram-out", str(out_engram),
            ])
            self.assertEqual(rc, 0)

            g = _parse_gguf(out_single)
            kvs = g["kvs"]
            self.assertEqual(kvs["general.architecture"], "hy_v4_flash")
            self.assertEqual(kvs["hy_v4_flash.block_count"], 3)
            self.assertEqual(kvs["hy_v4_flash.attention.sliding_window_pattern"], [0, 0, 1])
            self.assertEqual(kvs["hy_v4_flash.attention.head_count"], [2, 2, 4])
            self.assertEqual(kvs["hy_v4_flash.ple.layers"], [1])  # converted 1-based [2] -> 0-based [1]
            self.assertEqual(kvs["hy_v4_flash.engram.file"], out_engram.name)
            self.assertEqual(kvs["tokenizer.ggml.model"], "gpt2")
            self.assertEqual(kvs["tokenizer.ggml.pre"], "hy_v4")

            ts = g["tensors"]
            self.assertEqual(ts["output.weight"]["gtype"], 30)  # BF16 preferred by Hy4Engine
            self.assertEqual(ts["token_embd.weight"]["gtype"], 8)  # Q8_0
            self.assertEqual(ts["blk.1.attn_k_b.weight"]["ne"], [32, 2 * 64])  # split+transposed from kv_b_proj
            self.assertEqual(ts["blk.1.attn_v_b.weight"]["ne"], [64, 2 * 32])
            self.assertEqual(ts["blk.1.ffn_gate_exps.weight"]["ne"], [128, 128, 4])
            self.assertEqual(ts["blk.1.ffn_gate_exps.weight"]["gtype"], 66)  # VTQ_T3
            self.assertEqual(ts["blk.1.ffn_down_exps.weight"]["ne"], [128, 128, 4])
            self.assertEqual(ts["blk.1.ffn_down_exps.weight"]["gtype"], 66)  # uniform VTQ_T3

            # Decode expert 0 of blk.1.ffn_gate_exps and ffn_down_exps (uniform VTQ_T3) -> verify SQNR!
            for gname, ref_k, vtype, min_db in (
                ("blk.1.ffn_gate_exps.weight", "model.layers.1.mlp.experts.0.gate_proj.weight", 66, 15.0),
                ("blk.1.ffn_down_exps.weight", "model.layers.1.mlp.experts.0.down_proj.weight", 66, 15.0),
            ):
                ti = ts[gname]
                exp_nb = _ggml_tensor_nbytes(vtype, [128, 128])
                raw0 = g["data"][ti["abs_off"] : ti["abs_off"] + exp_nb]
                rec = self.vtq.decode_canonical_vtq(raw0, 128, 128, vtype)
                ref = refs[ref_k]
                sqnr = 10.0 * np.log10(np.sum(ref.astype(np.float64) ** 2) / np.sum((ref.astype(np.float64) - rec.astype(np.float64)) ** 2))
                self.assertGreater(sqnr, min_db, f"{gname} SQNR {sqnr:.2f} dB < {min_db}")

            # Verify Engram sidecar GGUF
            eg = _parse_gguf(out_engram)
            self.assertEqual(eg["kvs"]["general.architecture"], "hy_v4_flash")
            self.assertEqual(eg["kvs"]["hy_v4_flash.ple.layers"], [1])
            self.assertEqual(eg["tensors"]["per_layer_token_embd.weight"]["gtype"], 8)
            self.assertEqual(eg["tensors"]["per_layer_token_embd.weight"]["ne"], [96, 64])

            # Verify split multi-shard output
            out_split = tdp / "hy4_split.gguf"
            rc2 = self.hy4.main([
                str(hf_dir), str(out_split),
                "--backend", "cpu", "--vtq-codec", str(VTQ_CODEC_PATH),
                "--expert-type", "VTQ_T3", "--split-max-gb", "0.0005",
            ])
            self.assertEqual(rc2, 0)
            shards = sorted(tdp.glob("hy4_split-*-of-*.gguf"))
            self.assertGreater(len(shards), 1)
            for si, sp in enumerate(shards):
                sg = _parse_gguf(sp)
                self.assertEqual(sg["kvs"]["split.no"], si)
                self.assertEqual(sg["kvs"]["split.count"], len(shards))


@unittest.skipIf(VTQ_CODEC_PATH is None, "vtq_codec.py not available (set VTQ_CODEC_PATH)")
class TestDs41VtqConverter(unittest.TestCase):
    def setUp(self):
        self.ds41 = _load_mod("convert_hf_ds41_vtq_staged", DS41_SCRIPT)
        self.vtq = _load_mod("vtq_codec_ref", VTQ_CODEC_PATH)

    def _pack_mxfp4_hf(self, mat: np.ndarray) -> tuple[bytes, list[int], bytes, list[int]]:
        """Encode float32 [N, K] into HF `torch.float4_e2m1fn_x2` [N, K/2] + UE8M0 [N, K/32]."""
        n, k = mat.shape
        blks = mat.reshape(n, k // 32, 32)
        amax = np.max(np.abs(blks), axis=2)
        # Choose UE8M0 exponent e >= ceil(log2(amax/6)) + 127
        target = np.maximum(amax / 6.0, 1e-30)
        e = np.clip(np.ceil(np.log2(target)).astype(np.int32) + 127, 1, 254).astype(np.uint8)
        sc = self.ds41.UE8M0_LUT[e]  # 2^(e - 127)
        scaled = blks / sc[:, :, None]
        mags = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
        signs = (scaled < 0).astype(np.uint8) * 8
        idx = np.argmin(np.abs(np.abs(scaled)[..., None] - mags[None, None, None, :]), axis=-1).astype(np.uint8)
        codes = (signs | idx).reshape(n, k)
        packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8)
        return packed.tobytes(), [n, k // 2], e.tobytes(), [n, k // 32]

    def _pack_fp8_blk32(self, mat: np.ndarray) -> tuple[bytes, list[int], bytes, list[int]]:
        n, k = mat.shape
        bn, bk = (n + 31) // 32, (k + 31) // 32
        pad_m = np.zeros((bn * 32, bk * 32), dtype=np.float32)
        pad_m[:n, :k] = mat
        grid = pad_m.reshape(bn, 32, bk, 32)
        amax = np.max(np.abs(grid), axis=(1, 3))
        e = np.clip(np.ceil(np.log2(np.maximum(amax / 448.0, 1e-30))).astype(np.int32) + 127, 1, 254).astype(np.uint8)
        sc = self.ds41.UE8M0_LUT[e]
        sc_exp = np.repeat(np.repeat(sc, 32, axis=0), 32, axis=1)[:n, :k]
        scaled = mat / sc_exp
        # Nearest E4M3 code (exclude NaN 0x7f, 0xff)
        valid = np.array([i for i in range(256) if (i & 0x7F) != 0x7F], dtype=np.uint8)
        vals = self.ds41.E4M3_LUT[valid]
        flat_idx = np.argmin(np.abs(scaled.reshape(-1, 1) - vals[None, :]), axis=1)
        q = valid[flat_idx].reshape(n, k)
        return q.tobytes(), [n, k], e.tobytes(), [bn, bk]

    def _build_synthetic_ds41_dir(self, root: Path) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(4141)
        D = 128
        INTER = 128
        V = 64
        Q_RANK = 64
        H = 4
        HD = 64
        O_RANK = 32
        O_GRPS = 2
        E = 4
        E_MTP = 2
        st: dict[str, tuple[str, list[int], bytes]] = {}
        refs: dict[str, np.ndarray] = {}

        (root / "config.json").write_text(json.dumps({
            "hidden_size": D, "vocab_size": V, "moe_intermediate_size": INTER,
            "num_attention_heads": H, "head_dim": HD, "q_lora_rank": Q_RANK,
            "o_lora_rank": O_RANK, "o_groups": O_GRPS, "hc_mult": 4,
            "n_routed_experts": E, "num_experts_per_tok": 2, "max_position_embeddings": 8192,
        }), encoding="utf-8")

        def add_bf16(k: str, shape: list[int]):
            a = (rng.standard_normal(shape) * 0.08).astype(np.float32)
            st[k] = ("BF16", shape, _f32_to_bf16_bytes(a))

        def add_f32(k: str, shape: list[int]):
            st[k] = ("F32", shape, (rng.standard_normal(shape) * 0.1).astype("<f4").tobytes())

        def add_fp8(k: str, shape: list[int]):
            a = (rng.standard_normal(shape) * 0.1).astype(np.float32)
            wb, ws, sb, ss = self._pack_fp8_blk32(a)
            st[k] = ("F8_E4M3", ws, wb)
            st[k[:-7] + ".scale"] = ("F8_E8M0", ss, sb)

        def add_mxfp4_exp(k: str, shape: list[int], save_decoded: bool = False):
            a = (rng.standard_normal(shape) * 0.15).astype(np.float32)
            wb, ws, sb, ss = self._pack_mxfp4_hf(a)
            st[k] = ("U8", ws, wb)
            st[k[:-7] + ".scale"] = ("U8", ss, sb)
            if save_decoded:
                refs[k] = self.ds41.decode_raw_fp4_e2m1_x2(wb, ws, sb, ss)

        add_bf16("embed.weight", [V, D])
        add_f32("norm.weight", [D])
        add_bf16("head.weight", [V, D])

        # Backbone layers 0, 1 (Engram), 2 (KV source + Indexer + Compressor)
        for l in (0, 1, 2):
            p = f"layers.{l}."
            add_f32(p + "attn_norm.weight", [D])
            add_f32(p + "ffn_norm.weight", [D])
            for hc in ("hc_attn_fn", "hc_attn_base", "hc_attn_scale", "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale"):
                add_f32(p + hc, [24])
            add_f32(p + "attn.attn_sink", [H])
            add_fp8(p + "attn.wq_a.weight", [Q_RANK, D])
            add_f32(p + "attn.q_norm.weight", [Q_RANK])
            add_fp8(p + "attn.wq_b.weight", [H * HD, Q_RANK])
            add_fp8(p + "attn.wkv.weight", [HD, D])
            add_f32(p + "attn.kv_norm.weight", [HD])
            add_bf16(p + "attn.wo_a.weight", [O_GRPS * O_RANK, (H * HD) // O_GRPS])
            add_fp8(p + "attn.wo_b.weight", [D, O_GRPS * O_RANK])
            if l == 2:
                add_f32(p + "attn.compressor.wkv.weight", [HD, HD])
                add_f32(p + "attn.compressor.wgate.weight", [HD, HD])
                add_f32(p + "attn.compressor.norm.weight", [HD])
                add_fp8(p + "attn.indexer.wq_b.weight", [128, Q_RANK])
                add_bf16(p + "attn.indexer.weights_proj.weight", [4, D])
                add_bf16(p + "attn.indexer.wk.weight", [64, D])
                add_f32(p + "attn.indexer.k_norm.weight", [64])
            if l == 1:
                add_fp8(p + "engram.wkv.weight", [5 * D, 128])
                add_f32(p + "engram.q_weight", [D])
                add_f32(p + "engram.k_weight", [D])
                # Raw FP8 + UE8M0 Engram embedding table
                st[p + "engram.embed.weight"] = ("U8", [32, 256], bytes(rng.integers(0, 120, size=32 * 256, dtype=np.uint8)))
                st[p + "engram.embed.scale"] = ("U8", [32, 8], bytes(np.full(32 * 8, 127, dtype=np.uint8)))
            add_f32(p + "ffn.gate.weight", [E, D])
            add_f32(p + "ffn.gate.bias", [E])
            add_fp8(p + "ffn.shared_experts.w1.weight", [INTER, D])
            add_fp8(p + "ffn.shared_experts.w2.weight", [D, INTER])
            add_fp8(p + "ffn.shared_experts.w3.weight", [INTER, D])
            for e in range(E):
                add_mxfp4_exp(f"{p}ffn.experts.{e}.w1.weight", [INTER, D], save_decoded=(l == 0 and e == 0))
                add_mxfp4_exp(f"{p}ffn.experts.{e}.w2.weight", [D, INTER], save_decoded=(l == 0 and e == 0))
                add_mxfp4_exp(f"{p}ffn.experts.{e}.w3.weight", [INTER, D])

        # DSpark MTP layers (mtp.0, mtp.2)
        for m in (0, 2):
            mp = f"mtp.{m}."
            add_f32(mp + "attn_norm.weight", [D])
            add_f32(mp + "ffn_norm.weight", [D])
            for hc in ("hc_attn_fn", "hc_attn_base", "hc_attn_scale", "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale"):
                add_f32(mp + hc, [24])
            add_f32(mp + "attn.attn_sink", [H])
            add_bf16(mp + "attn.wq_a.weight", [Q_RANK, D])
            add_f32(mp + "attn.q_norm.weight", [Q_RANK])
            add_bf16(mp + "attn.wq_b.weight", [H * HD, Q_RANK])
            add_bf16(mp + "attn.wkv.weight", [HD, D])
            add_f32(mp + "attn.kv_norm.weight", [HD])
            add_bf16(mp + "attn.wo_a.weight", [O_GRPS * O_RANK, (H * HD) // O_GRPS])
            add_bf16(mp + "attn.wo_b.weight", [D, O_GRPS * O_RANK])
            add_f32(mp + "ffn.gate.weight", [E_MTP, D])
            add_f32(mp + "ffn.gate.bias", [E_MTP])
            add_bf16(mp + "ffn.shared_experts.w1.weight", [INTER, D])
            add_bf16(mp + "ffn.shared_experts.w2.weight", [D, INTER])
            add_bf16(mp + "ffn.shared_experts.w3.weight", [INTER, D])
            for e in range(E_MTP):
                add_mxfp4_exp(f"{mp}ffn.experts.{e}.w1.weight", [INTER, D])
                add_mxfp4_exp(f"{mp}ffn.experts.{e}.w2.weight", [D, INTER])
                add_mxfp4_exp(f"{mp}ffn.experts.{e}.w3.weight", [INTER, D])
        add_f32("mtp.0.main_norm.weight", [D])
        add_bf16("mtp.0.main_proj.weight", [D, 3 * D])
        add_f32("mtp.2.norm.weight", [D])
        add_bf16("mtp.2.markov_head.embed.weight", [V, 32])
        add_bf16("mtp.2.markov_head.head.weight", [V, 32])
        add_f32("mtp.2.confidence_head.proj.weight", [1, D])

        # Vision tensors (including 4D conv2d patch_embed)
        add_bf16("vision.patch_embed.proj.weight", [16, 3, 4, 4])
        add_f32("vision.patch_embed.proj.bias", [16])
        add_f32("vision.blocks.0.norm1.weight", [16])
        add_bf16("vision.blocks.0.attn.wqkv.weight", [48, 16])
        add_f32("vision.blocks.0.attn.wqkv.bias", [48])
        add_bf16("vision.blocks.0.attn.wo.weight", [16, 16])
        add_f32("vision.blocks.0.attn.wo.bias", [16])
        add_f32("vision.blocks.0.norm2.weight", [16])
        add_bf16("vision.blocks.0.mlp.w1.weight", [32, 16])
        add_bf16("vision.blocks.0.mlp.w2.weight", [16, 32])
        add_f32("vision.norm.weight", [16])
        add_bf16("aligner.w1.weight", [D, 32])
        add_f32("aligner.w1.bias", [D])
        add_bf16("aligner.w2.weight", [D, D])
        add_f32("aligner.w2.bias", [D])
        add_bf16("image_start", [D])
        add_bf16("image_end", [D])
        add_bf16("image_newline", [D])

        # Engram meta bin (vocab_n=64)
        meta_blob = (
            np.arange(V, dtype="<i4").tobytes()
            + np.ones((2, 3, 8), dtype="<i8").tobytes()
            + np.zeros((2, 24), dtype="<i8").tobytes()
            + np.ones((2, 4), dtype="<i8").tobytes()
        )
        (root / "deepseek_v41_engram_meta.bin").write_bytes(meta_blob)

        _write_safetensors(root / "model.safetensors", st)
        return refs

    def test_convert_core_split_and_all_sidecars(self):
        allowed_gtypes = {0, 1, 8, 24, 26, 27, 30, 64, 65, 66, 67, 68, 69}
        with tempfile.TemporaryDirectory(dir=SCRATCH_ROOT) as td:
            tdp = Path(td)
            hf_dir = tdp / "ds41_hf"
            hf_dir.mkdir()
            refs = self._build_synthetic_ds41_dir(hf_dir)

            core_stem = tdp / "ds41_vtq.gguf"
            dspark_out = tdp / "ds41_dspark.gguf"
            vision_out = tdp / "ds41_vision.gguf"
            engram_out = tdp / "ds41_engram.gguf"

            # P0-2 regression: DS41ExpertPool requires uniform w1/w2/w3 VTQ tier; converter MUST reject mismatched --expert-down-type.
            with self.assertRaises(ValueError):
                self.ds41.main([
                    str(hf_dir), str(tdp / "ds41_mixed_bad.gguf"),
                    "--backend", "cpu", "--vtq-codec", str(VTQ_CODEC_PATH),
                    "--expert-type", "VTQ_T2P5", "--expert-down-type", "VTQ_T3",
                ])

            rc = self.ds41.main([
                str(hf_dir), str(core_stem),
                "--backend", "cpu", "--vtq-codec", str(VTQ_CODEC_PATH),
                "--expert-type", "VTQ_T2P5",
                "--split-max-gb", "0.0005",
                "--dspark-out", str(dspark_out),
                "--vision-out", str(vision_out),
                "--engram-out", str(engram_out),
            ])
            self.assertEqual(rc, 0)

            shards = sorted(tdp.glob("ds41_vtq-*-of-*.gguf"))
            self.assertGreater(len(shards), 1)
            all_core_tensors: dict[str, tuple[dict[str, Any], bytes]] = {}
            for si, sp in enumerate(shards):
                sg = _parse_gguf(sp)
                self.assertEqual(sg["kvs"]["general.architecture"], "deepseek_v41")
                self.assertEqual(sg["kvs"]["split.no"], si)
                self.assertEqual(sg["kvs"]["split.count"], len(shards))
                for tname, ti in sg["tensors"].items():
                    self.assertIn(ti["gtype"], allowed_gtypes, f"Disallowed GGML type {ti['gtype']} on {tname}")
                    all_core_tensors[tname] = (ti, sg["data"])

            # Verify exact vxds_format.cpp GGUF tensor names & shapes
            for req in (
                "token_embd.weight", "output_norm.weight", "output.weight",
                "blk.0.hc_attn_fn", "blk.0.attn_sink", "blk.0.attn_q_a.weight", "blk.0.attn_o_a.weight",
                "blk.0.ffn_gate_exps.weight", "blk.0.ffn_down_exps.weight", "blk.0.ffn_up_exps.weight",
                "blk.1.engram_kv.weight", "blk.1.engram_q.weight", "blk.1.engram_k.weight",
                "blk.2.attn_compressor_kv.weight", "blk.2.attn_compressor_gate.weight", "blk.2.attn_compressor_norm.weight",
                "blk.2.indexer.q_b.weight", "blk.2.indexer.weights_proj.weight", "blk.2.indexer.k.weight", "blk.2.indexer.k_norm.weight",
            ):
                self.assertIn(req, all_core_tensors, f"Missing core GGUF tensor {req}")

            # Verify 3D expert stacking & VTQ dequant SQNR against exact decoded MXFP4 input
            for gname, ref_k, vtype, min_db in (
                ("blk.0.ffn_gate_exps.weight", "layers.0.ffn.experts.0.w1.weight", 65, 11.5),
                ("blk.0.ffn_down_exps.weight", "layers.0.ffn.experts.0.w2.weight", 65, 11.5),
            ):
                ti, raw_file = all_core_tensors[gname]
                self.assertEqual(ti["gtype"], vtype)
                self.assertEqual(ti["ne"], [128, 128, 4])
                exp_nb = _ggml_tensor_nbytes(vtype, [128, 128])
                rec = self.vtq.decode_canonical_vtq(raw_file[ti["abs_off"] : ti["abs_off"] + exp_nb], 128, 128, vtype)
                ref = refs[ref_k]
                sqnr = 10.0 * np.log10(np.sum(ref.astype(np.float64) ** 2) / np.sum((ref.astype(np.float64) - rec.astype(np.float64)) ** 2))
                self.assertGreater(sqnr, min_db, f"{gname} SQNR {sqnr:.2f} dB < {min_db}")

            # Verify DSpark sidecar
            dg = _parse_gguf(dspark_out)
            self.assertEqual(dg["kvs"]["general.architecture"], "deepseek_v41_dspark")
            for k in ("mtp.0.main_norm.weight", "mtp.0.main_proj.weight", "mtp.0.ffn_gate_exps.weight",
                      "mtp.2.norm.weight", "mtp.2.markov_head.embed.weight", "mtp.2.markov_head.head.weight",
                      "mtp.2.confidence_head.proj.weight"):
                self.assertIn(k, dg["tensors"])
                self.assertIn(dg["tensors"][k]["gtype"], allowed_gtypes)
            self.assertEqual(dg["tensors"]["mtp.0.ffn_gate_exps.weight"]["ne"], [128, 128, 2])

            # Verify Vision sidecar (4D patch_embed collapsed to 2D [16, 48] -> GGUF ne=[48, 16])
            vg = _parse_gguf(vision_out)
            self.assertEqual(vg["kvs"]["general.architecture"], "deepseek_v41_vision")
            self.assertEqual(vg["tensors"]["vision.patch_embed.proj.weight"]["ne"], [48, 16])
            self.assertEqual(vg["tensors"]["vision.patch_embed.proj.weight"]["gtype"], 1)  # F16
            self.assertIn("image_start", vg["tensors"])
            self.assertIn("aligner.w2.weight", vg["tensors"])

            # Verify Engram sidecar
            eg = _parse_gguf(engram_out)
            self.assertEqual(eg["kvs"]["general.architecture"], "deepseek_v41_engram")
            self.assertEqual(eg["tensors"]["blk.1.engram_embed.weight"]["gtype"], 24)  # I8 -> FP8_E4M3
            self.assertEqual(eg["tensors"]["blk.1.engram_embed.scale"]["gtype"], 24)   # I8 -> UE8M0
            self.assertEqual(eg["tensors"]["engram.meta.token_map"]["gtype"], 26)      # I32
            self.assertEqual(eg["tensors"]["engram.meta.primes"]["gtype"], 27)         # I64


if __name__ == "__main__":
    unittest.main()
