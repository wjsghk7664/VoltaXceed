#!/usr/bin/env python3
"""Build a Hybrid Core-Exact + Tail-SVD Shortlist index (`lmhead_svd<rank>.bin`)
for native FITQ 1.0 (`.fitq`) `plain8` LM heads (`DS86SVD2` binary layout).

Used exclusively by the DFlash / DFlash-2 speculative drafter to cut draft LM-head
memory traffic by ~5-6x (e.g. 1,344 MiB -> 93.2 MiB + 123 MiB core/spec) while keeping
100% full-vocabulary coverage (including Korean/CJK/rare tail tokens) and 100% lossless
target verification (target always evaluates the original full `plain8` LM head).

Binary format (`DS86SVD2`, all sections 64-byte aligned):
  Header (64 B):
    magic[8]         = b"DS86SVD2"
    vocab(u32)       = V (e.g. 202048)
    padded_tail(u32) = align128(tail_end - core_vocab)
    k(u32)           = hidden_size (e.g. 6656)
    rank(u32)        = SVD rank (multiple of 128, e.g. 512)
    lm_sha256[32]    = optional SHA-256 of lm_head.weight (zeros if absent in .fitq header)
    core_vocab(u32)  = exact prefix vocab rows [0, core_vocab) (multiple of 128, default 16384)
    spec_start(u32)  = exact suffix special rows [spec_start, vocab) (multiple of 128, 0 = disabled)
  Payload:
    vt_u8   : [rank, k] u8              (plain8: round(Vt / vt_srow) + 128)
    vt_srow : [rank] fp16
    u_u8    : [padded_tail, rank] u8    (plain8: round((W_tail @ Vt^T) / u_srow) + 128)
    u_srow  : [padded_tail] fp16
"""
import argparse
import json
import mmap
import os
import struct
import time

import numpy as np
import torch


def align64(n: int) -> int:
    return (n + 63) & ~63


def quant_plain8(mat_f32: torch.Tensor):
    rmax = mat_f32.abs().amax(dim=1).clamp(min=1e-8)
    s_row = (rmax / 127.0).to(torch.float16)
    s_f32 = s_row.float().unsqueeze(1).clamp(min=1e-12)
    q = torch.round(mat_f32 / s_f32).clamp(-127, 127).to(torch.int16) + 128
    return q.to(torch.uint8).cpu().numpy(), s_row.cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description="Build Hybrid Core-Exact + Tail-SVD Draft LM-Head sidecar (.bin)")
    ap.add_argument("--model", required=True, help="Path to FITQ 1.0 model.fitq")
    ap.add_argument("--rank", type=int, default=512, help="SVD rank (multiple of 128, default 512)")
    ap.add_argument("--core-vocab", type=int, default=16384, help="Exact prefix vocab size (multiple of 128)")
    ap.add_argument("--spec-start", type=int, default=-1, help="Exact trailing special token start (-1 = auto)")
    ap.add_argument("--out", default="", help="Output path (default: <model_dir>/lmhead_svd<rank>.bin)")
    ap.add_argument("--device", default="cuda:0", help="Compute device (default: cuda:0)")
    args = ap.parse_args()

    assert args.rank > 0 and args.rank % 128 == 0, "rank must be a positive multiple of 128"
    assert args.core_vocab >= 0 and args.core_vocab % 128 == 0, "core_vocab must be a multiple of 128"

    with open(args.model, "rb") as f:
        magic, ver, hlen = struct.unpack("<4sIQ", f.read(16))
        if magic != b"FITQ" or ver != 1:
            raise ValueError(f"Expected FITQ v1 container, got magic={magic!r} ver={ver}")
        hdr = json.loads(f.read(hlen))
        data_off = align64(16 + hlen)

    lm = hdr["tensors"].get("lm_head.weight")
    if lm is None:
        raise ValueError("FITQ header has no lm_head.weight tensor")
    if lm.get("kind") != "plain8":
        raise ValueError(f"lm_head.weight kind is {lm.get('kind')!r}, expected 'plain8'")
    if lm.get("rot_out", 1) != 1:
        raise ValueError(f"lm_head.weight rot_out={lm.get('rot_out')} != 1 (unsupported for shortlist head)")

    V, K = lm["shape"]
    if K % 32 != 0:
        raise ValueError(f"lm_head K={K} must be a multiple of 32")

    core_V = min(args.core_vocab, ((V // 2) // 128) * 128)
    if args.spec_start >= 0:
        spec_start = args.spec_start
    else:
        # Preserve trailing ~2048 special/control tokens (aligned to 128, e.g. 199936 for Muse V=202048).
        spec_start = max(core_V + 128, ((V - 2048) // 128) * 128) if V > core_V + 4096 else 0
    assert spec_start == 0 or (core_V < spec_start < V and spec_start % 128 == 0), (
        f"Invalid spec_start={spec_start} for core_V={core_V}, V={V}"
    )

    tail_end = spec_start if spec_start > 0 else V
    tail_V = tail_end - core_V
    padded_tail = ((tail_V + 127) // 128) * 128
    lm_sha = bytes.fromhex(lm["sha256"]) if "sha256" in lm else (b"\x00" * 32)
    p_u8 = lm["parts"]["u8"][0]
    p_sr = lm["parts"]["s_row"][0]

    out_path = args.out or os.path.join(os.path.dirname(os.path.abspath(args.model)), f"lmhead_svd{args.rank}.bin")
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    with open(args.model, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        u8 = np.array(np.frombuffer(mm, dtype=np.uint8, count=V * K, offset=data_off + p_u8).reshape(V, K), copy=True)
        sr = np.array(np.frombuffer(mm, dtype=np.float16, count=V, offset=data_off + p_sr), copy=True)
        mm.close()

    W_tail = torch.from_numpy(u8[core_V:tail_end]).to(dev, dtype=torch.float16)
    W_tail.sub_(128.0)
    W_tail.mul_(torch.from_numpy(sr[core_V:tail_end]).to(dev, dtype=torch.float16).unsqueeze(1))

    torch.manual_seed(42)
    R = args.rank
    # Mildly up-weight mid-frequency band (core_V..65536) during subspace discovery, then project raw W_tail cleanly.
    row_w = torch.ones((tail_V, 1), device=dev, dtype=torch.float16)
    mid_end = max(0, min(tail_V, 65536 - core_V))
    if mid_end > 0:
        row_w[:mid_end] = 2.0
    W_w = W_tail * row_w

    G = torch.randn(K, R + 32, device=dev, dtype=torch.float16)
    Y = (W_w @ G).float()
    Q, _ = torch.linalg.qr(Y)
    for _ in range(3):
        Z = (W_w.T @ Q.half()).float()
        Qz, _ = torch.linalg.qr(Z)
        Y = (W_w @ Qz.half()).float()
        Q, _ = torch.linalg.qr(Y)
    B = (Q.half().T @ W_w).float()
    _, _, Vh = torch.linalg.svd(B, full_matrices=False)
    Vt = Vh[:R, :].contiguous()
    U_scaled = (W_tail @ Vt.half().T).float()

    vt_u8, vt_srow = quant_plain8(Vt)
    u_u8_raw, u_srow_raw = quant_plain8(U_scaled)
    u_u8 = np.full((padded_tail, R), 128, dtype=np.uint8)
    u_u8[:tail_V, :] = u_u8_raw
    u_srow = np.zeros((padded_tail,), dtype=np.float16)
    u_srow[:tail_V] = u_srow_raw

    # Quick synthetic tail recall sanity check (48 chunks * 16 = 768 shortlist)
    Vt_q = (torch.from_numpy(vt_u8).to(dev).float() - 128.0) * torch.from_numpy(vt_srow).to(dev).float().unsqueeze(1)
    U_q = (torch.from_numpy(u_u8[:tail_V]).to(dev).float() - 128.0) * torch.from_numpy(u_srow[:tail_V]).to(dev).float().unsqueeze(1)
    idx = torch.randint(0, tail_V, (32,), device=dev)
    X = W_tail[idx].float() + 0.4 * torch.randn(32, K, device=dev) * W_tail[idx].float().std(dim=1, keepdim=True)
    exact = X @ W_tail.float().T
    approx = (X @ Vt_q.T) @ U_q.T
    top1_ex = exact.topk(1, dim=-1).indices
    cands = []
    n_chunks = 48
    per = ((tail_V + n_chunks - 1) // n_chunks + 3) & ~3
    for ch in range(n_chunks):
        c0 = min(tail_V, ch * per)
        c1 = min(tail_V, c0 + per)
        if c0 < c1:
            cands.append(approx[:, c0:c1].topk(min(16, c1 - c0), dim=-1).indices + c0)
    cand768 = torch.cat(cands, dim=-1)
    hit1 = (cand768 == top1_ex).any(dim=-1).float().mean().item() * 100.0
    top16_ex = exact.topk(16, dim=-1).indices
    rec16 = (cand768.unsqueeze(2) == top16_ex.unsqueeze(1)).any(dim=1).float().mean().item() * 100.0
    print(
        f"Hybrid Core={core_V} + Spec={spec_start}..{V} + Tail-SVD rank={R} built in {time.time() - t0:.2f}s"
        f" | tail 768-cand top1={hit1:.1f}% top16_rec={rec16:.1f}%"
    )

    header = struct.pack("<8sIIII32sII", b"DS86SVD2", V, padded_tail, K, R, lm_sha, core_V, spec_start)
    assert len(header) == 64
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(header)
        for arr in (vt_u8, vt_srow, u_u8, u_srow):
            b = arr.tobytes()
            f.write(b)
            pad = align64(len(b)) - len(b)
            if pad:
                f.write(b"\x00" * pad)
    os.replace(tmp, out_path)
    print(f"Saved {out_path} ({os.path.getsize(out_path) / (1024 * 1024):.2f} MiB)")


if __name__ == "__main__":
    main()
