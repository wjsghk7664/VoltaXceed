#!/usr/bin/env bash
# scripts/bench_v2_gold.sh
# AmpereXceed v2 Gold-Standard 3-Way Benchmark Harness (Warmup + Best-of-3 Peak & Median, Pure Prefill separated from TTFT)
# Covers:
#   - Pre-flight Gates: gpu-kcheck + prefill decode-check 80
#   - 1x GPU (CUDA_VISIBLE_DEVICES=0): Pure Prefill (4K/16K/32K, --kv i8 & f16), Native MTP & Standalone DFlash2 (65K + Batch Graph, C1/C4/C8/C16)
#   - 2x GPU TP+EP NVLink (--stage-link p2p, Zero-Fence LL8 up to R=128): Native MTP & Standalone DFlash2 (C1/C4/C8/C16) + 2x TP+EP Prefill
#   - 2x GPU TP+EP Pure-PCIe (--stage-link host): Native MTP & Standalone DFlash2 (C1/C4/C8/C16) + 2x TP+EP Prefill
set -euo pipefail

BIN_DIR="${BIN_DIR:-./build-sm80}"
MODEL="${MODEL:?Set MODEL=/path/to/model.gguf}"
DFLASH2_DIR="${DFLASH2_DIR:-}"
DFLASH2_VOCAB="${DFLASH2_VOCAB:-}"
PROMPTS_DIR="${PROMPTS_DIR:-./benchmarks/prompts/qwen4_35b}"
OUT_DIR="${OUT_DIR:-./bench_v2_gold_out}"
KV_MODES="${KV_MODES:-i8 f16}"
REPS="${REPS:-4}"
MAX_TOKENS="${MAX_TOKENS:-128}"
CONCS="${CONCS:-1,4,8,16}"

mkdir -p "$OUT_DIR"

echo "=== AmpereXceed v2 Gold 3-Way Benchmark ==="
echo "BIN_DIR=$BIN_DIR"
echo "MODEL=$MODEL"
echo "DFLASH2_DIR=${DFLASH2_DIR:-<none>} VOCAB=${DFLASH2_VOCAB:-<auto-65k>}"
echo "KV_MODES=$KV_MODES REPS=$REPS MAX_TOKENS=$MAX_TOKENS CONCS=$CONCS"
nvidia-smi -L
nvidia-smi topo -m || true

# 1. Generate exact 4K / 16K / 32K comma-separated token prompts + single-prompt JSON sets for 2x TP+EP prefill timing
python3 - "$PROMPTS_DIR/bench12/p01.tok" "$OUT_DIR" <<'PY'
import sys, pathlib, json
src = pathlib.Path(sys.argv[1]).read_text().strip().split(",")
out = pathlib.Path(sys.argv[2])
for label, n in [("4k", 4096), ("16k", 16384), ("32k", 32768)]:
    buf = []
    while len(buf) < n:
        buf.extend(src)
    toks = buf[:n]
    tok_path = out / f"ctx_{label}.tok"
    tok_path.write_text(",".join(toks))
    # Minimal 1-item prompt JSON (matching qwen4-bench12-serve.json schema: relative "file")
    (out / f"pf_set_{label}.json").write_text(json.dumps({
        "name": f"pf_{label}",
        "items": [{"id": f"ctx_{label}", "kind": "en", "file": f"ctx_{label}.tok"}]
    }))
PY

# Pre-flight Gates on GPU 0 (skip if already passed)
if [[ ! -f "$OUT_DIR/gate_kcheck.log" ]] || ! grep -q "0 failure(s)" "$OUT_DIR/gate_kcheck.log"; then
  echo "--- [GATE 1: gpu-kcheck --synthetic] ---"
  CUDA_VISIBLE_DEVICES=0 "$BIN_DIR/vx" gpu-kcheck --synthetic 2>&1 | tee "$OUT_DIR/gate_kcheck.log"
fi
if [[ ! -f "$OUT_DIR/gate_pf_decode_check.log" ]] || ! grep -q "prefill: 0 failure(s)" "$OUT_DIR/gate_pf_decode_check.log"; then
  echo "--- [GATE 2: prefill --opt-in pf_hi --decode-check 80] ---"
  CUDA_VISIBLE_DEVICES=0 "$BIN_DIR/vx-prefill" prefill "$MODEL" \
    --prompts "$OUT_DIR/ctx_4k.tok" --ple-map --opt-in pf_hi --decode-check 80 \
    2>&1 | tee "$OUT_DIR/gate_pf_decode_check.log"
fi

D2_BASE_ENV=()
if [[ -n "$DFLASH2_DIR" ]]; then
  D2_BASE_ENV+=("VX_DFLASH2_MODEL=$DFLASH2_DIR" "VX_DFLASH2_Q8=1")
  if [[ -n "$DFLASH2_VOCAB" ]]; then
    D2_BASE_ENV+=("VX_DFLASH2_VOCAB=$DFLASH2_VOCAB")
  fi
fi

# 2. 1x A100 Pure Prefill (4K / 16K / 32K, --kv i8 & f16) — skip if already completed
for kv in $KV_MODES; do
  pf_opt="pf_hi"
  pf_extra=()
  if [[ "$kv" == "i8" ]]; then
    pf_opt="pf_hi,kv_int8"
    pf_extra+=(--mode default)
  fi
  for sz in 4k 16k 32k; do
    if [[ -f "$OUT_DIR/pf_1x_${kv}_${sz}.log" ]] && grep -q "prefill: 0 failure(s)" "$OUT_DIR/pf_1x_${kv}_${sz}.log"; then
      echo "--- [SKIP ALREADY DONE: pf_1x_${kv}_${sz}] ---"
      continue
    fi
    echo "--- [1x PREFILL kv=$kv ctx=$sz] ---"
    CUDA_VISIBLE_DEVICES=0 "$BIN_DIR/vx-prefill" prefill "$MODEL" \
      --prompts "$OUT_DIR/ctx_${sz}.tok" --ple-map \
      --kv "$kv" "${pf_extra[@]}" --opt-in "$pf_opt" --bench "$REPS" --timing \
      2>&1 | tee "$OUT_DIR/pf_1x_${kv}_${sz}.log"
  done
done

# 3. 1x A100 Decode: Native MTP vs Standalone DFlash2 (65K + Batch CUDA Graph)
for kv in $KV_MODES; do
  KV_EXTRA=()
  if [[ "$kv" == "i8" ]]; then
    KV_EXTRA=(--mode default --opt-in kv_int8)
  fi
  echo "--- [1x DECODE NATIVE_MTP kv=$kv C=$CONCS] ---"
  CUDA_VISIBLE_DEVICES=0 "$BIN_DIR/vx" bench "$MODEL" \
    --set "$PROMPTS_DIR/qwen4-bench12-serve.json" --ple-map \
    --kv "$kv" ${KV_EXTRA[@]+"${KV_EXTRA[@]}"} --slots 16 --ctx 32768 --n "$CONCS" --reps "$REPS" --max-tokens "$MAX_TOKENS" \
    --out "$OUT_DIR/dec_1x_mtp_${kv}.json" \
    2>&1 | tee "$OUT_DIR/dec_1x_mtp_${kv}.log"

  if [[ -n "$DFLASH2_DIR" ]]; then
    echo "--- [1x DECODE DFLASH2 kv=$kv C=$CONCS] ---"
    CUDA_VISIBLE_DEVICES=0 env "${D2_BASE_ENV[@]}" "$BIN_DIR/vx" bench "$MODEL" \
      --set "$PROMPTS_DIR/qwen4-bench12-serve.json" --ple-map \
      --kv "$kv" ${KV_EXTRA[@]+"${KV_EXTRA[@]}"} --slots 16 --ctx 32768 --n "$CONCS" --reps "$REPS" --max-tokens "$MAX_TOKENS" \
      --out "$OUT_DIR/dec_1x_d2_${kv}.json" \
      2>&1 | tee "$OUT_DIR/dec_1x_d2_${kv}.log"

    # C1 Per-Category Breakdown (ko_prose=6, ko_code=7, ko_struct=8, en_code=1) for kv=i8
    if [[ "$kv" == "i8" ]]; then
      for pair in "ko_prose:6" "ko_code:7" "ko_struct:8" "en_code:1"; do
        lbl="${pair%%:*}"; idx="${pair##*:}"
        echo "--- [1x DECODE DFLASH2 kv=i8 C1 $lbl (idx=$idx)] ---"
        CUDA_VISIBLE_DEVICES=0 env "${D2_BASE_ENV[@]}" "$BIN_DIR/vx" bench "$MODEL" \
          --set "$PROMPTS_DIR/qwen4-bench12-serve.json" --item-idx "$idx" --ple-map \
          --kv i8 --mode default --opt-in kv_int8 --slots 1 --ctx 32768 --n 1 --reps "$REPS" --max-tokens "$MAX_TOKENS" \
          --out "$OUT_DIR/dec_1x_d2_c1_${lbl}.json" \
          2>&1 | tee "$OUT_DIR/dec_1x_d2_c1_${lbl}.log"
      done
    fi
  fi
done

# 4. 2x A100 TP+EP NVLink (--stage-link p2p) & Pure PCIe (--stage-link host)
NGPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
if [[ "$NGPU" -ge 2 ]]; then
  for link_pair in "2x_nvlink:p2p" "2x_pcie:host"; do
    tag="${link_pair%%:*}"; lmode="${link_pair##*:}"
    for kv in $KV_MODES; do
      KV_EXTRA=()
      if [[ "$kv" == "i8" ]]; then
        KV_EXTRA=(--mode default --opt-in kv_int8)
      fi
      echo "--- [$tag DECODE NATIVE_MTP kv=$kv C=$CONCS link=$lmode] ---"
      "$BIN_DIR/vx" bench "$MODEL" \
        --set "$PROMPTS_DIR/qwen4-bench12-serve.json" --ple-map \
        --parallel tp_ep --stages 0,1 --stage-link "$lmode" \
        --kv "$kv" ${KV_EXTRA[@]+"${KV_EXTRA[@]}"} --slots 16 --ctx 32768 --n "$CONCS" --reps "$REPS" --max-tokens "$MAX_TOKENS" \
        --out "$OUT_DIR/dec_${tag}_mtp_${kv}.json" \
        2>&1 | tee "$OUT_DIR/dec_${tag}_mtp_${kv}.log"

      if [[ -n "$DFLASH2_DIR" ]]; then
        echo "--- [$tag DECODE DFLASH2 kv=$kv C=$CONCS link=$lmode] ---"
        env "${D2_BASE_ENV[@]}" "$BIN_DIR/vx" bench "$MODEL" \
          --set "$PROMPTS_DIR/qwen4-bench12-serve.json" --ple-map \
          --parallel tp_ep --stages 0,1 --stage-link "$lmode" \
          --kv "$kv" ${KV_EXTRA[@]+"${KV_EXTRA[@]}"} --slots 16 --ctx 32768 --n "$CONCS" --reps "$REPS" --max-tokens "$MAX_TOKENS" \
          --out "$OUT_DIR/dec_${tag}_d2_${kv}.json" \
          2>&1 | tee "$OUT_DIR/dec_${tag}_d2_${kv}.log"

        if [[ "$kv" == "i8" ]]; then
          for pair in "ko_prose:6" "ko_code:7" "ko_struct:8"; do
            lbl="${pair%%:*}"; idx="${pair##*:}"
            echo "--- [$tag DECODE DFLASH2 kv=i8 C1 $lbl (idx=$idx)] ---"
            env "${D2_BASE_ENV[@]}" "$BIN_DIR/vx" bench "$MODEL" \
              --set "$PROMPTS_DIR/qwen4-bench12-serve.json" --item-idx "$idx" --ple-map \
              --parallel tp_ep --stages 0,1 --stage-link "$lmode" \
              --kv i8 --mode default --opt-in kv_int8 --slots 1 --ctx 32768 --n 1 --reps "$REPS" --max-tokens "$MAX_TOKENS" \
              --out "$OUT_DIR/dec_${tag}_d2_c1_${lbl}.json" \
              2>&1 | tee "$OUT_DIR/dec_${tag}_d2_c1_${lbl}.log"
          done
        fi
      fi
    done

    # 2x TP+EP S4 Prefill TTFT measurement (4K / 16K, kv=i8)
    for sz in 4k 16k; do
      echo "--- [$tag PREFILL kv=i8 ctx=$sz link=$lmode] ---"
      "$BIN_DIR/vx" bench "$MODEL" \
        --set "$OUT_DIR/pf_set_${sz}.json" --ple-map \
        --parallel tp_ep --stages 0,1 --stage-link "$lmode" \
        --kv i8 --mode default --opt-in kv_int8 --slots 1 --ctx 32768 --n 1 --reps "$REPS" --max-tokens 1 \
        --out "$OUT_DIR/pf_${tag}_i8_${sz}.json" \
        2>&1 | tee "$OUT_DIR/pf_${tag}_i8_${sz}.log"
    done
  done
fi

echo "=== AmpereXceed v2 Gold 3-Way Benchmark Complete: $OUT_DIR ==="
