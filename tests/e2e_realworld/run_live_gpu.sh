#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Lane B: Linux Live GPU runner (e.g. epyc-server Tesla V100 sm_70 / multi-GPU).
# Configure models via env vars:
#   VX_BIN=/path/to/vx
#   E2E_MOE_MODEL=/path/to/qwen4_35b.fitq (or .gguf)
#   E2E_DENSE_MODEL=/path/to/muse_glimmer.fitq (or .gguf)
#   E2E_DFLASH_PATH=/path/to/dflash2.gguf   (optional, enables spec_decode tests)
#   E2E_MTP_PATH=/path/to/mtp.vxd           (optional, enables spec_decode tests)
#   E2E_HY4_MODEL=/path/to/hy4.gguf         (optional)
#   E2E_DS41_MODEL=/path/to/ds41            (optional, enables DSML tool test)
#   E2E_MMPROJ=/path/to/mmproj.gguf         (optional, enables vision tests)
#   E2E_ROUTER_MODELS_DIR=/path/to/models   (optional, overrides mock router bundles)
#   E2E_SPARKDASH_DIR=/path/to/sparkdash    (optional, uses official sparkDash prompts)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [[ -z "${VX_BIN:-}" ]]; then
  for cand in \
    "${SCRIPT_DIR}/../../build/vx" \
    "${SCRIPT_DIR}/../../build/Release/vx" \
    "$(command -v vx 2>/dev/null || true)"; do
    if [[ -n "${cand}" && -x "${cand}" ]]; then
      VX_BIN="${cand}"
      break
    fi
  done
fi

if [[ -z "${VX_BIN:-}" || ! -x "${VX_BIN}" ]]; then
  echo "ERROR: VX_BIN not found or not executable. Set VX_BIN=/path/to/vx." >&2
  exit 2
fi

if [[ -z "${E2E_MOE_MODEL:-}" && -z "${E2E_DENSE_MODEL:-}" && -z "${E2E_DS41_MODEL:-}" && -z "${E2E_HY4_MODEL:-}" && -z "${E2E_MODEL:-}" && -z "${E2E_BASE_URL:-}" ]]; then
  echo "ERROR: Set at least one of E2E_MOE_MODEL, E2E_DENSE_MODEL, E2E_DS41_MODEL, E2E_HY4_MODEL, E2E_MODEL, or E2E_BASE_URL." >&2
  exit 2
fi

VX_BIN="$(cd "$(dirname "${VX_BIN}")" && pwd)/$(basename "${VX_BIN}")"

export E2E_LANE="live_linux"
export E2E_CTX="${E2E_CTX:-4096}"
export E2E_SLOTS="${E2E_SLOTS:-8}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export VX_BIN
export PYTHONUTF8=1

MARKER_EXPR="not windows"
if [[ -z "${E2E_DFLASH_PATH:-}" && -z "${E2E_MTP_PATH:-}" && -z "${E2E_HY4_MODEL:-}" ]]; then
  MARKER_EXPR="${MARKER_EXPR} and not spec_decode"
fi
if [[ -z "${E2E_MMPROJ:-}" ]]; then
  MARKER_EXPR="${MARKER_EXPR} and not vision"
fi

echo "[Lane B: Linux Live GPU] VX_BIN=${VX_BIN} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "[Lane B: Linux Live GPU] MARKERS=(${MARKER_EXPR})"

cd "${SCRIPT_DIR}"
exec "${PYTHON_BIN}" -m pytest \
  -c "${SCRIPT_DIR}/pytest.ini" \
  "--lane=live_linux" \
  "--vx-bin=${VX_BIN}" \
  -m "${MARKER_EXPR}" \
  "${SCRIPT_DIR}" \
  "$@"
