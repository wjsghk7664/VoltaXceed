#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Lane A: Fast CPU-only Mock CI runner (<45s, zero GPU required).
# Executes selfcheck + all `@pytest.mark.mock` wire/CLI/Router/error tests with zero required skips.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [[ -z "${VX_BIN:-}" ]]; then
  for cand in \
    "${SCRIPT_DIR}/../../build/vx" \
    "${SCRIPT_DIR}/../../build-host/vx" \
    "${SCRIPT_DIR}/../../build/Release/vx" \
    "$(command -v vx 2>/dev/null || true)"; do
    if [[ -n "${cand}" && -x "${cand}" ]]; then
      VX_BIN="${cand}"
      break
    fi
  done
fi

if [[ -z "${VX_BIN:-}" || ! -x "${VX_BIN}" ]]; then
  echo "ERROR: VX_BIN not found or not executable. Set VX_BIN=/path/to/vx before running." >&2
  exit 2
fi

export E2E_LANE="mock"
export E2E_CTX="${E2E_CTX:-4096}"
export E2E_SLOTS="${E2E_SLOTS:-8}"
export VX_BIN
export PYTHONUTF8=1

echo "[Lane A: CPU Mock CI] VX_BIN=${VX_BIN} E2E_CTX=${E2E_CTX} E2E_SLOTS=${E2E_SLOTS}"

exec "${PYTHON_BIN}" -m pytest \
  -c "${SCRIPT_DIR}/pytest.ini" \
  --lane mock \
  --vx-bin "${VX_BIN}" \
  -m "selfcheck or (mock and not live_gpu and not windows)" \
  "${SCRIPT_DIR}" \
  "$@"
