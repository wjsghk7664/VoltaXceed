#!/usr/bin/env bash
# scripts/cx_verify.sh — One-command build + CTest verification gate for CUDAXceed and forks.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if ! command -v nvcc >/dev/null 2>&1; then
  for d in "${CUDA_HOME:+${CUDA_HOME}/bin}" "${CUDA_PATH:+${CUDA_PATH}/bin}" "${CUDAToolkit_ROOT:+${CUDAToolkit_ROOT}/bin}" /usr/local/cuda/bin; do
    [ -n "$d" ] && [ -x "$d/nvcc" ] && export PATH="$d:$PATH" && break
  done
fi

BUILD_DIR="${1:-build-verify}"
ARCH_PACK="${2:-}"
CUDA_ARCH="${3:-}"
DFLASH2="${4:-ON}"

EXTRA_ARGS=()
if [ -n "${ARCH_PACK}" ]; then
  EXTRA_ARGS+=("-DCX_ARCH_PACK=${ARCH_PACK}")
fi
if [ -n "${CUDA_ARCH}" ]; then
  EXTRA_ARGS+=("-DCX_CUDA_ARCH=${CUDA_ARCH}")
fi
if command -v ninja >/dev/null 2>&1; then
  EXTRA_ARGS+=("-G" "Ninja")
fi

echo "[cx_verify] Configuring build=${BUILD_DIR} pack=${ARCH_PACK:-<fork-default>} arch=${CUDA_ARCH:-<fork-default>} dflash2=${DFLASH2}"
cmake -S "${REPO_ROOT}" -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCX_ENABLE_DFLASH2="${DFLASH2}" \
  "${EXTRA_ARGS[@]}"

echo "[cx_verify] Building..."
JOBS="$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"
cmake --build "${BUILD_DIR}" -j "${JOBS}"

echo "[cx_verify] Running CTest suite..."
for k in $(compgen -v VX_ || true); do
  unset "$k"
done
ctest --test-dir "${BUILD_DIR}" --output-on-failure

echo "[cx_verify] PASS (${BUILD_DIR})"
