#!/usr/bin/env bash
# scripts/ampere_cloud_run.sh — One-command local RTX 3060 (sm_86) & Vast.ai A100 (sm_80) verification/benchmark harness.
#
# Usage examples:
#   # 1. Local Linux + RTX 3060 pre-validation (compiles sm_80 + sm_86 SASS, runs CTest, vx sim, spill check, kcheck)
#   ./scripts/ampere_cloud_run.sh --mode local3060 --model /path/to/qwen4-model-00001.gguf
#
#   # 2. Vast.ai A100 40GB / 80GB burst run (compiles native sm_80, runs probe, kcheck, pf-kcheck, bench, optional 64GB CMP proxy)
#   ./scripts/ampere_cloud_run.sh --mode a100 --model /path/to/model-00001.gguf [--dmtp /path/to/dmtp_dir] [--cmp64-proxy]
#
#   # 3. Build + host-only + offline sm_80 ptxas spill audit (zero GPU execution required)
#   ./scripts/ampere_cloud_run.sh --mode offline-sm80
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODE="offline-sm80"
MODEL_PATH=""
DMTP_DIR=""
DMTP_VOCAB=""
OUT_DIR=""
BUILD_DIR=""
CMP64_PROXY=0
RUN_BENCH=0
PROMPT_SET=""
DFLASH2="ON"
CUDA_ARCH=""

while [ "$#" -gt 0 ]; do
  case "$1" in
    --mode)        MODE="$2"; shift 2 ;;
    --model)       MODEL_PATH="$2"; shift 2 ;;
    --dmtp)        DMTP_DIR="$2"; shift 2 ;;
    --dmtp-vocab)  DMTP_VOCAB="$2"; shift 2 ;;
    --out-dir)     OUT_DIR="$2"; shift 2 ;;
    --build-dir)   BUILD_DIR="$2"; shift 2 ;;
    --prompt-set)  PROMPT_SET="$2"; shift 2 ;;
    --cuda-arch)   CUDA_ARCH="$2"; shift 2 ;;
    --dflash2)     DFLASH2="$2"; shift 2 ;;
    --cmp64-proxy) CMP64_PROXY=1; shift ;;
    --bench)       RUN_BENCH=1; shift ;;
    -h|--help)
      sed -n '2,15p' "$0"
      exit 0
      ;;
    *)
      echo "[ampere_cloud_run] Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if ! command -v nvcc >/dev/null 2>&1; then
  for d in "${CUDA_HOME:+${CUDA_HOME}/bin}" "${CUDA_PATH:+${CUDA_PATH}/bin}" "${CUDAToolkit_ROOT:+${CUDAToolkit_ROOT}/bin}" /usr/local/cuda/bin; do
    [ -n "$d" ] && [ -x "$d/nvcc" ] && export PATH="$d:$PATH" && break
  done
fi

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/ampere_runs/${MODE}_${STAMP}}"
mkdir -p "${OUT_DIR}"

if [ -z "${CUDA_ARCH}" ]; then
  case "${MODE}" in
    local3060)    CUDA_ARCH="80-real;86-real" ;;
    a100|offline-sm80) CUDA_ARCH="80-real" ;;
    *)
      echo "[ampere_cloud_run] Unsupported --mode '${MODE}' (expected: offline-sm80 | local3060 | a100)" >&2
      exit 2
      ;;
  esac
fi

BUILD_DIR="${BUILD_DIR:-${REPO_ROOT}/build-ampere-${MODE}}"
JOBS="$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"

echo "=== AmpereXceed Harness ===" | tee "${OUT_DIR}/summary.log"
echo "mode=${MODE} arch=${CUDA_ARCH} dflash2=${DFLASH2} jobs=${JOBS} out=${OUT_DIR}" | tee -a "${OUT_DIR}/summary.log"

if command -v git >/dev/null 2>&1 && [ -d "${REPO_ROOT}/.git" ]; then
  git -C "${REPO_ROOT}" rev-parse --short=12 HEAD | tee "${OUT_DIR}/git_sha.txt"
  git -C "${REPO_ROOT}" status --short > "${OUT_DIR}/git_status.txt" || true
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,pci.bus_id,memory.total,memory.free,power.limit,clocks.max.sm,clocks.max.mem,driver_version --format=csv \
    | tee "${OUT_DIR}/nvidia_smi.csv" || true
fi

CMAKE_EXTRA=()
if command -v ninja >/dev/null 2>&1; then
  CMAKE_EXTRA+=("-G" "Ninja")
fi
if command -v ccache >/dev/null 2>&1; then
  CMAKE_EXTRA+=("-DCMAKE_CXX_COMPILER_LAUNCHER=ccache" "-DCMAKE_CUDA_COMPILER_LAUNCHER=ccache")
fi

# 1. Host-only CTest sanity (fast, guarantees zero host regressions)
echo "[1/5] Host-only build + CTest 9/9 (-DVX_CUDA=OFF -DVX_WERROR=ON)..." | tee -a "${OUT_DIR}/summary.log"
cmake -S "${REPO_ROOT}" -B "${REPO_ROOT}/build-host-check" \
  -DCMAKE_BUILD_TYPE=Release \
  -DVX_CUDA=OFF \
  -DVX_WERROR=ON \
  "${CMAKE_EXTRA[@]}" > "${OUT_DIR}/cmake_host.log" 2>&1
cmake --build "${REPO_ROOT}/build-host-check" -j "${JOBS}" > "${OUT_DIR}/build_host.log" 2>&1
ctest --test-dir "${REPO_ROOT}/build-host-check" --output-on-failure | tee "${OUT_DIR}/ctest_host.log"
"${REPO_ROOT}/build-host-check/vx" sim | tee "${OUT_DIR}/vx_sim_host.log"

# 2. Ampere CUDA build (-DVX_WERROR=ON + ptxas register/spill stats)
echo "[2/5] Configuring & building AmpereXceed (${CUDA_ARCH})..." | tee -a "${OUT_DIR}/summary.log"
cmake -S "${REPO_ROOT}" -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCX_ARCH_PACK=ampere \
  -DCX_CUDA_ARCH="${CUDA_ARCH}" \
  -DCX_ENABLE_DFLASH2="${DFLASH2}" \
  -DVX_WERROR=ON \
  -DCMAKE_CUDA_FLAGS="-Xptxas=-v" \
  "${CMAKE_EXTRA[@]}" > "${OUT_DIR}/cmake_cuda.log" 2>&1

cmake --build "${BUILD_DIR}" -j "${JOBS}" 2>&1 | tee "${OUT_DIR}/build_cuda_ptxas.log"

# Summarize any stack frames or local-memory spills from ptxas -v output
grep -E "Compiling entry function|stack frame|spill stores|spill loads|Used [0-9]+ registers" \
  "${OUT_DIR}/build_cuda_ptxas.log" > "${OUT_DIR}/ptxas_registers.log" || true
SPILL_LINES="$(grep -E "spill stores|spill loads" "${OUT_DIR}/ptxas_registers.log" | grep -v "0 bytes spill stores, 0 bytes spill loads" || true)"
if [ -n "${SPILL_LINES}" ]; then
  echo "[WARN] Non-zero ptxas spill entries detected (see ptxas_registers.log):" | tee -a "${OUT_DIR}/summary.log"
  echo "${SPILL_LINES}" | head -n 20 | tee -a "${OUT_DIR}/summary.log"
else
  echo "[OK] Zero ptxas register spills across compiled CUDA targets." | tee -a "${OUT_DIR}/summary.log"
fi

if [ "${MODE}" = "offline-sm80" ]; then
  echo "[DONE] Offline sm_80 compile + ptxas audit + host CTest complete." | tee -a "${OUT_DIR}/summary.log"
  tar -czf "${OUT_DIR}.tar.gz" -C "$(dirname "${OUT_DIR}")" "$(basename "${OUT_DIR}")"
  echo "Artifact bundle: ${OUT_DIR}.tar.gz"
  exit 0
fi

# 3. Clean-env CUDA CTest + live hardware probe
echo "[3/5] Running CUDA CTest & vx probe..." | tee -a "${OUT_DIR}/summary.log"
(
  for k in $(compgen -v VX_ || true); do unset "$k"; done
  ctest --test-dir "${BUILD_DIR}" --output-on-failure
) | tee "${OUT_DIR}/ctest_cuda.log"

"${BUILD_DIR}/vx" --version | tee "${OUT_DIR}/vx_version.txt"
"${BUILD_DIR}/vx" probe --remeasure --json "${OUT_DIR}/probe.json" | tee "${OUT_DIR}/probe.log"

# 4. Numerical accuracy & prefill checks (requires --model)
if [ -n "${MODEL_PATH}" ]; then
  echo "[4/5] Running gpu-kcheck, pf-kcheck & plan checks on ${MODEL_PATH}..." | tee -a "${OUT_DIR}/summary.log"
  "${BUILD_DIR}/vx" inspect "${MODEL_PATH}" --json "${OUT_DIR}/inspect.json" > "${OUT_DIR}/inspect.log"
  "${BUILD_DIR}/vx" plan "${MODEL_PATH}" --notice | tee "${OUT_DIR}/plan_native.log"
  "${BUILD_DIR}/vx" gpu-kcheck "${MODEL_PATH}" --device 0 --rows 64 --timing | tee "${OUT_DIR}/gpu_kcheck.log"
  "${BUILD_DIR}/vx-prefill" pf-kcheck "${MODEL_PATH}" --device 0 | tee "${OUT_DIR}/pf_kcheck.log"

  if [ "${CMP64_PROXY}" -eq 1 ]; then
    echo "[4b/5] Running CMP 170HX 64GB proxy plan check (VX_SIM_VRAM_GB=64)..." | tee -a "${OUT_DIR}/summary.log"
    VX_SIM_VRAM_GB=64 "${BUILD_DIR}/vx" plan "${MODEL_PATH}" --notice | tee "${OUT_DIR}/plan_cmp64_proxy.log"
  fi

  if [ "${RUN_BENCH}" -eq 1 ]; then
    echo "[5/5] Running timing benchmarks (Strict --no-relax & Default Relax)..." | tee -a "${OUT_DIR}/summary.log"
    BENCH_ENV=()
    if [ -n "${DMTP_DIR}" ]; then
      BENCH_ENV+=("VX_DFLASH2_MODEL=${DMTP_DIR}" "VX_DFLASH2_DEVICE=0")
      if [ -n "${DMTP_VOCAB}" ]; then
        BENCH_ENV+=("VX_DFLASH2_VOCAB=${DMTP_VOCAB}")
      fi
    fi
    if [ -n "${PROMPT_SET}" ]; then
      env "${BENCH_ENV[@]}" "${BUILD_DIR}/vx" bench "${MODEL_PATH}" --set "${PROMPT_SET}" --n 1 --max-tokens 128 --no-relax --out "${OUT_DIR}/bench_strict.json" | tee "${OUT_DIR}/bench_strict.log"
      env "${BENCH_ENV[@]}" "${BUILD_DIR}/vx" bench "${MODEL_PATH}" --set "${PROMPT_SET}" --n 1,2,4 --max-tokens 128 --out "${OUT_DIR}/bench_relax.json" | tee "${OUT_DIR}/bench_relax.log"
    else
      echo "[INFO] --bench requested without --prompt-set; skipping vx bench (pass e.g. benchmarks/prompts/qwen4_35b/qwen4-bench12-serve.json)." | tee -a "${OUT_DIR}/summary.log"
    fi
  fi
else
  echo "[4/5] No --model supplied; skipped gpu-kcheck/pf-kcheck/bench." | tee -a "${OUT_DIR}/summary.log"
fi

# Capture post-run ECC / Xid health snapshot
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,ecc.errors.uncorrected.volatile.total,temperature.gpu,power.draw --format=csv \
    | tee "${OUT_DIR}/nvidia_smi_post.csv" || true
fi

tar -czf "${OUT_DIR}.tar.gz" -C "$(dirname "${OUT_DIR}")" "$(basename "${OUT_DIR}")"
echo "=== DONE === Bundle ready: ${OUT_DIR}.tar.gz" | tee -a "${OUT_DIR}/summary.log"
