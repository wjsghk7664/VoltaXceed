#!/usr/bin/env bash
# VoltaXceed (`vx`) Linux Installer
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/wjsghk7664/VoltaXceed/main/scripts/install.sh | bash
#   curl -fsSL https://raw.githubusercontent.com/wjsghk7664/VoltaXceed/main/scripts/install.sh | bash -s -- --host
# Optional flags / env vars:
#   --host / VX_VARIANT=host        Install host-only CPU/mock build instead of Volta CUDA build
#   --version TAG / VX_VERSION=TAG  Install a specific release tag (default: latest)
#   --install-dir DIR / VX_INSTALL_DIR=DIR   Destination directory (default: $HOME/.local/bin)
#   VX_REPO=wjsghk7664/VoltaXceed   Override GitHub repository
#   VX_ASSET=<asset-name>           Override exact release asset filename
set -euo pipefail

REPO="${VX_REPO:-wjsghk7664/VoltaXceed}"
VERSION="${VX_VERSION:-latest}"
INSTALL_DIR="${VX_INSTALL_DIR:-$HOME/.local/bin}"
VARIANT="${VX_VARIANT:-cuda}"
ASSET_OVERRIDE="${VX_ASSET:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)
      VARIANT="host"
      shift
      ;;
    --cuda)
      VARIANT="cuda"
      shift
      ;;
    --version)
      VERSION="${2:?--version requires a tag}"
      shift 2
      ;;
    --install-dir)
      INSTALL_DIR="${2:?--install-dir requires a path}"
      shift 2
      ;;
    -h|--help)
      sed -n '2,11p' "$0"
      exit 0
      ;;
    *)
      echo "Error: unknown argument '$1' (supported: --host, --cuda, --version TAG, --install-dir DIR)" >&2
      exit 1
      ;;
  esac
done

OS="$(uname -s)"
if [[ "$OS" != "Linux" ]]; then
  echo "Error: install.sh supports Linux only (detected: $OS). On Windows, use scripts/install.ps1." >&2
  exit 1
fi

ARCH_RAW="$(uname -m)"
case "$ARCH_RAW" in
  x86_64|amd64) ARCH="x86_64" ;;
  aarch64|arm64) ARCH="aarch64" ;;
  *)
    echo "Error: unsupported CPU architecture '$ARCH_RAW' (expected x86_64)." >&2
    exit 1
    ;;
esac

if [[ -z "$ASSET_OVERRIDE" && "$ARCH" != "x86_64" ]]; then
  echo "Error: prebuilt VoltaXceed Linux release archives currently target x86_64 (detected: ${ARCH_RAW})." >&2
  echo "Build from source: https://github.com/${REPO}" >&2
  exit 1
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

# Resolve release tag and inspect actual GitHub Release assets dynamically.
TAG=""
RELEASE_JSON="${TMP_DIR}/release.json"
if [[ "$VERSION" == "latest" ]]; then
  API_URL="https://api.github.com/repos/${REPO}/releases/latest"
else
  API_URL="https://api.github.com/repos/${REPO}/releases/tags/${VERSION}"
fi

if curl -fsSL -H "Accept: application/vnd.github+json" -H "User-Agent: VoltaXceed-Installer" \
     "$API_URL" -o "$RELEASE_JSON" 2>/dev/null; then
  TAG="$(grep -m1 '"tag_name"' "$RELEASE_JSON" | sed -E 's/.*"tag_name"[[:space:]]*:[[:space:]]*"([^"]+)".*/\1/' || true)"
fi

if [[ -z "$TAG" ]]; then
  if [[ "$VERSION" == "latest" ]]; then
    FINAL_URL="$(curl -fsSLI -o /dev/null -w '%{url_effective}' "https://github.com/${REPO}/releases/latest" || true)"
    TAG="${FINAL_URL##*/}"
  else
    TAG="$VERSION"
  fi
fi

if [[ -z "$TAG" || "$TAG" == "latest" || "$TAG" == "releases" ]]; then
  echo "Error: could not resolve release tag for ${REPO} (version=${VERSION})." >&2
  echo "Pass VX_VERSION=vX.Y.Z or check https://github.com/${REPO}/releases" >&2
  exit 1
fi

BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"

if [[ -n "$ASSET_OVERRIDE" ]]; then
  ASSET="$ASSET_OVERRIDE"
else
  ASSET=""
  if [[ -s "$RELEASE_JSON" ]]; then
    ASSET_NAMES="$(grep '"name"' "$RELEASE_JSON" | sed -E 's/.*"name"[[:space:]]*:[[:space:]]*"([^"]+)".*/\1/' || true)"
    if [[ "$VARIANT" == "host" ]]; then
      ASSET="$(printf '%s\n' "$ASSET_NAMES" | grep -E "^voltaxceed-.*-linux-${ARCH}-host\.tar\.gz$" | head -n 1 || true)"
    else
      ASSET="$(printf '%s\n' "$ASSET_NAMES" | grep -E "^voltaxceed-.*-linux-${ARCH}-.*cuda.*\.tar\.gz$" | head -n 1 || true)"
    fi
  fi
  if [[ -z "$ASSET" ]]; then
    if [[ "$VARIANT" == "host" ]]; then
      ASSET="voltaxceed-${TAG}-linux-${ARCH}-host.tar.gz"
    else
      ASSET="voltaxceed-${TAG}-linux-${ARCH}-volta-sm70-cuda12.9.tar.gz"
    fi
  fi
fi

echo "[vx] Downloading ${ASSET} (${TAG}, variant=${VARIANT}) from ${REPO}..."
curl -fL --retry 3 --retry-delay 2 "${BASE_URL}/${ASSET}" -o "${TMP_DIR}/${ASSET}"
curl -fL --retry 3 --retry-delay 2 "${BASE_URL}/SHA256SUMS.txt" -o "${TMP_DIR}/SHA256SUMS.txt"

EXPECTED_SHA="$(awk -v f="$ASSET" '$2 == f || $2 == ("*" f) || $2 == ("./" f) { print tolower($1); exit }' "${TMP_DIR}/SHA256SUMS.txt")"
if [[ -z "$EXPECTED_SHA" ]]; then
  echo "Error: could not find ${ASSET} entry in SHA256SUMS.txt" >&2
  exit 1
fi

if command -v sha256sum >/dev/null 2>&1; then
  ACTUAL_SHA="$(sha256sum "${TMP_DIR}/${ASSET}" | awk '{print tolower($1)}')"
elif command -v shasum >/dev/null 2>&1; then
  ACTUAL_SHA="$(shasum -a 256 "${TMP_DIR}/${ASSET}" | awk '{print tolower($1)}')"
else
  echo "Error: neither sha256sum nor shasum is installed; cannot verify checksum." >&2
  exit 1
fi

if [[ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]]; then
  echo "Error: SHA-256 mismatch for ${ASSET}!" >&2
  echo "  expected: ${EXPECTED_SHA}" >&2
  echo "  actual  : ${ACTUAL_SHA}" >&2
  exit 1
fi
echo "[vx] SHA-256 verified (${ACTUAL_SHA:0:16}...)"

mkdir -p "$INSTALL_DIR"

if [[ "$ASSET" == *.tar.gz || "$ASSET" == *.tgz ]]; then
  if ! command -v tar >/dev/null 2>&1; then
    echo "Error: 'tar' is required to extract ${ASSET}." >&2
    exit 1
  fi
  EXTRACT_DIR="${TMP_DIR}/extract"
  mkdir -p "$EXTRACT_DIR"
  tar -xzf "${TMP_DIR}/${ASSET}" -C "$EXTRACT_DIR"

  VX_BIN="$(find "$EXTRACT_DIR" -type f -name 'vx' | head -n 1 || true)"
  if [[ -z "$VX_BIN" ]]; then
    echo "Error: archive ${ASSET} did not contain a 'vx' binary." >&2
    exit 1
  fi
  # Resolve the CMake install root (parent of bin/, or directory containing vx).
  BIN_SRC_DIR="$(dirname "$VX_BIN")"
  if [[ "$(basename "$BIN_SRC_DIR")" == "bin" ]]; then
    BUNDLE_ROOT="$(dirname "$BIN_SRC_DIR")"
  else
    BUNDLE_ROOT="$BIN_SRC_DIR"
  fi

  # P1-11: Preserve CMake install layout (`bin/*` + `share/voltaxceed/{scripts,assets}` + `share/licenses/voltaxceed/`)
  # matching `cli.cpp` (`find_bundled_script`) and `gpu_backend.cpp` (`public_asset_dirs`) so `vx pull --list` works out-of-tree.
  for bin_name in vx vx-serve vx-spec vx-tier vx-prefill; do
    CAND_BIN=""
    if [[ -f "${BIN_SRC_DIR}/${bin_name}" ]]; then
      CAND_BIN="${BIN_SRC_DIR}/${bin_name}"
    else
      CAND_BIN="$(find "$EXTRACT_DIR" -type f -name "$bin_name" | head -n 1 || true)"
    fi
    if [[ -n "$CAND_BIN" ]]; then
      install -m 0755 "$CAND_BIN" "${INSTALL_DIR}/${bin_name}"
      echo "[vx] Installed ${INSTALL_DIR}/${bin_name}"
    fi
  done

  INSTALL_CLEAN="${INSTALL_DIR%/}"
  if [[ "$(basename "$INSTALL_CLEAN")" == "bin" ]]; then
    SHARE_DST="$(dirname "$INSTALL_CLEAN")/share"
    SCRIPTS_DST="${SHARE_DST}/voltaxceed/scripts"
    ASSETS_DST="${SHARE_DST}/voltaxceed/assets"
    LICENSES_DST="${SHARE_DST}/licenses/voltaxceed"
  else
    SCRIPTS_DST="${INSTALL_CLEAN}/scripts"
    ASSETS_DST="${INSTALL_CLEAN}/assets"
    LICENSES_DST="${INSTALL_CLEAN}/licenses"
  fi

  copy_dir_contents() {
    local src="$1"
    local dst="$2"
    if [[ -d "$src" ]]; then
      mkdir -p "$dst"
      cp -R "${src}/." "$dst/"
      echo "[vx] Installed ${dst}"
    fi
  }

  if [[ -d "${BUNDLE_ROOT}/share/voltaxceed/scripts" ]]; then
    copy_dir_contents "${BUNDLE_ROOT}/share/voltaxceed/scripts" "$SCRIPTS_DST"
  elif [[ -d "${BUNDLE_ROOT}/scripts" ]]; then
    copy_dir_contents "${BUNDLE_ROOT}/scripts" "$SCRIPTS_DST"
  fi
  if [[ -d "${BUNDLE_ROOT}/share/voltaxceed/assets" ]]; then
    copy_dir_contents "${BUNDLE_ROOT}/share/voltaxceed/assets" "$ASSETS_DST"
  elif [[ -d "${BUNDLE_ROOT}/assets" ]]; then
    copy_dir_contents "${BUNDLE_ROOT}/assets" "$ASSETS_DST"
  fi
  if [[ -d "${BUNDLE_ROOT}/share/licenses/voltaxceed" ]]; then
    copy_dir_contents "${BUNDLE_ROOT}/share/licenses/voltaxceed" "$LICENSES_DST"
  fi
else
  install -m 0755 "${TMP_DIR}/${ASSET}" "${INSTALL_DIR}/vx"
  echo "[vx] Installed ${INSTALL_DIR}/vx"
fi

"${INSTALL_DIR}/vx" --version || true

case ":$PATH:" in
  *":${INSTALL_DIR}:"*) ;;
  *)
    echo ""
    echo "Add ${INSTALL_DIR} to your PATH:"
    echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
    ;;
esac

echo ""
echo "Quick Start:"
echo "  vx probe"
echo "  vx pull --list"
echo "  vx list"
echo "  vx serve <model.gguf|dir>"
