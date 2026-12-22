#!/usr/bin/env bash
# VoltaXceed (`vx`) Linux Installer (x86_64 & ARM64)
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/wjsghk7664/VoltaXceed/main/scripts/install.sh | bash
# Optional env vars:
#   VX_VERSION=v0.4.5               Install a specific release tag (default: latest)
#   VX_INSTALL_DIR=/usr/local/bin   Destination directory (default: $HOME/.local/bin)
#   VX_REPO=wjsghk7664/VoltaXceed   Override GitHub repository
#   VX_ASSET=<asset-name>           Override release asset filename
set -euo pipefail

REPO="${VX_REPO:-wjsghk7664/VoltaXceed}"
VERSION="${VX_VERSION:-latest}"
INSTALL_DIR="${VX_INSTALL_DIR:-$HOME/.local/bin}"

OS="$(uname -s)"
if [[ "$OS" != "Linux" ]]; then
  echo "Error: install.sh supports Linux only (detected: $OS). On Windows, use scripts/install.ps1." >&2
  exit 1
fi

ARCH="$(uname -m)"
if [[ -n "${VX_ASSET:-}" ]]; then
  ASSET="$VX_ASSET"
else
  case "$ARCH" in
    x86_64|amd64)
      ASSET="vx-linux-x86_64-cuda"
      ;;
    aarch64|arm64)
      ASSET="vx-linux-aarch64-cuda"
      ;;
    *)
      echo "Error: unsupported CPU architecture '$ARCH' (expected x86_64 or aarch64)." >&2
      exit 1
      ;;
  esac
fi

if [[ "$VERSION" == "latest" ]]; then
  BASE_URL="https://github.com/${REPO}/releases/latest/download"
else
  BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}"
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "[vx] Downloading ${ASSET} (${VERSION}) from ${REPO}..."
curl -fL --retry 3 --retry-delay 2 "${BASE_URL}/${ASSET}" -o "${TMP_DIR}/${ASSET}"
curl -fL --retry 3 --retry-delay 2 "${BASE_URL}/SHA256SUMS.txt" -o "${TMP_DIR}/SHA256SUMS.txt"

EXPECTED_SHA="$(awk -v f="$ASSET" '$2 == f || $2 == ("*" f) { print tolower($1); exit }' "${TMP_DIR}/SHA256SUMS.txt")"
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
install -m 0755 "${TMP_DIR}/${ASSET}" "${INSTALL_DIR}/vx"

echo "[vx] Installed to ${INSTALL_DIR}/vx"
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
