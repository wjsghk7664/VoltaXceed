#!/usr/bin/env sh
# CUDAXceed (`vx`) One-Line Linux Installer
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/wjsghk7664/CUDAXceed/main/scripts/install.sh | sh
#   curl -fsSL https://raw.githubusercontent.com/wjsghk7664/CUDAXceed/main/scripts/install.sh | sh -s -- --host
#   VX_VERSION=v0.5.0 VX_INSTALL_DIR=$HOME/.local/bin sh install.sh
set -eu

REPO="${VX_REPO:-wjsghk7664/CUDAXceed}"
VERSION="${VX_VERSION:-latest}"
VARIANT="${VX_VARIANT:-cuda}"
INSTALL_DIR="${VX_INSTALL_DIR:-$HOME/.local/bin}"

while [ $# -gt 0 ]; do
  case "$1" in
    --host) VARIANT="host"; shift ;;
    --cuda) VARIANT="cuda"; shift ;;
    --version) VERSION="${2:?--version requires a tag}"; shift 2 ;;
    --install-dir) INSTALL_DIR="${2:?--install-dir requires a path}"; shift 2 ;;
    -h|--help)
      echo "Usage: install.sh [--cuda|--host] [--version <tag>] [--install-dir <dir>]"
      exit 0 ;;
    *)
      echo "[CUDAXceed] Unknown argument: $1" >&2
      exit 1 ;;
  esac
done

ARCH="$(uname -m)"
if [ "$ARCH" != "x86_64" ] && [ "$ARCH" != "amd64" ]; then
  echo "[CUDAXceed] Unsupported architecture: $ARCH (currently x86_64 Linux is supported)." >&2
  exit 1
fi

if ! command -v curl >/dev/null 2>&1; then
  echo "[CUDAXceed] curl is required." >&2
  exit 1
fi
if ! command -v tar >/dev/null 2>&1; then
  echo "[CUDAXceed] tar is required." >&2
  exit 1
fi

# Resolve exact release tag so asset names match `.github/workflows/release.yml`:
#   cudaxceed-${SAFE_TAG}-linux-x86_64-cuda12.9-allarch.tar.gz
#   cudaxceed-${SAFE_TAG}-linux-x86_64-host.tar.gz
#   SHA256SUMS.txt
TAG="$VERSION"
if [ "$TAG" = "latest" ]; then
  TAG="$(curl -fsSL "https://api.github.com/repos/$REPO/releases/latest" \
    | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)"
  if [ -z "$TAG" ]; then
    echo "[CUDAXceed] Failed to resolve latest release tag from https://github.com/$REPO/releases" >&2
    exit 1
  fi
fi

SAFE_TAG="$(printf '%s' "$TAG" | tr -c 'A-Za-z0-9._-' '-')"
if [ "$VARIANT" = "host" ]; then
  ASSET="cudaxceed-${SAFE_TAG}-linux-x86_64-host.tar.gz"
else
  ASSET="cudaxceed-${SAFE_TAG}-linux-x86_64-cuda12.9-allarch.tar.gz"
fi

BASE_URL="https://github.com/$REPO/releases/download/$TAG"
URL="$BASE_URL/$ASSET"
SHA_URL="$BASE_URL/SHA256SUMS.txt"

mkdir -p "$INSTALL_DIR"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

TMP_ARCHIVE="$TMP_DIR/$ASSET"
TMP_SHA="$TMP_DIR/SHA256SUMS.txt"

echo "[CUDAXceed] Downloading $ASSET ($TAG)..."
if ! curl -fL --progress-bar "$URL" -o "$TMP_ARCHIVE"; then
  echo "[CUDAXceed] Download failed: $URL" >&2
  echo "[CUDAXceed] Check available releases at https://github.com/$REPO/releases" >&2
  exit 1
fi

echo "[CUDAXceed] Verifying SHA-256 checksum via SHA256SUMS.txt..."
if ! curl -fsSL "$SHA_URL" -o "$TMP_SHA"; then
  echo "[CUDAXceed] Failed to download SHA256SUMS.txt from $SHA_URL; refusing unverified install." >&2
  exit 1
fi
EXPECTED="$(awk -v f="$ASSET" '$2 == f || $2 == "*"f || $2 == "./"f { print tolower($1); exit }' "$TMP_SHA")"
if [ -z "$EXPECTED" ]; then
  echo "[CUDAXceed] Checksum entry for $ASSET not found in SHA256SUMS.txt!" >&2
  exit 1
fi
if command -v sha256sum >/dev/null 2>&1; then
  GOT="$(sha256sum "$TMP_ARCHIVE" | awk '{print tolower($1)}')"
elif command -v shasum >/dev/null 2>&1; then
  GOT="$(shasum -a 256 "$TMP_ARCHIVE" | awk '{print tolower($1)}')"
else
  echo "[CUDAXceed] Neither sha256sum nor shasum found; cannot verify SHA-256." >&2
  exit 1
fi
if [ "$EXPECTED" != "$GOT" ]; then
  echo "[CUDAXceed] SHA-256 mismatch! expected=$EXPECTED got=$GOT" >&2
  exit 1
fi
echo "[CUDAXceed] SHA-256 verified ($GOT)."

EXTRACT_DIR="$TMP_DIR/extract"
mkdir -p "$EXTRACT_DIR"
tar -xzf "$TMP_ARCHIVE" -C "$EXTRACT_DIR"

# Locate extracted package root (CMake install prefix layout: <pkg>/bin/* + <pkg>/share/cudaxceed/*)
VX_BIN="$(find "$EXTRACT_DIR" -maxdepth 4 -type f -name "vx" | head -n 1 || true)"
if [ -z "$VX_BIN" ]; then
  echo "[CUDAXceed] Archive $ASSET did not contain a 'vx' binary!" >&2
  exit 1
fi
BIN_SRC_DIR="$(dirname "$VX_BIN")"
if [ "$(basename "$BIN_SRC_DIR")" = "bin" ]; then
  PKG_ROOT="$(dirname "$BIN_SRC_DIR")"
else
  PKG_ROOT="$BIN_SRC_DIR"
fi

INSTALLED=0
for bin_name in vx vx-serve vx-spec vx-tier vx-prefill; do
  if [ -f "$BIN_SRC_DIR/$bin_name" ]; then
    chmod +x "$BIN_SRC_DIR/$bin_name"
    cp -f "$BIN_SRC_DIR/$bin_name" "$INSTALL_DIR/$bin_name"
    echo "[CUDAXceed] Installed $INSTALL_DIR/$bin_name"
    INSTALLED=$((INSTALLED + 1))
  fi
done
if [ "$INSTALLED" -eq 0 ]; then
  echo "[CUDAXceed] Failed installing any CUDAXceed binaries from $ASSET!" >&2
  exit 1
fi

# Preserve relative `share/cudaxceed/` (`scripts/vx_pull.py`, `scripts/vx_mtp_fetch.py`, `assets/`)
# and `share/licenses/cudaxceed/` layout so out-of-tree `vx pull` and `vx fetch-mtp` work immediately.
if [ "$(basename "$INSTALL_DIR")" = "bin" ]; then
  SHARE_DIR="$(dirname "$INSTALL_DIR")/share"
else
  SHARE_DIR="$INSTALL_DIR/share"
fi

if [ -d "$PKG_ROOT/share/cudaxceed" ]; then
  mkdir -p "$SHARE_DIR/cudaxceed"
  cp -Rf "$PKG_ROOT/share/cudaxceed/." "$SHARE_DIR/cudaxceed/"
  if [ -d "$SHARE_DIR/cudaxceed/scripts" ]; then
    chmod +x "$SHARE_DIR/cudaxceed/scripts/"*.py 2>/dev/null || true
    # When installing directly into a non-`bin` directory, also mirror scripts/ alongside `vx`
    # so `find_bundled_script` finds `<exe_dir>/scripts/*.py`.
    if [ "$(basename "$INSTALL_DIR")" != "bin" ]; then
      mkdir -p "$INSTALL_DIR/scripts"
      cp -Rf "$PKG_ROOT/share/cudaxceed/scripts/." "$INSTALL_DIR/scripts/"
      chmod +x "$INSTALL_DIR/scripts/"*.py 2>/dev/null || true
    fi
  fi
  echo "[CUDAXceed] Installed companion assets/scripts into $SHARE_DIR/cudaxceed"
fi

if [ -d "$PKG_ROOT/share/licenses/cudaxceed" ]; then
  mkdir -p "$SHARE_DIR/licenses/cudaxceed"
  cp -Rf "$PKG_ROOT/share/licenses/cudaxceed/." "$SHARE_DIR/licenses/cudaxceed/"
fi

case ":$PATH:" in
  *":$INSTALL_DIR:"*) ;;
  *)
    for rc in "$HOME/.bashrc" "$HOME/.zshrc"; do
      if [ -f "$rc" ] && ! grep -q "$INSTALL_DIR" "$rc"; then
        printf '\nexport PATH="%s:$PATH"\n' "$INSTALL_DIR" >> "$rc"
      fi
    done
    echo "[CUDAXceed] Added $INSTALL_DIR to PATH (restart shell or run: export PATH=\"$INSTALL_DIR:\$PATH\")."
    ;;
esac

echo "[CUDAXceed] Ready! Try:"
echo "  vx --version"
echo "  vx serve <model.gguf|model.fitq|dir> --ctx auto"
echo "  vx dense pull hf:<org>/<repo>:Q4_K_M"
