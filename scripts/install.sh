#!/usr/bin/env sh
# VoltaXceed (`vx`) One-Line Linux Installer
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/wjsghk7664/VoltaXceed/main/scripts/install.sh | sh
#   curl -fsSL https://raw.githubusercontent.com/wjsghk7664/VoltaXceed/main/scripts/install.sh | sh -s -- --host
#   curl -fsSL https://raw.githubusercontent.com/wjsghk7664/VoltaXceed/main/scripts/install.sh | sh -s -- --arch sm80-sm86
#   VX_VERSION=v1.2.0 VX_INSTALL_DIR=$HOME/.local/bin sh install.sh
set -eu

REPO="${VX_REPO:-wjsghk7664/VoltaXceed}"
BRAND="${VX_BRAND:-VoltaXceed}"
ASSET_PREFIX="${VX_ASSET_PREFIX:-voltaxceed}"
PRIMARY_BIN="${VX_PRIMARY_BIN:-vx}"
VERSION="${VX_VERSION:-latest}"
VARIANT="${VX_VARIANT:-cuda}"
ARCH_REQ="${VX_ARCH:-}"
INSTALL_DIR="${VX_INSTALL_DIR:-$HOME/.local/bin}"

while [ $# -gt 0 ]; do
  case "$1" in
    --host) VARIANT="host"; shift ;;
    --cuda) VARIANT="cuda"; shift ;;
    --arch) ARCH_REQ="${2:?--arch requires a value (e.g. sm70-sm75, sm80-sm86, sm89-sm90a, sm120a)}"; shift 2 ;;
    --arch=*) ARCH_REQ="${1#--arch=}"; shift ;;
    --version) VERSION="${2:?--version requires a tag}"; shift 2 ;;
    --version=*) VERSION="${1#--version=}"; shift ;;
    --install-dir) INSTALL_DIR="${2:?--install-dir requires a path}"; shift 2 ;;
    --install-dir=*) INSTALL_DIR="${1#--install-dir=}"; shift ;;
    -h|--help)
      echo "Usage: install.sh [--cuda|--host] [--arch <sm70-sm75|sm80-sm86|sm89-sm90a|sm120a|slug>] [--version <tag>] [--install-dir <dir>]"
      exit 0 ;;
    *)
      echo "[$BRAND] Unknown argument: $1" >&2
      exit 1 ;;
  esac
done

UNAME_M="$(uname -m)"
case "$UNAME_M" in
  x86_64|amd64) PLATFORM="linux-x86_64" ;;
  aarch64|arm64) PLATFORM="linux-arm64" ;;
  *)
    echo "[$BRAND] Unsupported architecture: $UNAME_M (supported: x86_64, arm64/aarch64 Linux)." >&2
    exit 1 ;;
esac

if ! command -v curl >/dev/null 2>&1; then
  echo "[$BRAND] curl is required." >&2
  exit 1
fi
if ! command -v tar >/dev/null 2>&1; then
  echo "[$BRAND] tar is required." >&2
  exit 1
fi

# Resolve latest release tag via redirect first (avoids 60 req/hr unauthenticated GitHub API limit).
TAG="$VERSION"
if [ "$TAG" = "latest" ]; then
  FINAL_URL="$(curl -fsSI -L -o /dev/null -w '%{url_effective}' "https://github.com/$REPO/releases/latest" 2>/dev/null || true)"
  case "$FINAL_URL" in
    */releases/tag/*)
      TAG="$(printf '%s' "${FINAL_URL##*/releases/tag/}" | tr -d '\r\n' | sed 's/[?#].*$//')"
      ;;
    *)
      TAG=""
      ;;
  esac
  if [ -z "$TAG" ]; then
    TAG="$(curl -fsSL "https://api.github.com/repos/$REPO/releases/latest" \
      | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)"
  fi
  if [ -z "$TAG" ]; then
    echo "[$BRAND] Failed to resolve latest release tag from https://github.com/$REPO/releases" >&2
    exit 1
  fi
fi

SAFE_TAG="$(printf '%s' "$TAG" | tr -c 'A-Za-z0-9._-' '-')"
BASE_URL="https://github.com/$REPO/releases/download/$TAG"
SHA_URL="$BASE_URL/SHA256SUMS.txt"

mkdir -p "$INSTALL_DIR"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

TMP_SHA="$TMP_DIR/SHA256SUMS.txt"
echo "[$BRAND] Fetching release manifest ($TAG)..."
if ! curl -fsSL "$SHA_URL" -o "$TMP_SHA"; then
  echo "[$BRAND] Failed to download SHA256SUMS.txt from $SHA_URL; refusing unverified install." >&2
  echo "[$BRAND] Check available releases at https://github.com/$REPO/releases" >&2
  exit 1
fi

# Extract available archive filenames from SHA256SUMS.txt (strip optional leading '*' or './').
AVAILABLE_ASSETS="$(awk '{ f=$2; sub(/^\*/, "", f); sub(/^\.\//, "", f); if (f != "") print f }' "$TMP_SHA" | tr -d '\r')"

# Detect GPU compute capability via nvidia-smi when choosing a CUDA archive automatically.
DETECTED_CC=""
DETECTED_BUCKET=""
LEGACY_BUCKET=""
if [ "$VARIANT" != "host" ] && [ -z "$ARCH_REQ" ]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    RAW_CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' \r' || true)"
    case "$RAW_CC" in
      [0-9]*.[0-9]*)
        CC_MAJ="${RAW_CC%%.*}"
        CC_MIN="${RAW_CC#*.}"
        CC_MIN="${CC_MIN%%[^0-9]*}"
        if [ -n "$CC_MAJ" ] && [ -n "$CC_MIN" ]; then
          DETECTED_CC=$((CC_MAJ * 10 + CC_MIN))
          if [ "$DETECTED_CC" -ge 100 ]; then
            DETECTED_BUCKET="sm120a"
            LEGACY_BUCKET="sm89-sm120a"
          elif [ "$DETECTED_CC" -ge 89 ]; then
            DETECTED_BUCKET="sm89-sm90a"
            LEGACY_BUCKET="sm89-sm120a"
          elif [ "$DETECTED_CC" -ge 80 ]; then
            DETECTED_BUCKET="sm80-sm86"
            LEGACY_BUCKET="sm70-sm86"
          else
            DETECTED_BUCKET="sm70-sm75"
            LEGACY_BUCKET="sm70-sm86"
          fi
          echo "[$BRAND] Detected GPU compute capability sm_${DETECTED_CC} (preferred pack: $DETECTED_BUCKET)."
        fi
        ;;
    esac
  fi
fi

ASSET=""
if [ "$VARIANT" = "host" ]; then
  ASSET="$(printf '%s\n' "$AVAILABLE_ASSETS" | grep -E -- "^${ASSET_PREFIX}-.*-${PLATFORM}-host\.tar\.gz$" | head -n 1 || true)"
  if [ -z "$ASSET" ]; then
    ASSET="$(printf '%s\n' "$AVAILABLE_ASSETS" | grep -E -- "-${PLATFORM}-host\.tar\.gz$" | head -n 1 || true)"
  fi
else
  CUDA_ASSETS="$(printf '%s\n' "$AVAILABLE_ASSETS" | grep -E -- "-${PLATFORM}-cuda.*\.tar\.gz$" || true)"
  CUDA_COUNT="$(printf '%s\n' "$CUDA_ASSETS" | grep -c -- '\.tar\.gz$' || true)"
  if [ -n "$ARCH_REQ" ]; then
    ASSET="$(printf '%s\n' "$CUDA_ASSETS" | grep -F -- "-${ARCH_REQ}.tar.gz" | head -n 1 || true)"
    if [ -z "$ASSET" ]; then
      ASSET="$(printf '%s\n' "$CUDA_ASSETS" | grep -F -- "${ARCH_REQ}" | head -n 1 || true)"
    fi
    # All-in-one multi-arch CUDA tarball (no -smXX suffix) covers legacy --arch packs/flags (sm70..sm120a).
    if [ -z "$ASSET" ] && [ "$CUDA_COUNT" -eq 1 ]; then
      SINGLE_CUDA="$(printf '%s\n' "$CUDA_ASSETS" | head -n 1)"
      case "$SINGLE_CUDA" in
        *-sm*.tar.gz) ;;
        *)
          ARCH_LC="$(printf '%s' "$ARCH_REQ" | tr '[:upper:]' '[:lower:]')"
          case "$ARCH_LC" in
            all|sm70|sm75|sm80|sm86|sm89|sm90|sm90a|sm120|sm120a|sm70-sm75|sm70-sm86|sm80-sm86|sm89-sm90a|volta|turing|ampere|ada|hopper|blackwell)
              ASSET="$SINGLE_CUDA"
              echo "[$BRAND] Note: $ASSET is an all-in-one multi-arch bundle covering '$ARCH_REQ'."
              ;;
          esac
          ;;
      esac
    fi
  else
    if [ "$CUDA_COUNT" -eq 1 ]; then
      ASSET="$(printf '%s\n' "$CUDA_ASSETS" | head -n 1)"
    elif [ "$CUDA_COUNT" -gt 1 ]; then
      if [ -n "$DETECTED_BUCKET" ]; then
        ASSET="$(printf '%s\n' "$CUDA_ASSETS" | grep -F -- "-${DETECTED_BUCKET}.tar.gz" | head -n 1 || true)"
        if [ -z "$ASSET" ]; then
          ASSET="$(printf '%s\n' "$CUDA_ASSETS" | grep -F -- "${DETECTED_BUCKET}" | head -n 1 || true)"
        fi
      fi
      if [ -z "$ASSET" ] && [ -n "$DETECTED_CC" ]; then
        ASSET="$(printf '%s\n' "$CUDA_ASSETS" | grep -F -- "sm${DETECTED_CC}" | head -n 1 || true)"
      fi
      if [ -z "$ASSET" ] && [ -n "$LEGACY_BUCKET" ]; then
        ASSET="$(printf '%s\n' "$CUDA_ASSETS" | grep -F -- "${LEGACY_BUCKET}" | head -n 1 || true)"
      fi
      if [ -z "$ASSET" ]; then
        ASSET="$(printf '%s\n' "$CUDA_ASSETS" | grep -F -- "sm89-sm90a" | head -n 1 || true)"
      fi
      if [ -z "$ASSET" ]; then
        ASSET="$(printf '%s\n' "$CUDA_ASSETS" | grep -F -- "sm80-sm86" | head -n 1 || true)"
      fi
      if [ -z "$ASSET" ]; then
        ASSET="$(printf '%s\n' "$CUDA_ASSETS" | head -n 1 || true)"
      fi
      if [ -z "$DETECTED_CC" ] && [ -n "$ASSET" ]; then
        echo "[$BRAND] Note: nvidia-smi not found; selected $ASSET (override with --arch sm70-sm75|sm80-sm86|sm89-sm90a|sm120a or --host)."
      fi
    fi
  fi
fi

if [ -z "$ASSET" ]; then
  echo "[$BRAND] No matching $PLATFORM ($VARIANT${ARCH_REQ:+, arch=$ARCH_REQ}) archive found in release '$TAG'." >&2
  echo "[$BRAND] Available assets in SHA256SUMS.txt:" >&2
  printf '  %s\n' "$AVAILABLE_ASSETS" >&2
  echo "[$BRAND] Try --host, --arch <slug>, or check https://github.com/$REPO/releases" >&2
  exit 1
fi

URL="$BASE_URL/$ASSET"
TMP_ARCHIVE="$TMP_DIR/$ASSET"

echo "[$BRAND] Downloading $ASSET ($TAG)..."
if ! curl -fL --progress-bar "$URL" -o "$TMP_ARCHIVE"; then
  echo "[$BRAND] Download failed: $URL" >&2
  echo "[$BRAND] Check available releases at https://github.com/$REPO/releases" >&2
  exit 1
fi

echo "[$BRAND] Verifying SHA-256 checksum via SHA256SUMS.txt..."
EXPECTED="$(awk -v f="$ASSET" '{ n=$2; sub(/^\*/, "", n); sub(/^\.\//, "", n); sub(/\r$/, "", n); if (n == f) { print tolower($1); exit } }' "$TMP_SHA")"
if [ -z "$EXPECTED" ]; then
  echo "[$BRAND] Checksum entry for $ASSET not found in SHA256SUMS.txt!" >&2
  exit 1
fi
if command -v sha256sum >/dev/null 2>&1; then
  GOT="$(sha256sum "$TMP_ARCHIVE" | awk '{print tolower($1)}')"
elif command -v shasum >/dev/null 2>&1; then
  GOT="$(shasum -a 256 "$TMP_ARCHIVE" | awk '{print tolower($1)}')"
else
  echo "[$BRAND] Neither sha256sum nor shasum found; cannot verify SHA-256." >&2
  exit 1
fi
if [ "$EXPECTED" != "$GOT" ]; then
  echo "[$BRAND] SHA-256 mismatch! expected=$EXPECTED got=$GOT" >&2
  exit 1
fi
echo "[$BRAND] SHA-256 verified ($GOT)."

EXTRACT_DIR="$TMP_DIR/extract"
mkdir -p "$EXTRACT_DIR"
tar -xzf "$TMP_ARCHIVE" -C "$EXTRACT_DIR"

# Locate extracted package root (CMake install prefix layout: <pkg>/bin/* + <pkg>/lib/* + <pkg>/share/*)
FOUND_BIN="$(find "$EXTRACT_DIR" -maxdepth 4 -type f \( -name "$PRIMARY_BIN" -o -name "vx" \) | head -n 1 || true)"
if [ -z "$FOUND_BIN" ]; then
  echo "[$BRAND] Archive $ASSET did not contain '$PRIMARY_BIN' or 'vx'!" >&2
  exit 1
fi
BIN_SRC_DIR="$(dirname "$FOUND_BIN")"
if [ "$(basename "$BIN_SRC_DIR")" = "bin" ]; then
  PKG_ROOT="$(dirname "$BIN_SRC_DIR")"
else
  PKG_ROOT="$BIN_SRC_DIR"
fi

INSTALLED=0
for bin_name in vx vx-serve vx-spec vx-tier vx-prefill vxd txd axd adx hxd bxd; do
  if [ -L "$BIN_SRC_DIR/$bin_name" ]; then
    LINK_TARGET="$(readlink "$BIN_SRC_DIR/$bin_name")"
    ln -snf "$LINK_TARGET" "$INSTALL_DIR/$bin_name"
    echo "[$BRAND] Installed symlink $INSTALL_DIR/$bin_name -> $LINK_TARGET"
    INSTALLED=$((INSTALLED + 1))
  elif [ -f "$BIN_SRC_DIR/$bin_name" ]; then
    chmod +x "$BIN_SRC_DIR/$bin_name"
    # Unlink first so installing standalone binaries over a previous multicall symlink
    # (e.g. vx-serve -> vx) never follows the symlink and overwrites vx.
    rm -f "$INSTALL_DIR/$bin_name"
    cp -f "$BIN_SRC_DIR/$bin_name" "$INSTALL_DIR/$bin_name"
    echo "[$BRAND] Installed $INSTALL_DIR/$bin_name"
    INSTALLED=$((INSTALLED + 1))
  fi
done
if [ "$INSTALLED" -eq 0 ]; then
  echo "[$BRAND] Failed installing any binaries from $ASSET!" >&2
  exit 1
fi

# Compute sibling lib/ and share/ directories when INSTALL_DIR ends with /bin.
if [ "$(basename "$INSTALL_DIR")" = "bin" ]; then
  PREFIX_DIR="$(dirname "$INSTALL_DIR")"
  LIB_DIR="$PREFIX_DIR/lib"
  SHARE_DIR="$PREFIX_DIR/share"
else
  LIB_DIR="$INSTALL_DIR"
  SHARE_DIR="$INSTALL_DIR/share"
fi

# Install shared encoder libraries (libfitq_encoder.so, libvtq_encoder.so, etc.) if shipped.
for lib_src_dir in "$PKG_ROOT/lib" "$PKG_ROOT/lib64" "$BIN_SRC_DIR"; do
  if [ -d "$lib_src_dir" ]; then
    for so_file in "$lib_src_dir"/*.so "$lib_src_dir"/*.so.*; do
      if [ -f "$so_file" ]; then
        mkdir -p "$LIB_DIR"
        rm -f "$LIB_DIR/$(basename "$so_file")"
        cp -f "$so_file" "$LIB_DIR/$(basename "$so_file")"
        echo "[$BRAND] Installed $LIB_DIR/$(basename "$so_file")"
      fi
    done
  fi
done

# Preserve relative share/<slug>/ (scripts/vx_pull.py, scripts/vx_mtp_fetch.py, assets/) and share/licenses/.
if [ -d "$PKG_ROOT/share" ]; then
  for sub in "$PKG_ROOT/share"/*; do
    [ -d "$sub" ] || continue
    sub_name="$(basename "$sub")"
    mkdir -p "$SHARE_DIR/$sub_name"
    cp -Rf "$sub/." "$SHARE_DIR/$sub_name/"
    if [ "$sub_name" != "licenses" ] && [ -d "$SHARE_DIR/$sub_name/scripts" ]; then
      chmod +x "$SHARE_DIR/$sub_name/scripts/"*.py 2>/dev/null || true
      if [ "$(basename "$INSTALL_DIR")" != "bin" ]; then
        mkdir -p "$INSTALL_DIR/scripts"
        cp -Rf "$SHARE_DIR/$sub_name/scripts/." "$INSTALL_DIR/scripts/"
        chmod +x "$INSTALL_DIR/scripts/"*.py 2>/dev/null || true
      fi
      echo "[$BRAND] Installed companion assets/scripts into $SHARE_DIR/$sub_name"
    fi
  done
fi

case ":$PATH:" in
  *":$INSTALL_DIR:"*) ;;
  *)
    ADDED_RC=0
    for rc in "$HOME/.bashrc" "$HOME/.zshrc" "$HOME/.profile"; do
      if [ -f "$rc" ]; then
        if ! grep -Fq -- "$INSTALL_DIR" "$rc"; then
          printf '\nexport PATH="%s:$PATH"\n' "$INSTALL_DIR" >> "$rc"
        fi
        ADDED_RC=1
      fi
    done
    if [ "$ADDED_RC" -eq 0 ]; then
      printf '\nexport PATH="%s:$PATH"\n' "$INSTALL_DIR" >> "$HOME/.profile"
    fi
    echo "[$BRAND] Added $INSTALL_DIR to PATH (restart shell or run: export PATH=\"$INSTALL_DIR:\$PATH\")."
    ;;
esac

echo "[$BRAND] Ready! Try:"
echo "  $PRIMARY_BIN --version"
echo "  $PRIMARY_BIN serve <model.gguf|model.fitq|dir> --ctx auto"
if [ "$PRIMARY_BIN" = "vx" ]; then
  echo "  vx pull --list"
else
  echo "  $PRIMARY_BIN pull --list"
fi
