#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
# Copyright (c) 2026 BSODsystem32
#
# Tokamak Linux x86_64 one-line installer
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/BSODsystem32/Tokamak/main/scripts/install.sh | bash
#
# Optional environment variables:
#   TKM_VERSION      Release tag (e.g. v14.4.0) or "latest" (default: latest)
#   TKM_INSTALL_DIR  Installation root (default: $HOME/.local/tokamak)
#   TKM_BIN_DIR      Symlink directory for binaries (default: $HOME/.local/bin)
#   TKM_SKIP_VERIFY  Set to 1 to skip SHA256SUMS.txt verification (default: 0)

set -euo pipefail

REPO="BSODsystem32/Tokamak"
ASSET="tkm-linux-x64.tar.gz"
TKM_VERSION="${TKM_VERSION:-latest}"
TKM_INSTALL_DIR="${TKM_INSTALL_DIR:-$HOME/.local/tokamak}"
TKM_BIN_DIR="${TKM_BIN_DIR:-$HOME/.local/bin}"
TKM_SKIP_VERIFY="${TKM_SKIP_VERIFY:-0}"

OS="$(uname -s)"
ARCH="$(uname -m)"
if [[ "$OS" != "Linux" ]]; then
    echo "[Error] This installer supports Linux only (detected: $OS)." >&2
    echo "        On Windows, use scripts/install.ps1." >&2
    exit 1
fi
if [[ "$ARCH" != "x86_64" && "$ARCH" != "amd64" ]]; then
    echo "[Error] Prebuilt Linux releases currently target x86_64 (detected: $ARCH)." >&2
    echo "        Build from source with: make -j" >&2
    exit 1
fi

if ! command -v curl >/dev/null 2>&1; then
    echo "[Error] 'curl' is required to download Tokamak releases." >&2
    exit 1
fi

if [[ "$TKM_VERSION" == "latest" ]]; then
    BASE_URL="https://github.com/${REPO}/releases/latest/download"
else
    BASE_URL="https://github.com/${REPO}/releases/download/${TKM_VERSION}"
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "[Tokamak] Downloading ${ASSET} (${TKM_VERSION})..."
curl -fsSL -o "${TMP_DIR}/${ASSET}" "${BASE_URL}/${ASSET}"

if [[ "$TKM_SKIP_VERIFY" != "1" ]]; then
    echo "[Tokamak] Verifying SHA256 checksum..."
    curl -fsSL -o "${TMP_DIR}/SHA256SUMS.txt" "${BASE_URL}/SHA256SUMS.txt"
    EXPECTED="$(awk -v f="$ASSET" '{ sub(/^\*/, "", $2); if ($2 == f) print $1 }' "${TMP_DIR}/SHA256SUMS.txt")"
    if [[ -z "$EXPECTED" ]]; then
        echo "[Error] Entry for ${ASSET} not found in SHA256SUMS.txt." >&2
        exit 1
    fi
    if command -v sha256sum >/dev/null 2>&1; then
        ACTUAL="$(sha256sum "${TMP_DIR}/${ASSET}" | awk '{ print $1 }')"
    elif command -v shasum >/dev/null 2>&1; then
        ACTUAL="$(shasum -a 256 "${TMP_DIR}/${ASSET}" | awk '{ print $1 }')"
    else
        echo "[Error] Neither sha256sum nor shasum found. Re-run with TKM_SKIP_VERIFY=1 to bypass." >&2
        exit 1
    fi
    if [[ "$ACTUAL" != "$EXPECTED" ]]; then
        echo "[Error] SHA256 mismatch for ${ASSET}!" >&2
        echo "        Expected: $EXPECTED" >&2
        echo "        Actual  : $ACTUAL" >&2
        exit 1
    fi
    echo "[Tokamak] SHA256 verified OK."
fi

RESOLVED_INSTALL_DIR="$TKM_INSTALL_DIR"
if command -v realpath >/dev/null 2>&1; then
    RESOLVED_INSTALL_DIR="$(realpath -m "$TKM_INSTALL_DIR" 2>/dev/null || echo "$TKM_INSTALL_DIR")"
elif command -v python3 >/dev/null 2>&1; then
    RESOLVED_INSTALL_DIR="$(python3 -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "$TKM_INSTALL_DIR" 2>/dev/null || echo "$TKM_INSTALL_DIR")"
fi
RESOLVED_HOME="$HOME"
if command -v realpath >/dev/null 2>&1; then
    RESOLVED_HOME="$(realpath -m "$HOME" 2>/dev/null || echo "$HOME")"
fi

case "${RESOLVED_INSTALL_DIR%/}" in
    ""|"/"|"$HOME"|"$RESOLVED_HOME"|"/usr"|"/usr/local"|"/opt"|"/home"|"/etc"|"/var"|"/root"|"/tmp")
        echo "[Error] Refusing to install into unsafe TKM_INSTALL_DIR: '${TKM_INSTALL_DIR}' (resolved: '${RESOLVED_INSTALL_DIR}')" >&2
        echo "        Use a dedicated subdirectory (e.g. \$HOME/.local/tokamak)." >&2
        exit 1
        ;;
esac
TKM_INSTALL_DIR="$RESOLVED_INSTALL_DIR"

echo "[Tokamak] Installing to ${TKM_INSTALL_DIR}..."
rm -rf "$TKM_INSTALL_DIR"
mkdir -p "$TKM_INSTALL_DIR" "$TKM_BIN_DIR"
tar -xzf "${TMP_DIR}/${ASSET}" -C "$TKM_INSTALL_DIR"

ln -sf "${TKM_INSTALL_DIR}/tkm" "${TKM_BIN_DIR}/tkm"
if [[ -f "${TKM_INSTALL_DIR}/tkm_serve" ]]; then
    ln -sf "${TKM_INSTALL_DIR}/tkm_serve" "${TKM_BIN_DIR}/tkm_serve"
fi

echo ""
echo "[Tokamak] Installed successfully!"
echo "  Install dir : ${TKM_INSTALL_DIR}"
echo "  Binaries    : ${TKM_BIN_DIR}/tkm, ${TKM_BIN_DIR}/tkm_serve"
if [[ ":${PATH}:" != *":${TKM_BIN_DIR}:"* ]]; then
    echo ""
    echo "  Add to PATH (bash/zsh):"
    echo "    export PATH=\"${TKM_BIN_DIR}:\$PATH\""
fi
echo ""
echo "  Next steps:"
echo "    tkm --version"
echo "    tkm doctor"
echo "    tkm studio"
