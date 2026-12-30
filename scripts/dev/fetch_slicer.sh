#!/usr/bin/env bash
# Download the current stable 3D Slicer for Linux from download.slicer.org and unpack it.
# Usage: scripts/dev/fetch_slicer.sh [install-dir]   (default: ~/opt)
# Prints the path of the Slicer executable. The binary is never placed in the repository.
set -euo pipefail
DEST="${1:-$HOME/opt}"
URL="https://download.slicer.org/download?os=linux&stability=release"
mkdir -p "$DEST"
existing="$(find "$DEST" -maxdepth 2 -type f -name Slicer -path '*Slicer-*' 2>/dev/null | sort | tail -1 || true)"
if [[ -n "$existing" ]]; then
  echo "$existing"
  exit 0
fi
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
echo "downloading stable 3D Slicer for Linux from download.slicer.org" >&2
curl -fL --retry 3 -o "$tmp/slicer.tar.gz" "$URL"
sha256sum "$tmp/slicer.tar.gz" | tee "$DEST/slicer-download.sha256" >&2
tar -xzf "$tmp/slicer.tar.gz" -C "$DEST"
bin="$(find "$DEST" -maxdepth 2 -type f -name Slicer -path '*Slicer-*' | sort | tail -1)"
if [[ -z "$bin" ]]; then
  echo "error: Slicer executable not found after unpacking" >&2
  exit 1
fi
echo "$bin"
