#!/usr/bin/env bash
# Build docs/paper/paper.pdf from docs/paper/paper.md (pandoc + tectonic; no TeX Live needed).
# Usage: bash docs/paper/build.sh [out.pdf]
# One-time setup: install the tectonic binary into ~/.local/bin (see README, "Building the paper").
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH"
OUT="${1:-paper.pdf}"
command -v tectonic >/dev/null || { echo "tectonic not found in PATH (~/.local/bin)"; exit 1; }
pandoc paper.md -o "$OUT" \
  --from markdown+smart \
  --pdf-engine=tectonic \
  --number-sections \
  --resource-path=.:../..:../../analysis/out \
  --lua-filter=pdf-filter.lua \
  --include-in-header=pdf-header.tex \
  -V documentclass=article -V fontsize=11pt -V geometry:margin=1in -V papersize=letter \
  -V colorlinks=true -V linkcolor=NavyBlue -V citecolor=NavyBlue -V urlcolor=NavyBlue \
  -V linestretch=1.05
echo "wrote $(pwd)/$OUT"
