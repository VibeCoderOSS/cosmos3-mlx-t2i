#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

MODEL_ID="${MODEL_ID:-nvidia/Cosmos3-Super-Text2Image}"
CACHE_DIR="${CACHE_DIR:-models/hf-cache}"
OUTPUT_DIR="${OUTPUT_DIR:-models/cosmos3-super-q8}"
GROUP_SIZE="${GROUP_SIZE:-64}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
FORCE="${FORCE:-0}"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "error: this setup is intended for macOS Apple Silicon." >&2
  exit 1
fi

if [[ "$(uname -m)" != "arm64" ]]; then
  echo "error: this setup requires Apple Silicon (arm64)." >&2
  exit 1
fi

MEM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
MIN_BYTES=$((128 * 1024 * 1024 * 1024))
if [[ "$MEM_BYTES" -lt "$MIN_BYTES" ]]; then
  echo "warning: detected less than 128 GB unified memory; Cosmos3 Super may not fit." >&2
fi

if ! command -v npm >/dev/null 2>&1; then
  echo "error: npm is required. Install Node.js first." >&2
  exit 1
fi

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "error: $PYTHON_BIN is required." >&2
  exit 1
fi

echo "Installing Electron dependencies..."
npm install

echo "Creating Python environment..."
"$PYTHON_BIN" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r backend/requirements.txt

mkdir -p "$CACHE_DIR" "$(dirname "$OUTPUT_DIR")" outputs

if [[ -f "$OUTPUT_DIR/mlx_manifest.json" && "$FORCE" != "1" ]]; then
  echo "Converted Q8 model already exists at $OUTPUT_DIR."
  echo "Set FORCE=1 to reconvert."
else
  echo "Downloading and converting $MODEL_ID to Q8..."
  PYTHONPATH=backend .venv/bin/python -m cosmos_mlx convert \
    --model-id "$MODEL_ID" \
    --output "$OUTPUT_DIR" \
    --cache-dir "$CACHE_DIR" \
    --group-size "$GROUP_SIZE" \
    --include-vae
fi

echo "Checking MLX runtime..."
PYTHONPATH=backend .venv/bin/python -m cosmos_mlx status

echo "Ready. Start the UI with: npm run dev"
