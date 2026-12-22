#!/usr/bin/env bash
set -euo pipefail

# Downloads AutoLUT v4 model weights from GitHub Releases.
# Usage:
#   ./download_models.sh         # FP16 ONNX (default, ~230 MB total: Base + Small)
#   ./download_models.sh --all   # FP16 + FP32 ONNX + PyTorch checkpoints (~1.15 GB total)

BASE_URL="https://github.com/bockmar06/autolut/releases/download/v4.0.0"
MODELS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/models"
mkdir -p "$MODELS_DIR"

FILES=(
  "autolut_v4_base_fp16.onnx"
  "autolut_v4_small_fp16.onnx"
)

if [[ "${1:-}" == "--all" ]]; then
  FILES+=(
    "autolut_v4_base_fp32.onnx"
    "autolut_v4_small_fp32.onnx"
    "autolut_v4_base_best.pt"
    "autolut_v4_small_best.pt"
  )
fi

echo "Downloading SHA256SUMS.txt..."
curl -fL --retry 3 -o "$MODELS_DIR/SHA256SUMS.txt" "$BASE_URL/SHA256SUMS.txt"

for f in "${FILES[@]}"; do
  echo "Downloading $f ..."
  curl -fL --retry 3 -o "$MODELS_DIR/$f" "$BASE_URL/$f"
  expected="$(grep "  ${f}\$" "$MODELS_DIR/SHA256SUMS.txt" | awk '{print $1}')"
  if [[ -n "$expected" ]]; then
    actual="$(shasum -a 256 "$MODELS_DIR/$f" | awk '{print $1}')"
    if [[ "$actual" != "$expected" ]]; then
      echo "ERROR: SHA-256 mismatch for $f (expected $expected, got $actual)" >&2
      exit 1
    fi
    echo "  OK ($actual)"
  fi
done

echo "Done! Models ready in: $MODELS_DIR"
