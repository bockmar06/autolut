#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -d ".venv_mac" ]; then
  echo "[AutoLUT] Creating .venv_mac and installing lightweight ONNX Runtime deps..."
  python3 -m venv .venv_mac
  .venv_mac/bin/pip install --upgrade pip >/dev/null
  .venv_mac/bin/pip install -r requirements_mac.txt
fi
exec .venv_mac/bin/python3 run_autolut_mac.py "$@"
