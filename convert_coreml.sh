#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -d ".venv_coreml" ]; then
  echo "[AutoLUT] Creating .venv_coreml for optional native CoreML (.mlpackage) export..."
  python3 -m venv .venv_coreml
  .venv_coreml/bin/pip install --upgrade pip >/dev/null
  .venv_coreml/bin/pip install -r requirements_coreml_optional.txt
fi
echo "[AutoLUT] Converting v4_small -> models/autolut_v4_small_fp16.mlpackage..."
.venv_coreml/bin/python3 export_coreml_mac.py --checkpoint models/autolut_v4_small_best.pt --out models/autolut_v4_small_fp16.mlpackage
echo "[AutoLUT] Converting v4_base -> models/autolut_v4_base_fp16.mlpackage..."
.venv_coreml/bin/python3 export_coreml_mac.py --checkpoint models/autolut_v4_base_best.pt --out models/autolut_v4_base_fp16.mlpackage
echo "[AutoLUT] Done! Run with: bash run_mac.sh --coreml-small models/autolut_v4_small_fp16.mlpackage --coreml-base models/autolut_v4_base_fp16.mlpackage test_samples/"
