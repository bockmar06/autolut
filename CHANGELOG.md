# Changelog

## v4.0.0 — 2026-12-22
- Initial public release of **AutoLUT v4**, an open machine-learning model for automatic, neutral Color Correction (`1D + 3D` `65³` `.cube` LUT prediction from a `1000 px` preview).
- Released **Dual-Scale Ensemble** checkpoints (`Base` + `Small`) as FP16 ONNX, FP32 ONNX, and PyTorch `.pt` weights via GitHub Releases.
- Added RGBA transparency-aware statistics and **Dual-Pass** foreground/background layer grading (`--dual-pass --mask`).
- Added Apple Silicon ONNX Runtime (`run_autolut_mac.py`) and optional CoreML conversion (`export_coreml_mac.py`).
- Published technical whitepaper (`WHITEPAPER.md`), Mac quick-start guide (`KURZANLEITUNG_MAC.md`), and **Apache License 2.0 + Section 4(d) Prominent UI Attribution** (`LICENSE`, `NOTICE`: `AI Color Correction by Mario Bock`).
