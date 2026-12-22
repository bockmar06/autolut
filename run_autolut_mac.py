"""AutoLUT v4 Apple Silicon Mac ARM Inference CLI (ONNX Runtime CoreML ANE+GPU / optional .mlpackage).

ZERO PyTorch dependency for default ONNX execution!
Modes:
  --mode ensemble (default): Dual-Scale v4 Base + Small blended in 3D-LUT space (best quality!)
  --mode fast              : v4 Small only (~51 MB FP16, ultra-fast & low-energy on ANE)
  --mode base              : v4 Base only (~179 MB FP16, strongest on hard backlit/bokeh/dual-pass)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Callable, List, Tuple

import numpy as np
import onnxruntime as ort

from autolut_mac_core import (
    apply_lut_3d_np,
    compose_1d_3d_to_lut3d_np,
    load_image_rgb_alpha,
    load_mask_f32,
    prepare_model_inputs,
    save_image_16bit,
    write_cube_file,
)

SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}


def _build_ort_runner(
    fp16_path: Path, fp32_path: Path, use_fp32: bool = False, cpu_only: bool = False
) -> Tuple[Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]], str, Path]:
    avail = ort.get_available_providers()
    candidates: List[Tuple[Path, list]] = []
    if not cpu_only and "CoreMLExecutionProvider" in avail:
        order = [fp32_path] if use_fp32 else [fp16_path, fp32_path]
        for mp in order:
            if mp.exists():
                candidates.append((mp, [("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"}), "CPUExecutionProvider"]))
                candidates.append((mp, ["CoreMLExecutionProvider", "CPUExecutionProvider"]))
    primary = fp32_path if use_fp32 else fp16_path
    if primary.exists():
        candidates.append((primary, ["CPUExecutionProvider"]))
    if fp32_path.exists() and fp32_path != primary:
        candidates.append((fp32_path, ["CPUExecutionProvider"]))

    last_err = None
    for mp, provs in candidates:
        try:
            so = ort.SessionOptions()
            so.log_severity_level = 3
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess = ort.InferenceSession(str(mp), sess_options=so, providers=provs)
            active = "+".join(sess.get_providers())
            def _run(rgba: np.ndarray, stats: np.ndarray, _s=sess) -> Tuple[np.ndarray, np.ndarray]:
                l1, l3 = _s.run(None, {"rgba_224": rgba, "stats_762": stats})
                return l1[0], np.transpose(l3[0], (1, 2, 3, 0)).copy()
            # Quick smoke warmup
            _run(np.full((1, 4, 224, 224), 0.5, dtype=np.float32), np.zeros((1, 762), dtype=np.float32))
            return _run, active, mp
        except Exception as exc:
            last_err = exc
            continue
    raise RuntimeError(f"Failed to load ONNX model ({fp16_path} / {fp32_path}): {last_err}")


def _build_coreml_runner(pkg_path: Path) -> Tuple[Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]], str, Path]:
    import coremltools as ct  # optional dependency

    mlm = ct.models.MLModel(str(pkg_path), compute_units=ct.ComputeUnit.ALL)
    def _run(rgba: np.ndarray, stats: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        out = mlm.predict({"rgba_224": rgba, "stats_762": stats})
        return np.asarray(out["lut_1d"][0], dtype=np.float32), np.transpose(np.asarray(out["lut_3d"][0], dtype=np.float32), (1, 2, 3, 0)).copy()
    _run(np.full((1, 4, 224, 224), 0.5, dtype=np.float32), np.zeros((1, 762), dtype=np.float32))
    return _run, "CoreML(.mlpackage,ALL)", pkg_path


class MacAutoLUTRunner:
    def __init__(
        self,
        models_dir: Path,
        mode: str = "ensemble",
        w_rgb: float = 0.50,
        w_alpha: float = 0.75,
        use_fp32: bool = False,
        cpu_only: bool = False,
        coreml_small: Path | None = None,
        coreml_base: Path | None = None,
    ) -> None:
        self.mode = mode
        self.w_rgb = float(w_rgb)
        self.w_alpha = float(w_alpha)
        self.run_base = None
        self.run_small = None
        self.info: List[str] = []

        if mode in ("ensemble", "base"):
            if coreml_base is not None:
                self.run_base, prov, used = _build_coreml_runner(coreml_base)
            else:
                self.run_base, prov, used = _build_ort_runner(
                    models_dir / "autolut_v4_base_fp16.onnx",
                    models_dir / "autolut_v4_base_fp32.onnx",
                    use_fp32=use_fp32, cpu_only=cpu_only,
                )
            self.info.append(f"Base: {used.name} [{prov}]")
        if mode in ("ensemble", "fast"):
            if coreml_small is not None:
                self.run_small, prov, used = _build_coreml_runner(coreml_small)
            else:
                self.run_small, prov, used = _build_ort_runner(
                    models_dir / "autolut_v4_small_fp16.onnx",
                    models_dir / "autolut_v4_small_fp32.onnx",
                    use_fp32=use_fp32, cpu_only=cpu_only,
                )
            self.info.append(f"Small: {used.name} [{prov}]")

    def predict_cube(
        self, rgb: np.ndarray, alpha: np.ndarray | None = None, out_size: int = 65
    ) -> np.ndarray:
        rgba_in, stats_in = prepare_model_inputs(rgb, alpha)
        if self.mode == "fast":
            assert self.run_small is not None
            l1, l3 = self.run_small(rgba_in, stats_in)
            return compose_1d_3d_to_lut3d_np(l1, l3, out_size=out_size)
        if self.mode == "base":
            assert self.run_base is not None
            l1, l3 = self.run_base(rgba_in, stats_in)
            return compose_1d_3d_to_lut3d_np(l1, l3, out_size=out_size)
        assert self.run_base is not None and self.run_small is not None
        b1, b3 = self.run_base(rgba_in, stats_in)
        s1, s3 = self.run_small(rgba_in, stats_in)
        bc = compose_1d_3d_to_lut3d_np(b1, b3, out_size=out_size)
        sc = compose_1d_3d_to_lut3d_np(s1, s3, out_size=out_size)
        has_partial_alpha = alpha is not None and float(np.min(alpha)) < 0.999
        w = self.w_alpha if has_partial_alpha else self.w_rgb
        return np.clip(w * bc + (1.0 - w) * sc, 0.0, 1.0).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="AutoLUT v4 Apple Silicon CLI")
    parser.add_argument("input", type=str, help="Image file or folder of images")
    parser.add_argument("--mode", choices=["ensemble", "fast", "base"], default="ensemble")
    parser.add_argument("--models-dir", type=str, default=str(Path(__file__).resolve().parent / "models"))
    parser.add_argument("--out-dir", type=str, default=str(Path(__file__).resolve().parent / "output"))
    parser.add_argument("--lut-size", type=int, default=65, choices=[33, 65])
    parser.add_argument("--w-rgb", type=float, default=0.50)
    parser.add_argument("--w-alpha", type=float, default=0.75)
    parser.add_argument("--dual-pass", action="store_true", help="FG(100/20) + BG(100/60) dual-pass using --mask")
    parser.add_argument("--mask", type=str, default=None, help="Foreground subject mask (grayscale PNG) for --dual-pass")
    parser.add_argument("--bg-weight", type=float, default=0.20, help="BG context weight in Pass 1 (FG=1.0)")
    parser.add_argument("--fg-weight", type=float, default=0.60, help="FG harmonizer weight in Pass 2 (BG=1.0)")
    parser.add_argument("--fp32", action="store_true", help="Force FP32 ONNX model")
    parser.add_argument("--cpu-only", action="store_true", help="Force CPUExecutionProvider")
    parser.add_argument("--cube-only", action="store_true", help="Only write .cube files, skip 16-bit PNG output")
    parser.add_argument("--coreml-small", type=str, default=None)
    parser.add_argument("--coreml-base", type=str, default=None)
    args = parser.parse_args()

    in_path = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if in_path.is_dir():
        files = sorted(
            p for p in in_path.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS and not p.stem.lower().endswith("_mask")
        )
    elif in_path.is_file():
        files = [in_path]
    else:
        raise FileNotFoundError(f"Input path does not exist: {in_path}")

    if not files:
        raise SystemExit(f"No supported images found in: {in_path}")
    if args.dual_pass and (len(files) != 1 or not args.mask):
        raise SystemExit("--dual-pass requires a single input image and --mask path/to/mask.png")

    runner = MacAutoLUTRunner(
        models_dir=Path(args.models_dir),
        mode=args.mode,
        w_rgb=args.w_rgb,
        w_alpha=args.w_alpha,
        use_fp32=args.fp32,
        cpu_only=args.cpu_only,
        coreml_small=Path(args.coreml_small) if args.coreml_small else None,
        coreml_base=Path(args.coreml_base) if args.coreml_base else None,
    )
    print(f"=== AutoLUT v4 Mac | mode={args.mode} | w_rgb={args.w_rgb:.2f} w_alpha={args.w_alpha:.2f} | lut={args.lut_size}^3 ===")
    for line in runner.info:
        print(f"  {line}")

    for img_p in files:
        rgb, alpha, had_rgba_ch = load_image_rgb_alpha(img_p)
        h, w = rgb.shape[:2]
        if args.dual_pass:
            fg_m = load_mask_f32(args.mask, (h, w))
            a_fg = np.clip(fg_m + args.bg_weight * (1.0 - fg_m), 0.0, 1.0).astype(np.float32)
            a_bg = np.clip((1.0 - fg_m) + args.fg_weight * fg_m, 0.0, 1.0).astype(np.float32)
            t0 = time.perf_counter()
            cube_fg = runner.predict_cube(rgb, alpha=a_fg, out_size=args.lut_size)
            cube_bg = runner.predict_cube(rgb, alpha=a_bg, out_size=args.lut_size)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            fg_cube_p = out_dir / f"{img_p.stem}_fg_{args.lut_size}.cube"
            bg_cube_p = out_dir / f"{img_p.stem}_bg_{args.lut_size}.cube"
            write_cube_file(fg_cube_p, cube_fg, title=f"AutoLUT v4 FG {img_p.stem}")
            write_cube_file(bg_cube_p, cube_bg, title=f"AutoLUT v4 BG {img_p.stem}")
            if not args.cube_only:
                p_fg = apply_lut_3d_np(rgb, cube_fg)
                p_bg = apply_lut_3d_np(rgb, cube_bg)
                rec = np.clip(fg_m[..., None] * p_fg + (1.0 - fg_m[..., None]) * p_bg, 0.0, 1.0)
                out_png = out_dir / f"{img_p.stem}_dualpass.png"
                save_image_16bit(out_png, rec)
                print(f"[DUAL-PASS] {img_p.name} ({w}x{h}) -> {fg_cube_p.name}, {bg_cube_p.name}, {out_png.name} ({dt_ms:.1f} ms)")
            else:
                print(f"[DUAL-PASS] {img_p.name} ({w}x{h}) -> {fg_cube_p.name}, {bg_cube_p.name} ({dt_ms:.1f} ms)")
        else:
            t0 = time.perf_counter()
            cube = runner.predict_cube(rgb, alpha=alpha, out_size=args.lut_size)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            cube_p = out_dir / f"{img_p.stem}_{args.lut_size}.cube"
            write_cube_file(cube_p, cube, title=f"AutoLUT v4 {img_p.stem}")
            tag = "RGBA" if alpha is not None else "RGB"
            if not args.cube_only:
                corr = apply_lut_3d_np(rgb, cube)
                out_png = out_dir / f"{img_p.stem}_fixed.png"
                # Preserve exact original alpha channel on RGBA inputs (even if alpha==1.0 everywhere)
                save_alpha = alpha if alpha is not None else (np.ones((h, w), dtype=np.float32) if had_rgba_ch else None)
                save_image_16bit(out_png, corr, alpha_f32=save_alpha)
                print(f"[{tag}] {img_p.name} ({w}x{h}) -> {cube_p.name}, {out_png.name} ({dt_ms:.1f} ms)")
            else:
                print(f"[{tag}] {img_p.name} ({w}x{h}) -> {cube_p.name} ({dt_ms:.1f} ms)")


if __name__ == "__main__":
    main()
