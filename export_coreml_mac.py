"""Convert AutoLUT best_model.pt -> Apple Silicon CoreML .mlpackage (FP16, ANE+GPU).

Run this script on macOS (Apple Silicon M1/M2/M3/M4) after installing:
    pip install torch coremltools numpy opencv-python-headless pyyaml

Example:
    python scripts/export_coreml_mac.py --checkpoint best_model.pt --out autolut_v1_fp16.mlpackage
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from autolut.model import COLOR_STATS_DIM, AutoSepLUTNet
from autolut.model_v2 import SemanticColorLUTNet
from autolut.model_v4 import AlphaSemanticColorLUTNet


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--out", type=str, default="autolut_fp16.mlpackage")
    parser.add_argument("--bench-iters", type=int, default=50)
    args = parser.parse_args()

    try:
        import coremltools as ct
    except ImportError as exc:
        raise SystemExit(
            "coremltools is required on macOS to export .mlpackage: pip install coremltools timm"
        ) from exc

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    arch = ckpt.get("arch", "v1")
    m_cfg = ckpt.get(
        "model_cfg",
        {
            "lut_1d_size": 256,
            "lut_3d_size": 33,
            "n_basis_17": 24 if arch == "v2" else 16,
            "n_basis_33": 12 if arch == "v2" else 8,
            "latent_dim": 512,
        },
    )
    if arch == "v4":
        model = AlphaSemanticColorLUTNet(
            backbone_name=m_cfg.get("backbone_name", "vit_base_patch14_dinov2.lvd142m"),
            pretrained=False,
            num_probes=int(m_cfg.get("num_probes", 24)),
            lut_1d_size=int(m_cfg["lut_1d_size"]),
            lut_3d_size=int(m_cfg["lut_3d_size"]),
            n_basis_17=int(m_cfg.get("n_basis_17", 32)),
            n_basis_33=int(m_cfg.get("n_basis_33", 16)),
            latent_dim=int(m_cfg.get("latent_dim", 640)),
            compact=bool(m_cfg.get("compact", False)),
        ).eval()
        enc = 224
        in_ch = 4
        in_name = "rgba_224"
    elif arch == "v2":
        model = SemanticColorLUTNet(
            backbone_name=m_cfg.get("backbone_name", "vit_small_patch14_dinov2.lvd142m"),
            pretrained=False,
            num_probes=int(m_cfg.get("num_probes", 16)),
            lut_1d_size=int(m_cfg["lut_1d_size"]),
            lut_3d_size=int(m_cfg["lut_3d_size"]),
            n_basis_17=int(m_cfg.get("n_basis_17", 24)),
            n_basis_33=int(m_cfg.get("n_basis_33", 12)),
            latent_dim=int(m_cfg["latent_dim"]),
        ).eval()
        enc = 224
        in_ch = 3
        in_name = "img_224"
    else:
        model = AutoSepLUTNet(
            lut_1d_size=int(m_cfg["lut_1d_size"]),
            lut_3d_size=int(m_cfg["lut_3d_size"]),
            n_basis_17=int(m_cfg["n_basis_17"]),
            n_basis_33=int(m_cfg["n_basis_33"]),
            latent_dim=int(m_cfg["latent_dim"]),
        ).eval()
        enc = 256
        in_ch = 3
        in_name = "img_256"
    model.load_state_dict(ckpt["state_dict"])

    d_img = torch.rand(1, in_ch, enc, enc, dtype=torch.float32)
    d_stats = torch.rand(1, COLOR_STATS_DIM, dtype=torch.float32)
    traced = torch.jit.trace(model, (d_img, d_stats))

    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.TensorType(name=in_name, shape=d_img.shape, dtype=np.float32),
            ct.TensorType(name="stats_762", shape=d_stats.shape, dtype=np.float32),
        ],
        outputs=[
            ct.TensorType(name="lut_1d"),
            ct.TensorType(name="lut_3d"),
        ],
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.ALL,  # Uses Apple Neural Engine + GPU + CPU seamlessly
        minimum_deployment_target=ct.target.macOS13,
    )
    mlmodel.short_description = (
        f"AutoLUT {arch}: Commercial-clean 1D(256)+3D(33^3) automatic color correction LUT generator"
    )
    mlmodel.author = "AutoLUT"
    bb_name = str(m_cfg.get("backbone_name", ""))
    bb_lic = ", Apache-2.0 DINOv2-Small)" if ("small" in bb_name.lower() or arch == "v2") else (", Apache-2.0 DINOv2-Base)" if arch == "v4" else ")")
    mlmodel.license = "Proprietary / User-defined (CC0 data" + bb_lic
    mlmodel.save(args.out)
    print(f"Saved CoreML package ({arch}): {args.out}")

    # Quick parity + Apple Silicon latency benchmark
    with torch.no_grad():
        pt_1d, pt_3d = model(d_img, d_stats)
    loaded = ct.models.MLModel(args.out, compute_units=ct.ComputeUnit.ALL)
    feeds = {in_name: d_img.numpy(), "stats_762": d_stats.numpy()}
    for _ in range(5):
        out = loaded.predict(feeds)
    lat = []
    for _ in range(args.bench_iters):
        t0 = time.perf_counter()
        out = loaded.predict(feeds)
        lat.append((time.perf_counter() - t0) * 1000.0)
    d1 = float(np.max(np.abs(out["lut_1d"] - pt_1d.numpy())))
    d3 = float(np.max(np.abs(out["lut_3d"] - pt_3d.numpy())))
    print(
        f"Parity max diff: lut_1d={d1:.5f}, lut_3d={d3:.5f} | "
        f"Latency: mean={np.mean(lat):.2f} ms, p95={np.percentile(lat, 95):.2f} ms"
    )


if __name__ == "__main__":
    main()
