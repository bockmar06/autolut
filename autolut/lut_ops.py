"""Canonical 1D & 3D LUT operations, Adobe .cube I/O, and regularization.

Canonical tensor layout:
  - PyTorch 3D LUT: (B, 3, N, N, N) where dim2=B(D), dim3=G(H), dim4=R(W)
  - NumPy   3D LUT: (N, N, N, 3)    indexed as lut[b_idx, g_idx, r_idx, ch]
    (matches Adobe .cube R-fastest iteration order natively!)
  - PyTorch 1D LUT: (B, 3, L)       in [0, 1]
  - NumPy   1D LUT: (3, L)          in [0, 1]
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Identity LUT constructors
# ---------------------------------------------------------------------------


def identity_lut_1d_np(size: int = 256, dtype=np.float32) -> np.ndarray:
    lin = np.linspace(0.0, 1.0, size, dtype=dtype)
    return np.stack([lin, lin, lin], axis=0)  # (3, L)


def identity_lut_3d_np(size: int = 33, dtype=np.float32) -> np.ndarray:
    """Return identity 3D LUT of shape (N, N, N, 3) with [b, g, r, ch] indexing."""
    axis = np.linspace(0.0, 1.0, size, dtype=dtype)
    b, g, r = np.meshgrid(axis, axis, axis, indexing="ij")
    return np.stack([r, g, b], axis=-1)


def upsample_lut_17_to_33_np(lut17: np.ndarray) -> np.ndarray:
    """Exact midpoint trilinear upsampling (17, 17, 17, 3) -> (33, 33, 33, 3) in <0.5ms."""
    out = np.empty((33, 33, 33, 3), dtype=np.float32)
    out[0::2, 0::2, 0::2] = lut17
    out[0::2, 0::2, 1::2] = 0.5 * (out[0::2, 0::2, 0:-1:2] + out[0::2, 0::2, 2::2])
    out[0::2, 1::2, :] = 0.5 * (out[0::2, 0:-1:2, :] + out[0::2, 2::2, :])
    out[1::2, :, :] = 0.5 * (out[0:-1:2, :, :] + out[2::2, :, :])
    return out


def identity_lut_3d_torch(
    size: int = 33,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return identity 3D LUT of shape (1, 3, N, N, N) with (B=D, G=H, R=W)."""
    axis = torch.linspace(0.0, 1.0, size, device=device, dtype=dtype)
    b, g, r = torch.meshgrid(axis, axis, axis, indexing="ij")
    lut = torch.stack([r, g, b], dim=0).unsqueeze(0)  # (1, 3, D=B, H=G, W=R)
    return lut


def lut_3d_torch_to_np(lut: torch.Tensor) -> np.ndarray:
    """Convert single PyTorch 3D LUT (3, N, N, N) or (1, 3, N, N, N) -> (N, N, N, 3)."""
    if lut.ndim == 5:
        lut = lut[0]
    return lut.detach().float().cpu().permute(1, 2, 3, 0).contiguous().numpy()


def lut_3d_np_to_torch(
    lut: np.ndarray, device: torch.device | str = "cpu"
) -> torch.Tensor:
    """Convert NumPy 3D LUT (N, N, N, 3) -> PyTorch (1, 3, N, N, N)."""
    t = torch.from_numpy(np.asarray(lut, dtype=np.float32)).to(device)
    return t.permute(3, 0, 1, 2).unsqueeze(0).contiguous()


# ---------------------------------------------------------------------------
# Fast vectorized NumPy LUT application
# ---------------------------------------------------------------------------


def apply_lut_1d_np(img: np.ndarray, lut_1d: np.ndarray) -> np.ndarray:
    """Apply per-channel 1D LUT (3, L) to RGB image (..., 3) in [0, 1]."""
    x = np.clip(np.asarray(img, dtype=np.float64), 0.0, 1.0)
    lut = np.asarray(lut_1d, dtype=np.float64)
    L = lut.shape[1]
    out = np.empty_like(x)
    pos = x * (L - 1)
    idx0 = np.clip(np.floor(pos).astype(np.int64), 0, L - 2)
    frac = pos - idx0
    for c in range(3):
        v0 = lut[c, idx0[..., c]]
        v1 = lut[c, idx0[..., c] + 1]
        out[..., c] = v0 + frac[..., c] * (v1 - v0)
    return np.clip(out, 0.0, 1.0)


def apply_lut_3d_np(img: np.ndarray, lut_3d: np.ndarray) -> np.ndarray:
    """Vectorized trilinear 3D LUT lookup on RGB image (..., 3) in [0, 1].

    `lut_3d` has canonical shape (N, N, N, 3) indexed [b, g, r, ch].
    """
    orig_shape = img.shape
    x = np.clip(np.asarray(img, dtype=np.float64), 0.0, 1.0).reshape(-1, 3)
    lut = np.asarray(lut_3d, dtype=np.float64)
    N = lut.shape[0]
    scale = N - 1

    r = x[:, 0] * scale
    g = x[:, 1] * scale
    b = x[:, 2] * scale

    r0 = np.clip(np.floor(r).astype(np.int64), 0, N - 2)
    g0 = np.clip(np.floor(g).astype(np.int64), 0, N - 2)
    b0 = np.clip(np.floor(b).astype(np.int64), 0, N - 2)

    dr = (r - r0)[:, None]
    dg = (g - g0)[:, None]
    db = (b - b0)[:, None]

    # Interpolate along R
    c00 = lut[b0, g0, r0] * (1.0 - dr) + lut[b0, g0, r0 + 1] * dr
    c01 = lut[b0, g0 + 1, r0] * (1.0 - dr) + lut[b0, g0 + 1, r0 + 1] * dr
    c10 = lut[b0 + 1, g0, r0] * (1.0 - dr) + lut[b0 + 1, g0, r0 + 1] * dr
    c11 = lut[b0 + 1, g0 + 1, r0] * (1.0 - dr) + lut[b0 + 1, g0 + 1, r0 + 1] * dr

    # Interpolate along G
    c0 = c00 * (1.0 - dg) + c01 * dg
    c1 = c10 * (1.0 - dg) + c11 * dg

    # Interpolate along B
    out = c0 * (1.0 - db) + c1 * db
    return out.reshape(orig_shape).astype(np.float32)


# ---------------------------------------------------------------------------
# Differentiable PyTorch LUT application (ONNX & CoreML friendly)
# ---------------------------------------------------------------------------


def apply_lut_1d_torch(img: torch.Tensor, lut_1d: torch.Tensor) -> torch.Tensor:
    """Differentiable per-channel 1D LUT lookup using explicit gather+lerp.

    Args:
        img:    (B, 3, H, W) in [0, 1]
        lut_1d: (B, 3, L)    in [0, 1]
    Returns:
        (B, 3, H, W)
    """
    B, C, H, W = img.shape
    L = lut_1d.shape[-1]
    x = img.clamp(0.0, 1.0) * (L - 1)
    idx0 = torch.floor(x).long().clamp(0, L - 2)
    frac = x - idx0.to(x.dtype)
    idx0_flat = idx0.view(B, C, H * W)
    v0 = torch.gather(lut_1d, 2, idx0_flat)
    v1 = torch.gather(lut_1d, 2, idx0_flat + 1)
    out = v0 + frac.view(B, C, H * W) * (v1 - v0)
    return out.view(B, C, H, W)


def apply_lut_3d_torch(img: torch.Tensor, lut_3d: torch.Tensor) -> torch.Tensor:
    """Differentiable trilinear 3D LUT lookup via F.grid_sample.

    Canonical `lut_3d` layout: (B, 3, D=B, H=G, W=R).
    `grid_sample` expects grid coordinates (x=W=R, y=H=G, z=D=B) in [-1, 1].
    """
    # Force float32 for precision during BF16 AMP training
    orig_dtype = img.dtype
    x = img.float().clamp(0.0, 1.0)
    lut = lut_3d.float()
    grid = (x.permute(0, 2, 3, 1) * 2.0 - 1.0).unsqueeze(1)  # (B, 1, H, W, 3) as (R,G,B)
    out = F.grid_sample(
        lut,
        grid,
        mode="bilinear",  # trilinear for 5D input
        padding_mode="border",
        align_corners=True,
    )  # (B, 3, 1, H, W)
    return out.squeeze(2).to(orig_dtype)


def apply_lut_3d_gather_torch(img: torch.Tensor, lut_3d: torch.Tensor) -> torch.Tensor:
    """Pure gather+trilinear 3D LUT lookup (no 5D grid_sample, useful for ONNX/CoreML)."""
    B, _, H, W = img.shape
    N = lut_3d.shape[-1]
    scale = N - 1
    x = img.clamp(0.0, 1.0) * scale
    r = x[:, 0]
    g = x[:, 1]
    b = x[:, 2]

    r0 = torch.floor(r).long().clamp(0, N - 2)
    g0 = torch.floor(g).long().clamp(0, N - 2)
    b0 = torch.floor(b).long().clamp(0, N - 2)

    dr = (r - r0.to(r.dtype)).unsqueeze(1)
    dg = (g - g0.to(g.dtype)).unsqueeze(1)
    db = (b - b0.to(b.dtype)).unsqueeze(1)

    lut_flat = lut_3d.view(B, 3, N * N * N)
    N2 = N * N

    def _sample(bi: torch.Tensor, gi: torch.Tensor, ri: torch.Tensor) -> torch.Tensor:
        idx = (bi * N2 + gi * N + ri).view(B, 1, H * W).expand(B, 3, H * W)
        return torch.gather(lut_flat, 2, idx).view(B, 3, H, W)

    c000 = _sample(b0, g0, r0)
    c001 = _sample(b0, g0, r0 + 1)
    c010 = _sample(b0, g0 + 1, r0)
    c011 = _sample(b0, g0 + 1, r0 + 1)
    c100 = _sample(b0 + 1, g0, r0)
    c101 = _sample(b0 + 1, g0, r0 + 1)
    c110 = _sample(b0 + 1, g0 + 1, r0)
    c111 = _sample(b0 + 1, g0 + 1, r0 + 1)

    c00 = c000 + (c001 - c000) * dr
    c01 = c010 + (c011 - c010) * dr
    c10 = c100 + (c101 - c100) * dr
    c11 = c110 + (c111 - c110) * dr

    c0 = c00 + (c01 - c00) * dg
    c1 = c10 + (c11 - c10) * dg
    return c0 + (c1 - c0) * db


def compose_1d_3d_to_lut3d_torch(
    lut_1d: torch.Tensor, lut_3d: torch.Tensor, out_size: int = 33
) -> torch.Tensor:
    """Compose (lut_1d -> lut_3d) into a single unified 3D LUT of shape (B, 3, out, out, out)."""
    B = lut_1d.shape[0]
    id_grid = identity_lut_3d_torch(out_size, device=lut_1d.device, dtype=torch.float32)
    # Reshape grid as pseudo-image (B, 3, out_size*out_size, out_size)
    grid_img = id_grid.expand(B, -1, -1, -1, -1).reshape(B, 3, out_size * out_size, out_size)
    stage1 = apply_lut_1d_torch(grid_img, lut_1d.float())
    stage2 = apply_lut_3d_torch(stage1, lut_3d.float())
    return stage2.view(B, 3, out_size, out_size, out_size)


def compose_1d_3d_to_lut3d_np(
    lut_1d: np.ndarray, lut_3d: np.ndarray, out_size: int = 65
) -> np.ndarray:
    """Compose NumPy (lut_1d (3,L), lut_3d (N,N,N,3)) -> unified (out, out, out, 3)."""
    id_grid = identity_lut_3d_np(out_size, dtype=np.float64)
    stage1 = apply_lut_1d_np(id_grid, lut_1d)
    stage2 = apply_lut_3d_np(stage1, lut_3d)
    return np.clip(stage2, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Adobe .cube I/O (official specification, R varies fastest)
# ---------------------------------------------------------------------------


def write_cube_file(
    path: str | Path,
    lut_np: np.ndarray,
    title: str = "AutoLUT",
) -> None:
    """Write canonical NumPy 3D LUT (N, N, N, 3) [b,g,r,ch] to Adobe .cube format."""
    lut = np.clip(np.asarray(lut_np, dtype=np.float32), 0.0, 1.0)
    if lut.ndim != 4 or lut.shape[3] != 3 or lut.shape[0] != lut.shape[1] or lut.shape[0] != lut.shape[2]:
        raise ValueError(f"Expected cubic LUT (N, N, N, 3), got {lut.shape}")
    N = lut.shape[0]
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    flat = lut.reshape(-1, 3)
    lines = [
        f'TITLE "{title}"',
        f"LUT_3D_SIZE {N}",
        "DOMAIN_MIN 0.0 0.0 0.0",
        "DOMAIN_MAX 1.0 1.0 1.0",
    ]
    with open(p, "w", encoding="ascii", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
        np.savetxt(f, flat, fmt="%.6f %.6f %.6f")


def read_cube_file(path: str | Path) -> Tuple[np.ndarray, Dict[str, str]]:
    """Read Adobe .cube file into canonical NumPy array (N, N, N, 3) [b,g,r,ch]."""
    meta: Dict[str, str] = {}
    size = None
    values = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            upper = line.upper()
            if upper.startswith("TITLE"):
                meta["title"] = line.split(None, 1)[1].strip('"')
            elif upper.startswith("LUT_3D_SIZE"):
                size = int(line.split()[1])
            elif upper.startswith("DOMAIN_MIN") or upper.startswith("DOMAIN_MAX"):
                key = line.split()[0].lower()
                meta[key] = line.split(None, 1)[1]
            elif upper.startswith("LUT_1D_SIZE") or upper.startswith("LUT_3D_INPUT_RANGE"):
                meta[line.split()[0].lower()] = line.split(None, 1)[1]
            else:
                parts = line.split()
                if len(parts) == 3:
                    values.append((float(parts[0]), float(parts[1]), float(parts[2])))
    if size is None:
        raise ValueError(f"Missing LUT_3D_SIZE in {path}")
    arr = np.asarray(values, dtype=np.float32)
    expected = size ** 3
    if arr.shape != (expected, 3):
        raise ValueError(f"Expected {expected} RGB entries in {path}, got {arr.shape}")
    return arr.reshape(size, size, size, 3), meta


# ---------------------------------------------------------------------------
# Diagnostics: Injectivity, Jacobian Determinants & Regularization Losses
# ---------------------------------------------------------------------------


def check_lut_injectivity_and_jacobian(
    lut_np: np.ndarray,
    collision_tol: float = 1e-6,
) -> Dict[str, float]:
    """Check vertex collisions and 3x3 finite-difference Jacobian determinants."""
    lut = np.asarray(lut_np, dtype=np.float64)
    N = lut.shape[0]
    flat = lut.reshape(-1, 3)

    # Quantize to collision_tol grid to detect duplicate output colors fast
    q = np.round(flat / collision_tol).astype(np.int64)
    _, counts = np.unique(q, axis=0, return_counts=True)
    num_collisions = int(np.sum(counts > 1))
    max_mult = int(counts.max())

    # Finite-difference Jacobian on (N-1)^3 cells: columns are (d/dr, d/dg, d/db)
    step = 1.0 / (N - 1)
    d_r = (lut[:-1, :-1, 1:] - lut[:-1, :-1, :-1]) / step
    d_g = (lut[:-1, 1:, :-1] - lut[:-1, :-1, :-1]) / step
    d_b = (lut[1:, :-1, :-1] - lut[:-1, :-1, :-1]) / step

    # det([d_r, d_g, d_b]) = d_r . (d_g x d_b)
    det = np.sum(d_r * np.cross(d_g, d_b, axis=-1), axis=-1)
    # Also check strict primary-axis diagonal positivity (dR/dr, dG/dg, dB/db)
    diag_min = float(min(d_r[..., 0].min(), d_g[..., 1].min(), d_b[..., 2].min()))
    return {
        "n_vertices": int(flat.shape[0]),
        "num_collisions": num_collisions,
        "max_multiplicity": max_mult,
        "det_min": float(det.min()),
        "det_p01": float(np.percentile(det, 1.0)),
        "det_mean": float(det.mean()),
        "det_max": float(det.max()),
        "neg_det_frac": float(np.mean(det <= 0.0)),
        "diag_min": diag_min,
    }


def compute_lut_smoothness_and_monotonicity(
    lut_3d: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute differentiable 3D smoothness (TV + 2nd-order Laplacian) & monotonicity loss.

    Args:
        lut_3d: (B, 3, N, N, N) with (B=D, G=H, R=W)
    Returns:
        (loss_smooth, loss_mono) scalar tensors
    """
    lut = lut_3d.float()
    # 1st-order differences (total variation)
    db = lut[:, :, 1:, :, :] - lut[:, :, :-1, :, :]
    dg = lut[:, :, :, 1:, :] - lut[:, :, :, :-1, :]
    dr = lut[:, :, :, :, 1:] - lut[:, :, :, :, :-1]

    tv = (db.pow(2).mean() + dg.pow(2).mean() + dr.pow(2).mean()) / 3.0

    # 2nd-order smoothness (penalizes curvature spikes / banding)
    d2b = db[:, :, 1:, :, :] - db[:, :, :-1, :, :]
    d2g = dg[:, :, :, 1:, :] - dg[:, :, :, :-1, :]
    d2r = dr[:, :, :, :, 1:] - dr[:, :, :, :, :-1]
    lap = (d2b.pow(2).mean() + d2g.pow(2).mean() + d2r.pow(2).mean()) / 3.0

    loss_smooth = 0.25 * tv + 1.0 * lap

    # Monotonicity along matching color axes (channel 0=R wrt W, 1=G wrt H, 2=B wrt D)
    mono_r = F.relu(-dr[:, 0]).mean()
    mono_g = F.relu(-dg[:, 1]).mean()
    mono_b = F.relu(-db[:, 2]).mean()
    loss_mono = mono_r + mono_g + mono_b

    return loss_smooth, loss_mono
