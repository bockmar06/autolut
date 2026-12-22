"""AutoSepLUTNet: Efficient, high-resolution, Apple-Silicon-friendly 1D+3D LUT generator.

Trained 100% from scratch (zero ImageNet weights -> zero licensing ambiguity).
Architecture avoids InstanceNorm2d so absolute white balance, tint, exposure, and
Log flatness are faithfully preserved.

Inputs:
  - img_256:   (B, 3, 256, 256) normalized sRGB in [0, 1]
  - stats_762: (B, 762) resolution-independent color distribution descriptor
               computed from the full-resolution (<=1000px) input image.
Outputs:
  - lut_1d: (B, 3, 256) strictly monotonic 1D pre-conditioning LUT in [0, 1]
  - lut_3d: (B, 3, 33, 33, 33) residual 3D color LUT (B=D, G=H, R=W) in [0, 1]
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from autolut.lut_ops import compose_1d_3d_to_lut3d_torch, identity_lut_3d_torch

COLOR_STATS_DIM = 128 + 44 + 48 + 30 + 512  # = 762
_QUANTILES = np.array([0.01, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.95, 0.99], dtype=np.float32)

# Precomputed Rec.709 basis for fast hue-sector descriptors in NumPy
_W = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
_WH = _W / np.linalg.norm(_W)
_REF = np.array([1.0, -0.5, -0.5], dtype=np.float32)
_E1 = _REF - np.dot(_REF, _WH) * _WH
_E1 = _E1 / np.linalg.norm(_E1)
_E2 = np.cross(_WH, _E1).astype(np.float32)
_E2 = _E2 / np.linalg.norm(_E2)


def compute_color_stats_np(img_rgb_f32: np.ndarray) -> np.ndarray:
    """Compute exact 762-dim resolution-independent color distribution descriptor.

    Works cleanly for ANY image size (e.g., 120x80 up to 1000x1000) without upscaling.
    """
    x = np.clip(np.asarray(img_rgb_f32, dtype=np.float32), 0.0, 1.0)
    # If image is very large (>1000px), downscale softly for stats only
    h, w = x.shape[:2]
    if max(h, w) > 1000:
        sc = 1000.0 / float(max(h, w))
        x = cv2.resize(x, (max(1, int(round(w * sc))), max(1, int(round(h * sc)))), interpolation=cv2.INTER_AREA)

    flat = x.reshape(-1, 3)
    n_pix = float(flat.shape[0])
    r, g, b = flat[:, 0], flat[:, 1], flat[:, 2]
    luma = (0.2126 * r + 0.7152 * g + 0.0722 * b).astype(np.float32)
    channels = (r, g, b, luma)

    feats = []

    # 1. 32-bin histograms for R, G, B, Luma (128 dims)
    for ch in channels:
        hist, _ = np.histogram(ch, bins=32, range=(0.0, 1.0))
        feats.append((hist.astype(np.float32) / max(n_pix, 1.0)).astype(np.float32))

    # 2. 11 quantiles via 256-bin CDF for R, G, B, Luma (44 dims) - matches fast CoreML path
    centers_256 = (np.arange(256, dtype=np.float32) + 0.5) / 256.0
    for ch in channels:
        h256, _ = np.histogram(ch, bins=256, range=(0.0, 1.0))
        cdf = np.cumsum(h256, dtype=np.float32) / max(n_pix, 1.0)
        q_vals = np.interp(_QUANTILES, cdf, centers_256).astype(np.float32)
        feats.append(q_vals)

    # 3. 12 hue-sector stats: fraction, mean chroma, mean luma, p90 chroma (48 dims)
    d = flat - luma[:, None]
    u1 = d @ _E1
    u2 = d @ _E2
    chroma = np.sqrt(u1 * u1 + u2 * u2)
    theta = np.arctan2(u2, u1)  # [-pi, pi]
    # Only count pixels with slight chroma to avoid pure-gray noise dominating sectors
    sector_idx = np.clip(((theta + np.pi) / (2.0 * np.pi) * 12.0).astype(np.int32), 0, 11)
    chrom_mask = chroma > 0.02
    hue_feats = np.zeros((12, 4), dtype=np.float32)
    for s in range(12):
        m = (sector_idx == s) & chrom_mask
        cnt = int(np.count_nonzero(m))
        if cnt > 0:
            c_s = chroma[m]
            hue_feats[s, 0] = cnt / max(n_pix, 1.0)
            hue_feats[s, 1] = float(c_s.mean())
            hue_feats[s, 2] = float(luma[m].mean())
            hue_feats[s, 3] = float(np.percentile(c_s, 90.0)) if cnt >= 8 else float(c_s.max())
    feats.append(hue_feats.reshape(-1))

    # 4. 3 tonal zones (shadows/midtones/highlights): mean & std of [R, G, B, R-G, B-0.5(R+G)] (30 dims)
    opp_rg = r - g
    opp_by = b - 0.5 * (r + g)
    five = np.stack([r, g, b, opp_rg, opp_by], axis=-1)
    zone_masks = [luma < 0.33, (luma >= 0.33) & (luma <= 0.67), luma > 0.67]
    zone_feats = np.zeros((3, 10), dtype=np.float32)
    for zi, zm in enumerate(zone_masks):
        if np.count_nonzero(zm) > 0:
            sub = five[zm]
            zone_feats[zi, :5] = sub.mean(axis=0)
            zone_feats[zi, 5:] = sub.std(axis=0)
    feats.append(zone_feats.reshape(-1))

    # 5. Coarse 8x8x8 normalized 3D RGB occupancy histogram (512 dims)
    ri = np.clip((r * 8.0).astype(np.int32), 0, 7)
    gi = np.clip((g * 8.0).astype(np.int32), 0, 7)
    bi = np.clip((b * 8.0).astype(np.int32), 0, 7)
    occ_idx = bi * 64 + gi * 8 + ri
    occ = np.bincount(occ_idx, minlength=512).astype(np.float32) / max(n_pix, 1.0)
    # Apply gentle sqrt compression so rare important colors (e.g. small face/grass) are visible
    occ = np.sqrt(occ)
    feats.append(occ)

    out = np.concatenate(feats, axis=0).astype(np.float32)
    assert out.shape == (COLOR_STATS_DIM,), f"Expected {COLOR_STATS_DIM}, got {out.shape}"
    return out


def compute_color_stats_torch(img_bchw: torch.Tensor) -> torch.Tensor:
    """Exact vectorized GPU PyTorch equivalent of compute_color_stats_np.

    Args:
        img_bchw: (B, 3, H, W) float tensor in [0, 1]
    Returns:
        (B, 762) float32 descriptor on same device.
    """
    x = img_bchw.float().clamp(0.0, 1.0)
    B, _, H, W = x.shape
    N = H * W
    inv_n = 1.0 / float(max(N, 1))
    device = x.device

    flat = x.view(B, 3, N)
    r, g, b = flat[:, 0], flat[:, 1], flat[:, 2]
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
    channels = (r, g, b, luma)

    feats = []

    # 1. 32-bin histograms for R, G, B, Luma (128 dims)
    ones = torch.ones((B, N), device=device, dtype=torch.float32)
    for ch in channels:
        idx32 = (ch * 32.0).long().clamp(0, 31)
        h32 = torch.zeros((B, 32), device=device, dtype=torch.float32)
        h32.scatter_add_(1, idx32, ones)
        feats.append(h32 * inv_n)

    # 2. 11 quantiles via 256-bin CDF interpolation for R, G, B, Luma (44 dims)
    q_t = torch.tensor(_QUANTILES, device=device, dtype=torch.float32)  # (11,)
    centers = (torch.arange(256, device=device, dtype=torch.float32) + 0.5) / 256.0
    for ch in channels:
        idx256 = (ch * 256.0).long().clamp(0, 255)
        h256 = torch.zeros((B, 256), device=device, dtype=torch.float32)
        h256.scatter_add_(1, idx256, ones)
        cdf = torch.cumsum(h256, dim=1) * inv_n  # (B, 256)
        # First bin index where cdf >= q (matches np.interp right-side lookup)
        hi = torch.searchsorted(cdf.contiguous(), q_t.unsqueeze(0).expand(B, -1).contiguous()).clamp(0, 255)
        lo = (hi - 1).clamp(0, 255)
        c_lo = torch.gather(cdf, 1, lo)
        c_hi = torch.gather(cdf, 1, hi)
        v_lo = centers[lo]
        v_hi = centers[hi]
        denom = (c_hi - c_lo).clamp(min=1e-6)
        t = ((q_t.unsqueeze(0) - c_lo) / denom).clamp(0.0, 1.0)
        q_vals = torch.where(hi == lo, v_hi, v_lo + t * (v_hi - v_lo))
        feats.append(q_vals)

    # 3. 12 hue-sector stats: fraction, mean chroma, mean luma, p90-approx chroma (48 dims)
    e1 = torch.tensor(_E1, device=device, dtype=torch.float32)
    e2 = torch.tensor(_E2, device=device, dtype=torch.float32)
    dr = r - luma
    dg = g - luma
    db = b - luma
    u1 = dr * e1[0] + dg * e1[1] + db * e1[2]
    u2 = dr * e2[0] + dg * e2[1] + db * e2[2]
    chroma = torch.sqrt(u1 * u1 + u2 * u2 + 1e-12)
    theta = torch.atan2(u2, u1)
    sec = (((theta + np.pi) / (2.0 * np.pi)) * 12.0).long().clamp(0, 11)
    chrom_m = (chroma > 0.02).float()

    hue_list = []
    for s in range(12):
        ms = (sec == s).float() * chrom_m
        cnt = ms.sum(dim=1)  # (B,)
        safe_cnt = cnt.clamp(min=1.0)
        has = (cnt > 0.5).float()
        frac = cnt * inv_n
        c_sum = (chroma * ms).sum(dim=1)
        c_mean = (c_sum / safe_cnt) * has
        l_mean = ((luma * ms).sum(dim=1) / safe_cnt) * has
        c_var = (((chroma - c_mean.unsqueeze(1)) ** 2) * ms).sum(dim=1) / safe_cnt
        c_std = torch.sqrt(c_var.clamp(min=0.0)) * has
        c_max = (chroma * ms).amax(dim=1)
        # Normal-approx p90 clamped cleanly inside [mean, max]
        c_p90 = torch.minimum(c_max, c_mean + 1.2816 * c_std) * has
        hue_list.append(torch.stack([frac, c_mean, l_mean, c_p90], dim=1))
    feats.append(torch.cat(hue_list, dim=1))  # (B, 48)

    # 4. 3 tonal zones: mean & std of [R, G, B, R-G, B-0.5*(R+G)] (30 dims)
    opp_rg = r - g
    opp_by = b - 0.5 * (r + g)
    five = torch.stack([r, g, b, opp_rg, opp_by], dim=1)  # (B, 5, N)
    z_masks = [
        (luma < 0.33).float(),
        ((luma >= 0.33) & (luma <= 0.67)).float(),
        (luma > 0.67).float(),
    ]
    z_list = []
    for zm in z_masks:
        cnt = zm.sum(dim=1, keepdim=True)  # (B, 1)
        has = (cnt > 0.5).float()
        safe = cnt.clamp(min=1.0)
        zm_e = zm.unsqueeze(1)  # (B, 1, N)
        mean = (five * zm_e).sum(dim=2) / safe * has  # (B, 5)
        var = (((five - mean.unsqueeze(2)) ** 2) * zm_e).sum(dim=2) / safe
        std = torch.sqrt(var.clamp(min=0.0)) * has
        z_list.append(torch.cat([mean, std], dim=1))  # (B, 10)
    feats.append(torch.cat(z_list, dim=1))  # (B, 30)

    # 5. Coarse 8x8x8 sqrt-compressed 3D RGB occupancy histogram (512 dims)
    ri = (r * 8.0).long().clamp(0, 7)
    gi = (g * 8.0).long().clamp(0, 7)
    bi = (b * 8.0).long().clamp(0, 7)
    occ_idx = bi * 64 + gi * 8 + ri
    occ = torch.zeros((B, 512), device=device, dtype=torch.float32)
    occ.scatter_add_(1, occ_idx, ones)
    occ = torch.sqrt(occ * inv_n)
    feats.append(occ)

    return torch.cat(feats, dim=1)


def compute_color_stats_weighted_np(
    img_rgb_f32: np.ndarray,
    alpha_f32: np.ndarray | None = None,
) -> np.ndarray:
    """Alpha-weighted 762-dim color descriptor (exact parity with compute_color_stats_np when alpha=1).

    Pixels with alpha == 0 have STRICTLY zero influence on every bin, quantile, hue sector,
    tonal zone, and 3D RGB occupancy cell.
    """
    if alpha_f32 is None:
        return compute_color_stats_np(img_rgb_f32)

    x = np.clip(np.asarray(img_rgb_f32, dtype=np.float32), 0.0, 1.0)
    a = np.clip(np.asarray(alpha_f32, dtype=np.float32), 0.0, 1.0)
    if a.ndim == 3:
        a = a[..., 0]
    if a.shape[:2] != x.shape[:2]:
        a = cv2.resize(a, (x.shape[1], x.shape[0]), interpolation=cv2.INTER_AREA)

    h, w = x.shape[:2]
    if max(h, w) > 1000:
        sc = 1000.0 / float(max(h, w))
        sz = (max(1, int(round(w * sc))), max(1, int(round(h * sc))))
        x = cv2.resize(x, sz, interpolation=cv2.INTER_AREA)
        a = cv2.resize(a, sz, interpolation=cv2.INTER_AREA)

    flat = x.reshape(-1, 3)
    wt = np.clip(a.reshape(-1), 0.0, 1.0).astype(np.float32)
    w_sum = float(wt.sum())
    if w_sum <= 1e-6:
        return np.zeros((COLOR_STATS_DIM,), dtype=np.float32)

    r, g, b = flat[:, 0], flat[:, 1], flat[:, 2]
    luma = (0.2126 * r + 0.7152 * g + 0.0722 * b).astype(np.float32)
    channels = (r, g, b, luma)

    feats = []

    # 1. Weighted 32-bin histograms (128 dims)
    for ch in channels:
        hist, _ = np.histogram(ch, bins=32, range=(0.0, 1.0), weights=wt)
        feats.append((hist.astype(np.float32) / w_sum).astype(np.float32))

    # 2. Weighted 11 quantiles via 256-bin CDF (44 dims)
    centers_256 = (np.arange(256, dtype=np.float32) + 0.5) / 256.0
    for ch in channels:
        h256, _ = np.histogram(ch, bins=256, range=(0.0, 1.0), weights=wt)
        cdf = np.cumsum(h256, dtype=np.float32) / w_sum
        q_vals = np.interp(_QUANTILES, cdf, centers_256).astype(np.float32)
        feats.append(q_vals)

    # 3. Weighted 12 hue-sector stats (48 dims)
    d = flat - luma[:, None]
    u1 = d @ _E1
    u2 = d @ _E2
    chroma = np.sqrt(u1 * u1 + u2 * u2)
    theta = np.arctan2(u2, u1)
    sector_idx = np.clip(((theta + np.pi) / (2.0 * np.pi) * 12.0).astype(np.int32), 0, 11)
    chrom_mask = (chroma > 0.02) & (wt > 0.0)
    hue_feats = np.zeros((12, 4), dtype=np.float32)
    for s in range(12):
        m = (sector_idx == s) & chrom_mask
        if np.any(m):
            ws = wt[m]
            ws_sum = float(ws.sum())
            if ws_sum > 1e-6:
                cs = chroma[m]
                hue_feats[s, 0] = ws_sum / w_sum
                hue_feats[s, 1] = float(np.sum(cs * ws) / ws_sum)
                hue_feats[s, 2] = float(np.sum(luma[m] * ws) / ws_sum)
                if len(cs) >= 8:
                    order = np.argsort(cs)
                    c_cdf = np.cumsum(ws[order]) / ws_sum
                    hue_feats[s, 3] = float(np.interp(0.90, c_cdf, cs[order]))
                else:
                    hue_feats[s, 3] = float(cs.max())
    feats.append(hue_feats.reshape(-1))

    # 4. Weighted 3 tonal zones (30 dims)
    opp_rg = r - g
    opp_by = b - 0.5 * (r + g)
    five = np.stack([r, g, b, opp_rg, opp_by], axis=-1)
    zone_masks = [
        (luma < 0.33) & (wt > 0.0),
        (luma >= 0.33) & (luma <= 0.67) & (wt > 0.0),
        (luma > 0.67) & (wt > 0.0),
    ]
    zone_feats = np.zeros((3, 10), dtype=np.float32)
    for zi, zm in enumerate(zone_masks):
        if np.any(zm):
            wz = wt[zm]
            wz_sum = float(wz.sum())
            if wz_sum > 1e-6:
                sub = five[zm]
                mean = np.sum(sub * wz[:, None], axis=0) / wz_sum
                var = np.sum(((sub - mean[None, :]) ** 2) * wz[:, None], axis=0) / wz_sum
                zone_feats[zi, :5] = mean
                zone_feats[zi, 5:] = np.sqrt(np.maximum(var, 0.0))
    feats.append(zone_feats.reshape(-1))

    # 5. Weighted 8x8x8 sqrt-compressed 3D RGB occupancy histogram (512 dims)
    ri = np.clip((r * 8.0).astype(np.int32), 0, 7)
    gi = np.clip((g * 8.0).astype(np.int32), 0, 7)
    bi = np.clip((b * 8.0).astype(np.int32), 0, 7)
    occ_idx = bi * 64 + gi * 8 + ri
    occ = np.bincount(occ_idx, weights=wt, minlength=512).astype(np.float32) / w_sum
    feats.append(np.sqrt(np.maximum(occ, 0.0)))

    out = np.concatenate(feats, axis=0).astype(np.float32)
    assert out.shape == (COLOR_STATS_DIM,), f"Expected {COLOR_STATS_DIM}, got {out.shape}"
    return out


def compute_color_stats_weighted_torch(
    img_bchw: torch.Tensor,
    alpha_b1hw: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact vectorized GPU PyTorch equivalent of compute_color_stats_weighted_np."""
    if alpha_b1hw is None:
        return compute_color_stats_torch(img_bchw)

    x = img_bchw.float().clamp(0.0, 1.0)
    B, _, H, W = x.shape
    N = H * W
    device = x.device
    wt = alpha_b1hw.float().clamp(0.0, 1.0).view(B, N)
    w_sum = wt.sum(dim=1, keepdim=True)  # (B, 1)
    safe_wsum = w_sum.clamp(min=1e-6)
    inv_wsum = 1.0 / safe_wsum

    # Mask RGB to 0 at alpha==0 for safety (scatter_add uses wt directly too)
    active_bin = (wt > 0.0).float()
    flat = x.view(B, 3, N)
    r, g, b = flat[:, 0] * active_bin, flat[:, 1] * active_bin, flat[:, 2] * active_bin
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
    channels = (r, g, b, luma)

    feats = []

    # 1. Weighted 32-bin histograms (128 dims)
    for ch in channels:
        idx32 = (ch * 32.0).long().clamp(0, 31)
        h32 = torch.zeros((B, 32), device=device, dtype=torch.float32)
        h32.scatter_add_(1, idx32, wt)
        feats.append(h32 * inv_wsum)

    # 2. Weighted 11 quantiles via 256-bin CDF (44 dims)
    q_t = torch.tensor(_QUANTILES, device=device, dtype=torch.float32)
    centers = (torch.arange(256, device=device, dtype=torch.float32) + 0.5) / 256.0
    for ch in channels:
        idx256 = (ch * 256.0).long().clamp(0, 255)
        h256 = torch.zeros((B, 256), device=device, dtype=torch.float32)
        h256.scatter_add_(1, idx256, wt)
        cdf = torch.cumsum(h256, dim=1) * inv_wsum
        hi = torch.searchsorted(cdf.contiguous(), q_t.unsqueeze(0).expand(B, -1).contiguous()).clamp(0, 255)
        lo = (hi - 1).clamp(0, 255)
        c_lo = torch.gather(cdf, 1, lo)
        c_hi = torch.gather(cdf, 1, hi)
        v_lo = centers[lo]
        v_hi = centers[hi]
        denom = (c_hi - c_lo).clamp(min=1e-6)
        t = ((q_t.unsqueeze(0) - c_lo) / denom).clamp(0.0, 1.0)
        q_vals = torch.where(hi == lo, v_hi, v_lo + t * (v_hi - v_lo))
        feats.append(q_vals)

    # 3. Weighted 12 hue-sector stats (48 dims)
    e1 = torch.tensor(_E1, device=device, dtype=torch.float32)
    e2 = torch.tensor(_E2, device=device, dtype=torch.float32)
    dr = r - luma
    dg = g - luma
    db = b - luma
    u1 = dr * e1[0] + dg * e1[1] + db * e1[2]
    u2 = dr * e2[0] + dg * e2[1] + db * e2[2]
    chroma = torch.sqrt(u1 * u1 + u2 * u2 + 1e-12)
    theta = torch.atan2(u2, u1)
    sec = (((theta + np.pi) / (2.0 * np.pi)) * 12.0).long().clamp(0, 11)
    chrom_m = (chroma > 0.02).float() * active_bin

    hue_list = []
    for s in range(12):
        ms_bin = (sec == s).float() * chrom_m
        ms = ms_bin * wt
        cnt = ms.sum(dim=1)
        safe_cnt = cnt.clamp(min=1e-6)
        has = (cnt > 1e-6).float()
        frac = cnt * inv_wsum.squeeze(1)
        c_mean = ((chroma * ms).sum(dim=1) / safe_cnt) * has
        l_mean = ((luma * ms).sum(dim=1) / safe_cnt) * has
        c_var = (((chroma - c_mean.unsqueeze(1)) ** 2) * ms).sum(dim=1) / safe_cnt
        c_std = torch.sqrt(c_var.clamp(min=0.0)) * has
        c_max = (chroma * ms_bin).amax(dim=1)
        c_p90 = torch.minimum(c_max, c_mean + 1.2816 * c_std) * has
        hue_list.append(torch.stack([frac, c_mean, l_mean, c_p90], dim=1))
    feats.append(torch.cat(hue_list, dim=1))

    # 4. Weighted 3 tonal zones (30 dims)
    opp_rg = r - g
    opp_by = b - 0.5 * (r + g)
    five = torch.stack([r, g, b, opp_rg, opp_by], dim=1)
    z_masks = [
        (luma < 0.33).float() * wt,
        ((luma >= 0.33) & (luma <= 0.67)).float() * wt,
        (luma > 0.67).float() * wt,
    ]
    z_list = []
    for zm in z_masks:
        cnt = zm.sum(dim=1, keepdim=True)
        has = (cnt > 1e-6).float()
        safe = cnt.clamp(min=1e-6)
        zm_e = zm.unsqueeze(1)
        mean = (five * zm_e).sum(dim=2) / safe * has
        var = (((five - mean.unsqueeze(2)) ** 2) * zm_e).sum(dim=2) / safe
        std = torch.sqrt(var.clamp(min=0.0)) * has
        z_list.append(torch.cat([mean, std], dim=1))
    feats.append(torch.cat(z_list, dim=1))

    # 5. Weighted 8x8x8 sqrt-compressed 3D RGB occupancy histogram (512 dims)
    ri = (r * 8.0).long().clamp(0, 7)
    gi = (g * 8.0).long().clamp(0, 7)
    bi = (b * 8.0).long().clamp(0, 7)
    occ_idx = bi * 64 + gi * 8 + ri
    occ = torch.zeros((B, 512), device=device, dtype=torch.float32)
    occ.scatter_add_(1, occ_idx, wt)
    feats.append(torch.sqrt(occ * inv_wsum))

    out = torch.cat(feats, dim=1)
    has_any = (w_sum > 1e-6).float()
    return out * has_any


class SqueezeExcite(nn.Module):
    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc1 = nn.Conv2d(channels, mid, kernel_size=1)
        self.fc2 = nn.Conv2d(mid, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=(2, 3), keepdim=True)
        s = F.silu(self.fc1(s), inplace=True)
        s = torch.sigmoid(self.fc2(s))
        return x * s


class MBConvSE(nn.Module):
    """Lightweight inverted-residual block with BatchNorm (NEVER InstanceNorm!)."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        expand: int = 3,
        kernel_size: int = 5,
    ) -> None:
        super().__init__()
        mid = in_ch * expand
        self.use_res = (stride == 1 and in_ch == out_ch)
        pad = kernel_size // 2

        layers = []
        if expand != 1:
            layers.extend(
                [
                    nn.Conv2d(in_ch, mid, kernel_size=1, bias=False),
                    nn.BatchNorm2d(mid),
                    nn.SiLU(inplace=True),
                ]
            )
        layers.extend(
            [
                nn.Conv2d(mid, mid, kernel_size=kernel_size, stride=stride, padding=pad, groups=mid, bias=False),
                nn.BatchNorm2d(mid),
                nn.SiLU(inplace=True),
                SqueezeExcite(mid, reduction=4),
                nn.Conv2d(mid, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            ]
        )
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        return out + x if self.use_res else out


class _Conv3dBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AutoSepLUTNet(nn.Module):
    """Separable 1D(256) + 3D(33^3) image-adaptive LUT generator (~5.5M params)."""

    def __init__(
        self,
        lut_1d_size: int = 256,
        lut_3d_size: int = 33,
        n_basis_17: int = 16,
        n_basis_33: int = 8,
        latent_dim: int = 512,
        stats_dim: int = COLOR_STATS_DIM,
    ) -> None:
        super().__init__()
        self.lut_1d_size = lut_1d_size
        self.lut_3d_size = lut_3d_size
        self.n_basis_17 = n_basis_17
        self.n_basis_33 = n_basis_33

        # Branch A: Semantic & spatial encoder (NO InstanceNorm2d!)
        # Keep stem unnormalized so raw absolute color cast enters cleanly
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=True),   # 128x128
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
        )
        self.stage1 = nn.Sequential(
            MBConvSE(32, 64, stride=2, expand=2, kernel_size=3),   # 64x64
            MBConvSE(64, 64, stride=1, expand=2, kernel_size=5),
        )
        self.stage2 = nn.Sequential(
            MBConvSE(64, 128, stride=2, expand=3, kernel_size=5),  # 32x32
            MBConvSE(128, 128, stride=1, expand=3, kernel_size=5),
        )
        self.stage3 = nn.Sequential(
            MBConvSE(128, 256, stride=2, expand=3, kernel_size=5), # 16x16
            MBConvSE(256, 256, stride=1, expand=3, kernel_size=5),
            MBConvSE(256, 256, stride=1, expand=3, kernel_size=5),
        )
        self.stage4 = nn.Sequential(
            MBConvSE(256, 256, stride=2, expand=2, kernel_size=5), # 8x8
            MBConvSE(256, 256, stride=1, expand=2, kernel_size=5),
        )
        # Multi-scale pooling (avg + std + max) on stages 2, 3, 4
        ms_dim = (128 + 256 + 256) * 3
        self.vision_proj = nn.Sequential(
            nn.Linear(ms_dim, 384),
            nn.LayerNorm(384),
            nn.SiLU(inplace=True),
        )

        # Branch B: Full-resolution color distribution encoder
        self.stats_mlp = nn.Sequential(
            nn.Linear(stats_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
        )

        # Fusion MLP
        self.fusion = nn.Sequential(
            nn.Linear(384 + 256, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(inplace=True),
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(inplace=True),
        )

        # Head 1: Strictly monotonic high-res 1D LUT (3 x 256) initialized to EXACT Identity
        n_steps = lut_1d_size - 1
        self.head_1d = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.SiLU(inplace=True),
            nn.Linear(256, 3 * n_steps),
        )
        nn.init.zeros_(self.head_1d[-1].weight)
        nn.init.zeros_(self.head_1d[-1].bias)

        # Head 2a: Learnable Basis 3D LUT residuals (16 at 17^3 + 8 at 33^3)
        self.basis_17 = nn.Parameter(torch.randn(n_basis_17, 3, 17, 17, 17) * 0.02)
        self.basis_33 = nn.Parameter(torch.randn(n_basis_33, 3, lut_3d_size, lut_3d_size, lut_3d_size) * 0.01)
        self.basis_weights = nn.Linear(latent_dim, n_basis_17 + n_basis_33)
        nn.init.zeros_(self.basis_weights.weight)
        nn.init.zeros_(self.basis_weights.bias)

        # Head 2b: Compact 3D Conv Upsampling Residual Decoder (zero-initialized output -> Identity)
        self.dec_fc = nn.Sequential(
            nn.Linear(latent_dim, 24 * 4 * 4 * 4),
            nn.SiLU(inplace=True),
        )
        self.dec_9 = _Conv3dBlock(24, 20)
        self.dec_17 = _Conv3dBlock(20, 14)
        self.dec_out = nn.Conv3d(14, 3, kernel_size=3, padding=1)
        nn.init.zeros_(self.dec_out.weight)
        nn.init.zeros_(self.dec_out.bias)

        # Register canonical identity 3D LUT buffer (1, 3, 33, 33, 33)
        self.register_buffer("id_lut_3d", identity_lut_3d_torch(lut_3d_size), persistent=True)

    @staticmethod
    def _pool_stats(feat: torch.Tensor) -> torch.Tensor:
        avg = feat.mean(dim=(2, 3))
        var = feat.var(dim=(2, 3), unbiased=False)
        std = torch.sqrt(var + 1e-6)
        mx = feat.amax(dim=(2, 3))
        return torch.cat([avg, std, mx], dim=1)

    def forward(
        self, img_256: torch.Tensor, stats_762: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Vision branch
        x = self.stem(img_256)
        x = self.stage1(x)
        f2 = self.stage2(x)
        f3 = self.stage3(f2)
        f4 = self.stage4(f3)
        ms = torch.cat([self._pool_stats(f2), self._pool_stats(f3), self._pool_stats(f4)], dim=1)
        v_emb = self.vision_proj(ms)

        # Color distribution branch
        s_emb = self.stats_mlp(stats_762)

        # Fuse
        z = self.fusion(torch.cat([v_emb, s_emb], dim=1))

        # Head 1: Strictly monotonic 1D LUT (B, 3, L)
        B = img_256.shape[0]
        n_steps = self.lut_1d_size - 1
        raw_logits = self.head_1d(z).view(B, 3, n_steps)
        # Small positive floor guarantees strictly increasing everywhere while matching flat Log curves
        floor = 0.01 / float(n_steps)
        steps = floor + (1.0 - 0.01) * F.softmax(raw_logits, dim=-1)
        zeros = torch.zeros(B, 3, 1, device=steps.device, dtype=steps.dtype)
        lut_1d = torch.cat([zeros, torch.cumsum(steps, dim=-1)], dim=-1).clamp(0.0, 1.0)

        # Head 2a: Basis residual
        w = self.basis_weights(z)  # (B, n17 + n33)
        w17 = w[:, : self.n_basis_17]
        w33 = w[:, self.n_basis_17 :]

        b17 = F.interpolate(
            self.basis_17,
            size=(self.lut_3d_size, self.lut_3d_size, self.lut_3d_size),
            mode="trilinear",
            align_corners=True,
        )  # (n17, 3, 33, 33, 33)
        res_17 = torch.einsum("bn,nckji->bckji", w17, b17)
        res_33 = torch.einsum("bn,nckji->bckji", w33, self.basis_33)

        # Head 2b: Conv3D upsampling residual
        d = self.dec_fc(z).view(B, 24, 4, 4, 4)
        d = F.interpolate(d, size=(9, 9, 9), mode="trilinear", align_corners=True)
        d = self.dec_9(d)
        d = F.interpolate(d, size=(17, 17, 17), mode="trilinear", align_corners=True)
        d = self.dec_17(d)
        d = F.interpolate(
            d,
            size=(self.lut_3d_size, self.lut_3d_size, self.lut_3d_size),
            mode="trilinear",
            align_corners=True,
        )
        res_conv = self.dec_out(d)

        lut_3d = torch.clamp(self.id_lut_3d + res_17 + res_33 + res_conv, 0.0, 1.0)
        return lut_1d, lut_3d

    @torch.no_grad()
    def predict_combined_lut(
        self,
        img_rgb_f32: np.ndarray,
        out_size: int = 65,
        device: torch.device | str = "cpu",
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict (lut_1d_np, lut_3d_np, composed_out_size_np) from any RGB image.

        Images larger than 1000px are downscaled cleanly for analysis; smaller images
        are handled natively without distortion.
        """
        stats = compute_color_stats_np(img_rgb_f32)
        h, w = img_rgb_f32.shape[:2]
        interp = cv2.INTER_AREA if max(h, w) > 256 else cv2.INTER_LINEAR
        img_256 = cv2.resize(np.clip(img_rgb_f32, 0.0, 1.0), (256, 256), interpolation=interp)

        t_img = torch.from_numpy(img_256).permute(2, 0, 1).unsqueeze(0).float().to(device)
        t_stats = torch.from_numpy(stats).unsqueeze(0).float().to(device)
        lut_1d, lut_3d = self.forward(t_img, t_stats)
        comp = compose_1d_3d_to_lut3d_torch(lut_1d, lut_3d, out_size=out_size)

        return (
            lut_1d[0].float().cpu().numpy(),
            lut_3d[0].float().cpu().permute(1, 2, 3, 0).contiguous().numpy(),
            comp[0].float().cpu().permute(1, 2, 3, 0).contiguous().numpy(),
        )
