"""Exact, invertible color math and cinema Log transfer functions for AutoLUT.

All formulas are implemented cleanly in vectorized NumPy (float64/float32) and
PyTorch (autograd-safe). Cinema Log equations follow published manufacturer
specifications and are unit-tested against `colour-science` (BSD-3-Clause).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, Tuple

import numpy as np
import torch

# Rec.709 luminance weights
_REC709_W = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)


def _build_luma_plane_basis() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build fixed orthonormal basis (e1, e2) orthogonal to Rec.709 luma w."""
    w = _REC709_W
    w_hat = w / np.linalg.norm(w)
    ref = np.array([1.0, -0.5, -0.5], dtype=np.float64)
    e1 = ref - np.dot(ref, w_hat) * w_hat
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(w_hat, e1)
    e2 = e2 / np.linalg.norm(e2)
    return w, e1, e2


REC709_W, LUMA_E1, LUMA_E2 = _build_luma_plane_basis()


# ---------------------------------------------------------------------------
# sRGB <-> Linear (IEC 61966-2-1 exact piecewise)
# ---------------------------------------------------------------------------


def srgb_to_linear_np(x: np.ndarray) -> np.ndarray:
    x_arr = np.asarray(x, dtype=np.float64)
    return np.where(
        x_arr <= 0.04045,
        x_arr / 12.92,
        np.power(np.maximum((x_arr + 0.055) / 1.055, 0.0), 2.4),
    )


def linear_to_srgb_np(x: np.ndarray) -> np.ndarray:
    x_arr = np.asarray(x, dtype=np.float64)
    return np.where(
        x_arr <= 0.0031308,
        x_arr * 12.92,
        1.055 * np.power(np.maximum(x_arr, 0.0), 1.0 / 2.4) - 0.055,
    )


# ---------------------------------------------------------------------------
# sRGB <-> OKLab (Björn Ottosson, exact & autograd-safe in PyTorch)
# ---------------------------------------------------------------------------

_M_SRGB_TO_LMS = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ],
    dtype=np.float64,
)

_M_LMS_TO_OKLAB = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ],
    dtype=np.float64,
)

_M_OKLAB_TO_LMS = np.linalg.inv(_M_LMS_TO_OKLAB)
_M_LMS_TO_SRGB = np.linalg.inv(_M_SRGB_TO_LMS)


def srgb_to_oklab_np(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB (..., 3) in [0, 1] to OKLab (..., 3)."""
    lin = srgb_to_linear_np(np.clip(rgb, 0.0, 1.0))
    lms = lin @ _M_SRGB_TO_LMS.T
    lms_c = np.cbrt(np.maximum(lms, 0.0))
    return lms_c @ _M_LMS_TO_OKLAB.T


def oklab_to_srgb_np(lab: np.ndarray) -> np.ndarray:
    """Convert OKLab (..., 3) to sRGB (..., 3)."""
    lms_c = np.asarray(lab, dtype=np.float64) @ _M_OKLAB_TO_LMS.T
    lms = lms_c * lms_c * lms_c
    lin = lms @ _M_LMS_TO_SRGB.T
    return linear_to_srgb_np(lin)


def srgb_to_oklab_torch(rgb: torch.Tensor) -> torch.Tensor:
    """Autograd-safe sRGB (B, 3, H, W) -> OKLab (B, 3, H, W)."""
    orig_dtype = rgb.dtype
    x = rgb.float().clamp(0.0, 1.0)
    lin = torch.where(
        x <= 0.04045,
        x / 12.92,
        torch.pow(((x + 0.055) / 1.055).clamp(min=1e-7), 2.4),
    )
    m1 = torch.tensor(_M_SRGB_TO_LMS, dtype=torch.float32, device=rgb.device)
    m2 = torch.tensor(_M_LMS_TO_OKLAB, dtype=torch.float32, device=rgb.device)
    lms = torch.einsum("ij,bjhw->bihw", m1, lin)
    # Safe cube root: clamp min before pow(1/3) so gradient never blows up at 0
    lms_c = torch.pow(lms.clamp(min=1e-7), 1.0 / 3.0)
    lab = torch.einsum("ij,bjhw->bihw", m2, lms_c)
    return lab.to(orig_dtype)


# ---------------------------------------------------------------------------
# Cube-Normalized Cylindrical Coordinates (L, theta, rho) on [0, 1]^3
# ---------------------------------------------------------------------------


def ray_max_radius_np(L: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Exact distance from neutral gray (L, L, L) to [0, 1]^3 boundary along u(theta)."""
    cos_t = np.cos(theta)[..., None]
    sin_t = np.sin(theta)[..., None]
    u = cos_t * LUMA_E1 + sin_t * LUMA_E2  # (..., 3)
    L_exp = L[..., None]
    eps = 1e-12
    pos = u > eps
    neg = u < -eps
    safe_u_pos = np.where(pos, u, 1.0)
    safe_u_neg = np.where(neg, u, -1.0)
    bound_pos = np.where(pos, (1.0 - L_exp) / safe_u_pos, np.inf)
    bound_neg = np.where(neg, -L_exp / safe_u_neg, np.inf)
    r_max = np.min(np.minimum(bound_pos, bound_neg), axis=-1)
    return np.maximum(r_max, 0.0)


def rgb_to_cube_cyl_np(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact map RGB in [0, 1]^3 -> (L in [0,1], theta in [-pi,pi), rho in [0,1])."""
    c = np.asarray(rgb, dtype=np.float64)
    L = np.clip(c @ REC709_W, 0.0, 1.0)
    d = c - L[..., None]
    x = d @ LUMA_E1
    y = d @ LUMA_E2
    theta = np.arctan2(y, x)
    r = np.sqrt(x * x + y * y)
    r_max = ray_max_radius_np(L, theta)
    rho = np.where(r_max > 1e-10, np.clip(r / np.maximum(r_max, 1e-12), 0.0, 1.0), 0.0)
    return L, theta, rho


def cube_cyl_to_rgb_np(L: np.ndarray, theta: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """Exact inverse map (L, theta, rho) -> RGB in [0, 1]^3."""
    L_c = np.clip(np.asarray(L, dtype=np.float64), 0.0, 1.0)
    rho_c = np.clip(np.asarray(rho, dtype=np.float64), 0.0, 1.0)
    r_max = ray_max_radius_np(L_c, theta)
    r = rho_c * r_max
    u = np.cos(theta)[..., None] * LUMA_E1 + np.sin(theta)[..., None] * LUMA_E2
    rgb = L_c[..., None] + r[..., None] * u
    return np.clip(rgb, 0.0, 1.0)


def hue_angle_of_rgb(r: float, g: float, b: float) -> float:
    """Return canonical polar angle theta (radians in [-pi, pi)) for a sample RGB."""
    _, theta, _ = rgb_to_cube_cyl_np(np.array([r, g, b], dtype=np.float64))
    return float(theta)


# Canonical hue angles computed directly from the orthonormal basis (exact!)
CANONICAL_HUES_RAD: Dict[str, float] = {
    "red": hue_angle_of_rgb(0.90, 0.20, 0.20),
    "skin": hue_angle_of_rgb(0.82, 0.58, 0.44),
    "orange": hue_angle_of_rgb(0.92, 0.50, 0.18),
    "yellow": hue_angle_of_rgb(0.90, 0.85, 0.20),
    "grass": hue_angle_of_rgb(0.32, 0.65, 0.22),
    "green": hue_angle_of_rgb(0.18, 0.78, 0.25),
    "cyan": hue_angle_of_rgb(0.18, 0.76, 0.82),
    "sky": hue_angle_of_rgb(0.32, 0.56, 0.88),
    "blue": hue_angle_of_rgb(0.20, 0.30, 0.90),
    "purple": hue_angle_of_rgb(0.58, 0.22, 0.82),
    "magenta": hue_angle_of_rgb(0.85, 0.22, 0.72),
}


# ---------------------------------------------------------------------------
# Official Cinema Camera Log Transfer Functions + Gamut Matrices
# ---------------------------------------------------------------------------


def _slog3_encode(x: np.ndarray) -> np.ndarray:
    """Sony S-Log3 OETF (scene linear, 0.18 grey -> [0, 1] 10-bit code / 1023)."""
    x = np.asarray(x, dtype=np.float64)
    cut = 0.01125
    y_cut = 420.0 + np.log10((cut + 0.01) / (0.18 + 0.01)) * 261.5
    hi = (420.0 + np.log10(np.maximum(x + 0.01, 1e-12) / 0.19) * 261.5) / 1023.0
    lo = (x * (y_cut - 95.0) / cut + 95.0) / 1023.0
    return np.where(x >= cut, hi, lo)


def _slog3_decode(y: np.ndarray) -> np.ndarray:
    """Exact inverse Sony S-Log3 EOTF."""
    y = np.asarray(y, dtype=np.float64)
    cut = 0.01125
    y_cut = 420.0 + np.log10((cut + 0.01) / 0.19) * 261.5
    y10 = y * 1023.0
    hi = np.power(10.0, (y10 - 420.0) / 261.5) * 0.19 - 0.01
    lo = (y10 - 95.0) * cut / (y_cut - 95.0)
    return np.where(y10 >= y_cut, hi, lo)


# ARRI LogC3 EI 800 constants (official ALEXA V3 LogC)
_LOGC3_CUT = 0.010591
_LOGC3_A = 5.555556
_LOGC3_B = 0.052272
_LOGC3_C = 0.247190
_LOGC3_D = 0.385537
_LOGC3_E = 5.367655
_LOGC3_F = 0.092809
_LOGC3_YCUT = _LOGC3_E * _LOGC3_CUT + _LOGC3_F


def _logc3_encode(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    hi = _LOGC3_C * np.log10(np.maximum(_LOGC3_A * x + _LOGC3_B, 1e-12)) + _LOGC3_D
    lo = _LOGC3_E * x + _LOGC3_F
    return np.where(x > _LOGC3_CUT, hi, lo)


def _logc3_decode(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    hi = (np.power(10.0, (y - _LOGC3_D) / _LOGC3_C) - _LOGC3_B) / _LOGC3_A
    lo = (y - _LOGC3_F) / _LOGC3_E
    return np.where(y > _LOGC3_YCUT, hi, lo)


# Panasonic V-Log constants (official V-Log / V-Gamut reference manual)
_VLOG_CUT1 = 0.01
_VLOG_B = 0.00873
_VLOG_C = 0.241514
_VLOG_D = 0.598206
_VLOG_CUT2 = 0.181


def _vlog_encode(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    hi = _VLOG_C * np.log10(np.maximum(x + _VLOG_B, 1e-12)) + _VLOG_D
    lo = 5.6 * x + 0.125
    return np.where(x >= _VLOG_CUT1, hi, lo)


def _vlog_decode(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    hi = np.power(10.0, (y - _VLOG_D) / _VLOG_C) - _VLOG_B
    lo = (y - 0.125) / 5.6
    return np.where(y >= _VLOG_CUT2, hi, lo)


# Canon Log 2 v1.2 constants (exact formula from Canon 2020 whitepaper / colour-science)
_CLOG2_A = 0.24136077
_CLOG2_B = 87.09937546
_CLOG2_C = 0.092864125


def _clog2_encode(x: np.ndarray) -> np.ndarray:
    xr = np.asarray(x, dtype=np.float64) / 0.9
    pos = _CLOG2_A * np.log10(np.maximum(_CLOG2_B * xr + 1.0, 1e-12)) + _CLOG2_C
    neg = -(_CLOG2_A * np.log10(np.maximum(-_CLOG2_B * xr + 1.0, 1e-12)) - _CLOG2_C)
    return np.where(xr >= 0.0, pos, neg)


def _clog2_decode(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    pos = (np.power(10.0, (y - _CLOG2_C) / _CLOG2_A) - 1.0) / _CLOG2_B
    neg = -(np.power(10.0, (_CLOG2_C - y) / _CLOG2_A) - 1.0) / _CLOG2_B
    return np.where(y >= _CLOG2_C, pos, neg) * 0.9


# Fujifilm F-Log2 constants (official F-Log2 Data Sheet Ver. 1.0)
_FLOG2_A = 5.555556
_FLOG2_B = 0.064829
_FLOG2_C = 0.245281
_FLOG2_D = 0.384316
_FLOG2_E = 8.799461
_FLOG2_F = 0.092864
_FLOG2_CUT1 = 0.000889
_FLOG2_CUT2 = 0.100686685370811


def _flog2_encode(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    hi = _FLOG2_C * np.log10(np.maximum(_FLOG2_A * x + _FLOG2_B, 1e-12)) + _FLOG2_D
    lo = _FLOG2_E * x + _FLOG2_F
    return np.where(x >= _FLOG2_CUT1, hi, lo)


def _flog2_decode(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    hi = (np.power(10.0, (y - _FLOG2_D) / _FLOG2_C) - _FLOG2_B) / _FLOG2_A
    lo = (y - _FLOG2_F) / _FLOG2_E
    return np.where(y >= _FLOG2_CUT2, hi, lo)


LOG_PROFILES = {
    "slog3": (_slog3_encode, _slog3_decode, "S-Gamut3.Cine"),
    "logc3": (_logc3_encode, _logc3_decode, "ARRI Wide Gamut 3"),
    "vlog": (_vlog_encode, _vlog_decode, "V-Gamut"),
    "clog2": (_clog2_encode, _clog2_decode, "Cinema Gamut"),
    "flog2": (_flog2_encode, _flog2_decode, "F-Gamut"),
}

_UNIT_CUBE_CORNERS = np.array(
    [
        [0, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 1, 0],
        [1, 0, 1],
        [0, 1, 1],
        [1, 1, 1],
    ],
    dtype=np.float64,
)


def _make_positive_cube_preserving_matrix(M: np.ndarray) -> np.ndarray:
    """Ensure M maps [0, 1]^3 strictly inside [0, 1]^3 with invertible det > 0.

    Wide-gamut conversion matrices can produce tiny negatives if the source gamut
    has a primary slightly outside the target gamut; we find the largest blend
    weight alpha in [0, 1] such that ((1-alpha)*I + alpha*M) maps all 8 corners
    of [0, 1]^3 inside [0, 1]^3 (with tiny safety margin), guaranteeing exact
    invertibility and zero clipping.
    """
    I = np.eye(3, dtype=np.float64)

    def _valid(mat: np.ndarray) -> bool:
        pts = _UNIT_CUBE_CORNERS @ mat.T
        if pts.min() < -1e-9 or pts.max() > 1.0 + 1e-9:
            return False
        return float(np.linalg.det(mat)) > 0.05

    if _valid(M):
        return M.copy()

    # Clamp negative entries first if minimal, else normalize row sums & check blend
    M_pos = np.maximum(M, 0.0)
    row_sums = M_pos.sum(axis=1, keepdims=True)
    M_pos = M_pos / np.maximum(row_sums, 1e-12)
    if _valid(M_pos):
        # Preserve original direction as closely as possible via binary search on raw M
        lo, hi = 0.0, 1.0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if _valid((1.0 - mid) * M_pos + mid * M):
                lo = mid
            else:
                hi = mid
        return (1.0 - lo) * M_pos + lo * M

    lo, hi = 0.0, 1.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if _valid((1.0 - mid) * I + mid * M):
            lo = mid
        else:
            hi = mid
    return (1.0 - lo) * I + lo * M


@lru_cache(maxsize=16)
def get_rec709_to_wide_gamut_matrix(target_colourspace: str) -> np.ndarray:
    """Compute Rec.709 -> WideGamut 3x3 matrix guaranteed to stay inside [0, 1]^3."""
    import colour

    cs_map = {
        "S-Gamut3.Cine": "S-Gamut3.Cine",
        "ARRI Wide Gamut 3": "ARRI Wide Gamut 3",
        "V-Gamut": "V-Gamut",
        "Cinema Gamut": "Cinema Gamut",
        "F-Gamut": "F-Gamut",
    }
    name = cs_map.get(target_colourspace, target_colourspace)
    if name not in colour.RGB_COLOURSPACES:
        # Safe fallback: slight desaturated wide-gamut-like blend
        raw = np.array(
            [
                [0.78, 0.16, 0.06],
                [0.10, 0.82, 0.08],
                [0.06, 0.14, 0.80],
            ],
            dtype=np.float64,
        )
    else:
        raw = np.asarray(
            colour.matrix_RGB_to_RGB(
                colour.RGB_COLOURSPACES["ITU-R BT.709"],
                colour.RGB_COLOURSPACES[name],
                chromatic_adaptation_transform="CAT02",
            ),
            dtype=np.float64,
        )
    return _make_positive_cube_preserving_matrix(raw)


def build_c1_perturbed_log_params(
    a: float,
    b: float,
    c: float,
    d: float,
    cut: float,
) -> Dict[str, float]:
    """Build C1-continuous piecewise log+linear-toe curve parameters.

    For x >= cut: y = c * log10(a * x + b) + d
    For x <  cut: y = e * x + f   (exact value and slope match at x = cut)
    """
    denom = a * cut + b
    y_cut = c * np.log10(denom) + d
    e = (c * a) / (denom * np.log(10.0))
    f = y_cut - e * cut
    return {
        "a": float(a),
        "b": float(b),
        "c": float(c),
        "d": float(d),
        "cut": float(cut),
        "e": float(e),
        "f": float(f),
        "y_cut": float(y_cut),
    }


def perturbed_log_encode(x: np.ndarray, p: Dict[str, float]) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    hi = p["c"] * np.log10(np.maximum(p["a"] * x + p["b"], 1e-12)) + p["d"]
    lo = p["e"] * x + p["f"]
    return np.where(x >= p["cut"], hi, lo)


def perturbed_log_decode(y: np.ndarray, p: Dict[str, float]) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    hi = (np.power(10.0, (y - p["d"]) / p["c"]) - p["b"]) / p["a"]
    lo = (y - p["f"]) / p["e"]
    return np.where(y >= p["y_cut"], hi, lo)
