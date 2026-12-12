# SPDX-License-Identifier: Apache-2.0
"""Colour-space conversions and colour-card correction.

The correction here is a generic stand-in: a least-squares affine map in
linear RGB, fitted on a 24-patch card at a fixed, known position. It is meant
to be replaced by a production method without changing the callers.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------- conversions

_RGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ]
)
_XYZ_TO_RGB = np.linalg.inv(_RGB_TO_XYZ)
_WHITE_D65 = np.array([0.95047, 1.0, 1.08883])
_EPS = 216.0 / 24389.0
_KAPPA = 24389.0 / 27.0


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """sRGB in [0, 1] to linear RGB in [0, 1]."""
    srgb = np.asarray(srgb, dtype=np.float64)
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    """Linear RGB to sRGB, clipped to [0, 1]."""
    lin = np.clip(np.asarray(lin, dtype=np.float64), 0.0, 1.0)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)


def linear_to_lab(lin: np.ndarray) -> np.ndarray:
    """Linear RGB (..., 3) to CIE L*a*b* under D65."""
    xyz = np.asarray(lin, dtype=np.float64) @ _RGB_TO_XYZ.T / _WHITE_D65
    xyz = np.maximum(xyz, 0.0)
    f = np.where(xyz > _EPS, np.cbrt(xyz), (_KAPPA * xyz + 16.0) / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def lab_to_linear(lab: np.ndarray) -> np.ndarray:
    """CIE L*a*b* (..., 3) under D65 to linear RGB (not clipped)."""
    lab = np.asarray(lab, dtype=np.float64)
    fy = (lab[..., 0] + 16.0) / 116.0
    fx = fy + lab[..., 1] / 500.0
    fz = fy - lab[..., 2] / 200.0
    f = np.stack([fx, fy, fz], axis=-1)
    xyz = np.where(f**3 > _EPS, f**3, (116.0 * f - 16.0) / _KAPPA) * _WHITE_D65
    return xyz @ _XYZ_TO_RGB.T


def delta_e(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """CIE76 colour difference."""
    return np.sqrt(np.sum((np.asarray(lab1) - np.asarray(lab2)) ** 2, axis=-1))


# ---------------------------------------------------------------- colour card

# Reference card: 24 patches, 12 columns by 2 rows, as 8-bit sRGB.
# Row 1: a grey ramp and saturated colours. Row 2: skin-like and tongue-like tones.
CARD_SRGB_8BIT = np.array(
    [
        [230, 230, 230], [190, 190, 190], [150, 150, 150], [110, 110, 110],
        [70, 70, 70], [35, 35, 35], [200, 40, 40], [40, 160, 60],
        [40, 60, 190], [220, 200, 40], [190, 60, 170], [40, 180, 190],
        [225, 180, 160], [200, 150, 125], [170, 120, 95], [140, 95, 75],
        [215, 130, 135], [195, 100, 110], [170, 75, 90], [140, 60, 85],
        [235, 215, 200], [215, 195, 150], [150, 110, 140], [110, 80, 120],
    ],
    dtype=np.float64,
)
CARD_LINEAR = srgb_to_linear(CARD_SRGB_8BIT / 255.0)

# Fixed card geometry inside a 256 x 256 image (pixels).
CARD_X0, CARD_Y0 = 20, 8
PATCH_W, PATCH_H = 18, 24
CARD_COLS, CARD_ROWS = 12, 2
CARD_BOTTOM = CARD_Y0 + CARD_ROWS * PATCH_H  # first image row below the card
_MARGIN = 4


def patch_box(index: int) -> tuple[int, int, int, int]:
    """Pixel box (x0, y0, x1, y1) of card patch `index`."""
    row, col = divmod(index, CARD_COLS)
    x0 = CARD_X0 + col * PATCH_W
    y0 = CARD_Y0 + row * PATCH_H
    return x0, y0, x0 + PATCH_W, y0 + PATCH_H


def measure_card(lin_img: np.ndarray) -> np.ndarray:
    """Mean linear RGB of each of the 24 patches, shape (24, 3)."""
    out = np.empty((len(CARD_LINEAR), 3))
    for i in range(len(CARD_LINEAR)):
        x0, y0, x1, y1 = patch_box(i)
        patch = lin_img[y0 + _MARGIN : y1 - _MARGIN, x0 + _MARGIN : x1 - _MARGIN]
        out[i] = patch.reshape(-1, 3).mean(axis=0)
    return out


def fit_correction(measured: np.ndarray, reference: np.ndarray = CARD_LINEAR) -> np.ndarray:
    """Least-squares affine map (4 x 3) taking measured patch colours to the reference."""
    design = np.hstack([measured, np.ones((len(measured), 1))])
    coeffs, *_ = np.linalg.lstsq(design, reference, rcond=None)
    return coeffs


def apply_correction(lin_img: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    """Apply an affine correction to a linear RGB image."""
    return lin_img @ coeffs[:3] + coeffs[3]


def correct_image(lin_img: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Colour-correct an image against its card.

    Returns the corrected image and the mean card colour error (CIE76)
    before and after correction.
    """
    measured = measure_card(lin_img)
    reference_lab = linear_to_lab(CARD_LINEAR)
    before = float(delta_e(linear_to_lab(measured), reference_lab).mean())
    coeffs = fit_correction(measured)
    corrected = apply_correction(lin_img, coeffs)
    after = float(delta_e(linear_to_lab(measure_card(corrected)), reference_lab).mean())
    return corrected, before, after
