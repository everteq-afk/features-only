# SPDX-License-Identifier: Apache-2.0
"""Feature extraction from tongue images, face images and pulse signals.

These extractors are deliberately simple stand-ins. They are not validated
diagnostic measures and make no clinical claim.
"""

from __future__ import annotations

import numpy as np

from . import colour

# ---------------------------------------------------------------- images


def _prepare(img_u8: np.ndarray, correct: bool) -> tuple[np.ndarray, float, float]:
    lin = colour.srgb_to_linear(img_u8.astype(np.float64) / 255.0)
    if correct:
        return colour.correct_image(lin)
    measured = colour.measure_card(lin)
    err = float(colour.delta_e(colour.linear_to_lab(measured), colour.linear_to_lab(colour.CARD_LINEAR)).mean())
    return lin, err, err


def _object_mask(lab: np.ndarray) -> np.ndarray:
    """Pixels below the card that differ clearly from the background colour."""
    corners = np.concatenate([lab[-12:, :12].reshape(-1, 3), lab[-12:, -12:].reshape(-1, 3)])
    background = np.median(corners, axis=0)
    mask = colour.delta_e(lab, background) > 10.0
    mask[: colour.CARD_BOTTOM + 4] = False
    return mask


def _shape(mask: np.ndarray) -> tuple[float, float]:
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    height = rows[-1] - rows[0] + 1
    width = cols[-1] - cols[0] + 1
    usable = mask.shape[1] * (mask.shape[0] - colour.CARD_BOTTOM - 4)
    return float(height / width), float(mask.sum() / usable)


def tongue_features(img_u8: np.ndarray, correct: bool = True) -> dict[str, float]:
    lin, err_before, err_after = _prepare(img_u8, correct)
    lab = colour.linear_to_lab(lin)
    mask = _object_mask(lab)
    if mask.sum() < 200:
        raise ValueError("no tongue region found")
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    coating = mask & (chroma < 0.6 * np.percentile(chroma[mask], 75))
    body = mask & ~coating
    body_lab = lab[body].mean(axis=0)
    aspect, area = _shape(mask)
    return {
        "body_L": float(body_lab[0]),
        "body_a": float(body_lab[1]),
        "body_b": float(body_lab[2]),
        "coating_fraction": float(coating.sum() / mask.sum()),
        "coating_L": float(lab[coating][:, 0].mean()) if coating.any() else 0.0,
        "aspect_ratio": aspect,
        "area_fraction": area,
        "card_error_before": err_before,
        "card_error_after": err_after,
    }


def face_features(img_u8: np.ndarray, correct: bool = True) -> dict[str, float]:
    lin, err_before, err_after = _prepare(img_u8, correct)
    lab = colour.linear_to_lab(lin)
    mask = _object_mask(lab)
    if mask.sum() < 200:
        raise ValueError("no face region found")
    skin = lab[mask]
    mean = skin.mean(axis=0)
    return {
        "skin_L": float(mean[0]),
        "skin_a": float(mean[1]),
        "skin_b": float(mean[2]),
        "skin_L_spread": float(skin[:, 0].std()),
        "card_error_before": err_before,
        "card_error_after": err_after,
    }


# ---------------------------------------------------------------- pulse


def _moving_average(x: np.ndarray, width: int) -> np.ndarray:
    kernel = np.ones(width) / width
    padded = np.pad(x, (width // 2, width - 1 - width // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _find_peaks(x: np.ndarray, rate_hz: int) -> np.ndarray:
    """Indices of systolic peaks: local maxima above a threshold, at least 0.3 s apart."""
    threshold = 0.5 * np.percentile(x, 98)
    refractory = int(0.3 * rate_hz)
    candidates = np.flatnonzero((x[1:-1] > x[:-2]) & (x[1:-1] >= x[2:]) & (x[1:-1] > threshold)) + 1
    peaks: list[int] = []
    for idx in candidates:
        if peaks and idx - peaks[-1] < refractory:
            if x[idx] > x[peaks[-1]]:
                peaks[-1] = int(idx)
        else:
            peaks.append(int(idx))
    return np.array(peaks, dtype=int)


def pulse_features(signal: np.ndarray, rate_hz: int = 256) -> dict[str, float]:
    x = np.asarray(signal, dtype=np.float64)
    x = x - _moving_average(x, 2 * rate_hz + 1)  # remove slow drift
    x = _moving_average(x, 9)  # light smoothing
    peaks = _find_peaks(x, rate_hz)
    if len(peaks) < 5:
        raise ValueError("too few pulse beats found")
    intervals = np.diff(peaks) / rate_hz

    # Average beat shape, from each peak to the next, resampled to 100 points.
    grid = np.linspace(0.0, 1.0, 100, endpoint=False)
    beats = [np.interp(grid * (b - a) + a, np.arange(len(x)), x) for a, b in zip(peaks[:-1], peaks[1:])]
    beat = np.mean(beats, axis=0)
    beat = (beat - beat.min()) / (beat.max() - beat.min())
    half_width = float(np.mean(beat > 0.5))
    middle = beat[20:70]
    secondary = np.flatnonzero((middle[1:-1] > middle[:-2]) & (middle[1:-1] >= middle[2:])) + 1
    if len(secondary):
        best = secondary[np.argmax(middle[secondary])]
        notch_height, notch_position = float(middle[best]), float((best + 20) / 100)
    else:
        notch_height, notch_position = float(middle.mean()), 0.0

    return {
        "heart_rate": float(60.0 / intervals.mean()),
        "interval_sdnn": float(intervals.std()),
        "interval_rmssd": float(np.sqrt(np.mean(np.diff(intervals) ** 2))),
        "half_width": half_width,
        "second_peak_height": notch_height,
        "second_peak_position": notch_position,
        "amplitude": float(np.percentile(x, 98) - np.percentile(x, 2)),
    }


# ---------------------------------------------------------------- coarsening

# Category boundaries are illustrative, not clinical.


def coarsen(modality: str, f: dict[str, float]) -> dict[str, str]:
    """Reduce numeric features to a few coarse categories."""
    if modality == "tongue":
        a = f["body_a"]
        return {
            "tongue_colour": "pale" if a < 22 else "light_red" if a < 32 else "red",
            "coating": "thin" if f["coating_fraction"] < 0.3 else "thick",
        }
    if modality == "face":
        L = f["skin_L"]
        return {"complexion": "dark" if L < 60 else "medium" if L < 70 else "light"}
    if modality == "pulse":
        hr = f["heart_rate"]
        return {
            "rate": "slow" if hr < 60 else "moderate" if hr <= 90 else "rapid",
            "rhythm": "even" if f["interval_sdnn"] < 0.04 else "uneven",
        }
    raise ValueError(f"unknown modality: {modality}")


NUMERIC_KEYS = {
    "tongue": ["body_L", "body_a", "body_b", "coating_fraction", "coating_L", "aspect_ratio", "area_fraction"],
    "face": ["skin_L", "skin_a", "skin_b", "skin_L_spread"],
    "pulse": [
        "heart_rate", "interval_sdnn", "interval_rmssd", "half_width",
        "second_peak_height", "second_peak_position", "amplitude",
    ],
}
COLOUR_KEYS = {"body_L", "body_a", "body_b", "coating_L", "skin_L", "skin_a", "skin_b"}
