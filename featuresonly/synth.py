# SPDX-License-Identifier: Apache-2.0
"""Synthetic people, tongue and face images, and optical pulse signals.

Everything here is invented. Each synthetic person has stable traits; each
session adds day-to-day variation, a random light source and sensor noise.
The numbers produced downstream therefore reflect these assumptions and say
nothing about real people.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image

from . import colour

IMG_SIZE = 256
BACKGROUND_LINEAR = 0.18
OBJECT_CENTRE = (128, 165)  # x, y
PULSE_RATE_HZ = 256
PULSE_SECONDS = 30


@dataclass(frozen=True)
class Person:
    """Stable traits of one synthetic person."""

    pid: int
    tongue_lab: tuple[float, float, float]
    coating_fraction: float
    tongue_half_width: float
    tongue_half_height: float
    face_lab: tuple[float, float, float]
    heart_rate: float
    rate_variability: float
    systolic_width: float
    notch_delay: float
    notch_amplitude: float
    pulse_amplitude: float


def _rng(*key: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(list(key)))


def make_person(pid: int, seed: int = 0) -> Person:
    r = _rng(seed, 1, pid)
    return Person(
        pid=pid,
        tongue_lab=(r.normal(55, 5), r.normal(28, 6), r.normal(14, 4)),
        coating_fraction=float(r.uniform(0.05, 0.55)),
        tongue_half_width=float(r.uniform(42, 60)),
        tongue_half_height=float(r.uniform(52, 72)),
        face_lab=(r.normal(65, 6), r.normal(14, 3), r.normal(18, 4)),
        heart_rate=float(np.clip(r.normal(72, 11), 48, 110)),
        rate_variability=float(r.uniform(0.01, 0.07)),
        systolic_width=float(r.uniform(0.07, 0.12)),
        notch_delay=float(r.uniform(0.28, 0.42)),
        notch_amplitude=float(r.uniform(0.15, 0.55)),
        pulse_amplitude=float(r.uniform(0.6, 1.6)),
    )


# ---------------------------------------------------------------- images


def _scene_with_card() -> np.ndarray:
    scene = np.full((IMG_SIZE, IMG_SIZE, 3), BACKGROUND_LINEAR)
    for i, patch in enumerate(colour.CARD_LINEAR):
        x0, y0, x1, y1 = colour.patch_box(i)
        scene[y0:y1, x0:x1] = patch
    return scene


def _camera(scene: np.ndarray, r: np.random.Generator) -> np.ndarray:
    """Apply a random light source, exposure and sensor noise; return 8-bit sRGB."""
    warmth = r.uniform(-0.15, 0.15)
    gains = np.array([1 + warmth, 1 + r.uniform(-0.04, 0.04), 1 - warmth])
    exposure = r.uniform(0.75, 0.95)
    offset = r.uniform(0.0, 0.01, size=3)
    seen = scene * gains * exposure + offset
    seen = seen + r.normal(0, 0.004, size=seen.shape)
    return np.round(colour.linear_to_srgb(seen) * 255).astype(np.uint8)


def render_tongue(person: Person, session: int, seed: int = 0) -> np.ndarray:
    """8-bit sRGB tongue image with a colour card, shape (256, 256, 3)."""
    r = _rng(seed, 2, person.pid, session)
    scene = _scene_with_card()
    yy, xx = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE]
    cx, cy = OBJECT_CENTRE
    hw, hh = person.tongue_half_width, person.tongue_half_height
    body = ((xx - cx) / hw) ** 2 + ((yy - cy) / hh) ** 2 <= 1.0
    body_lab = np.array(person.tongue_lab) + r.normal(0, 1.0, size=3)
    scene[body] = colour.lab_to_linear(body_lab)

    # Coating: a whitish layer over the root of the tongue, blended at 70 %.
    fraction = float(np.clip(person.coating_fraction + r.normal(0, 0.03), 0.02, 0.6))
    scale = np.sqrt(fraction)
    coat = ((xx - cx) / (hw * scale)) ** 2 + ((yy - (cy - hh * (1 - scale))) / (hh * scale)) ** 2 <= 1.0
    coat &= body
    coating_colour = colour.lab_to_linear(np.array([88.0, 2.0, 8.0]))
    scene[coat] = 0.3 * scene[coat] + 0.7 * coating_colour
    return _camera(scene, r)


def render_face(person: Person, session: int, seed: int = 0) -> np.ndarray:
    """8-bit sRGB face-patch image with a colour card, shape (256, 256, 3)."""
    r = _rng(seed, 3, person.pid, session)
    scene = _scene_with_card()
    yy, xx = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE]
    cx, cy = OBJECT_CENTRE
    skin = ((xx - cx) / 70.0) ** 2 + ((yy - cy) / 78.0) ** 2 <= 1.0
    skin_lab = np.array(person.face_lab) + r.normal(0, 1.0, size=3)
    scene[skin] = colour.lab_to_linear(skin_lab)
    scene[skin] += r.normal(0, 0.006, size=(int(skin.sum()), 3))  # skin texture
    return _camera(scene, r)


def png_bytes(img: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img, "RGB").save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------- pulse


def render_pulse(person: Person, session: int, seed: int = 0) -> np.ndarray:
    """Synthetic optical pulse signal, float32, 256 Hz for 30 s."""
    r = _rng(seed, 4, person.pid, session)
    n = PULSE_RATE_HZ * PULSE_SECONDS
    t = np.arange(n) / PULSE_RATE_HZ
    rate = person.heart_rate + r.normal(0, 2.5)
    mean_interval = 60.0 / rate
    signal = np.zeros(n)
    beat_start = r.uniform(0, mean_interval)
    while beat_start < PULSE_SECONDS + 1:
        interval = mean_interval * (1 + r.normal(0, person.rate_variability))
        interval = max(interval, 0.35)
        peak = beat_start + 0.18 * interval
        width = person.systolic_width * interval / 0.8
        notch = peak + person.notch_delay * interval
        signal += np.exp(-0.5 * ((t - peak) / width) ** 2)
        signal += person.notch_amplitude * np.exp(-0.5 * ((t - notch) / (1.6 * width)) ** 2)
        beat_start += interval
    signal *= person.pulse_amplitude * (1 + r.normal(0, 0.05))
    signal += 0.25 * np.sin(2 * np.pi * 0.25 * t + r.uniform(0, 6.28))  # breathing drift
    signal += r.normal(0, 0.02, size=n)
    return signal.astype(np.float32)


def npy_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return buf.getvalue()
