# SPDX-License-Identifier: Apache-2.0
"""Extract-and-forget: turn one raw recording into a small feature record, then delete it.

In this command-line version a raw recording is a file in an inbox folder,
standing in for a camera frame or a watch signal. The file is read into memory
once, never copied or re-encoded, and deleted after its features are written.
"""

from __future__ import annotations

import base64
import io
import json
import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from . import features

MODALITIES = ("tongue", "face", "pulse")
LEAK_MODES = ("copy", "thumbnail", "embed")  # deliberate faults, used to test the retention test


def modality_of(path: Path) -> str:
    """Raw files are named <record>_<modality>.<ext>, for example p0003_s1_tongue.png."""
    modality = path.stem.rsplit("_", 1)[-1]
    if modality not in MODALITIES:
        raise ValueError(f"cannot tell modality from file name: {path.name}")
    return modality


def secure_delete(path: Path) -> None:
    """Overwrite a file with random bytes, then remove it.

    Overwriting is best effort: flash storage and copy-on-write or journalling
    file systems may keep old blocks. The retention test checks what can be
    checked from inside the file system; it cannot see below it.
    """
    size = path.stat().st_size
    with open(path, "r+b") as handle:
        handle.write(os.urandom(size))
        handle.flush()
        os.fsync(handle.fileno())
    path.unlink()


def extract_bytes(raw: bytes, modality: str, correct: bool = True) -> dict[str, float]:
    """Compute features from the bytes of one raw recording, entirely in memory."""
    if modality == "pulse":
        signal = np.load(io.BytesIO(raw), allow_pickle=False)
        return features.pulse_features(signal)
    with Image.open(io.BytesIO(raw)) as img:
        pixels = np.asarray(img.convert("RGB"))
    if modality == "tongue":
        return features.tongue_features(pixels, correct=correct)
    return features.face_features(pixels, correct=correct)


def extract_and_forget(raw_path: Path, out_dir: Path, correct: bool = True, leak: str | None = None) -> Path:
    """Process one raw file: write <stem>.json to out_dir and delete the raw file.

    `leak` switches on a deliberate fault so that the retention test can be
    shown to catch it. It must never be set in normal use.
    """
    raw_path, out_dir = Path(raw_path), Path(out_dir)
    modality = modality_of(raw_path)
    raw = raw_path.read_bytes()
    record = {
        "record": raw_path.stem,
        "modality": modality,
        "features": {k: round(v, 4) for k, v in extract_bytes(raw, modality, correct).items()},
    }

    if leak == "copy":
        cache = out_dir.parent / "cache"
        cache.mkdir(exist_ok=True)
        shutil.copyfile(raw_path, cache / raw_path.name)
    elif leak == "thumbnail" and modality != "pulse":
        cache = out_dir.parent / "cache"
        cache.mkdir(exist_ok=True)
        with Image.open(io.BytesIO(raw)) as img:
            img.convert("RGB").resize((64, 64)).save(cache / f"{raw_path.stem}_preview.jpg", quality=80)
    elif leak == "embed":
        record["debug"] = base64.b64encode(raw).decode("ascii")
    elif leak is not None and leak not in LEAK_MODES:
        raise ValueError(f"unknown leak mode: {leak}")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{raw_path.stem}.json"
    out_path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    del raw
    secure_delete(raw_path)
    return out_path


def process_inbox(inbox: Path, out_dir: Path, correct: bool = True, leak: str | None = None) -> list[Path]:
    """Run extract-and-forget on every raw file in the inbox."""
    return [extract_and_forget(p, out_dir, correct, leak) for p in sorted(Path(inbox).iterdir()) if p.is_file()]
