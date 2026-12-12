# SPDX-License-Identifier: Apache-2.0
"""Retention test: after extract-and-forget, is any trace of the raw recordings left?

The test plants canary recordings that carry unique random markers, runs the
pipeline, and then searches the workspace. It reports a finding when

  * a raw file is still in the inbox,
  * any file contains bytes of a canary file or of a canary marker,
  * any file other than a feature record exists, or decodes as an image or array,
  * a feature record is larger or richer than a short list of numbers.

It is also run against deliberately faulty pipelines, which it must catch.
"""

from __future__ import annotations

import io
import json
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from . import pipeline, synth

MAX_RECORD_BYTES = 2048
MAX_FEATURES = 32
_WINDOW = 24
_WINDOWS_PER_FILE = 64


@dataclass
class Canary:
    name: str
    file_bytes: bytes
    marker: bytes  # decoded content that should never reappear

    def needles(self) -> list[bytes]:
        body = self.file_bytes[64:]  # skip the common file header
        step = max(1, (len(body) - _WINDOW) // _WINDOWS_PER_FILE)
        windows = [body[i : i + _WINDOW] for i in range(0, len(body) - _WINDOW, step)][:_WINDOWS_PER_FILE]
        return windows + [self.marker]


@dataclass
class Report:
    label: str
    findings: list[str] = field(default_factory=list)
    files_scanned: int = 0

    @property
    def clean(self) -> bool:
        return not self.findings


def make_canaries(seed: int = 0) -> list[Canary]:
    """One tongue image, one face image and one pulse signal, each with a random marker."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 99]))
    person = synth.make_person(999_999, seed)
    canaries = []
    for modality, render in (("tongue", synth.render_tongue), ("face", synth.render_face)):
        img = render(person, 0, seed).copy()
        block = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
        img[100:132, 200:232] = block  # inside the picture, clear of the background corners
        canaries.append(Canary(f"canary_s0_{modality}.png", synth.png_bytes(img), block[0].tobytes()))
    signal = synth.render_pulse(person, 0, seed).copy()
    marker = rng.normal(0, 0.01, size=64).astype(np.float32)
    signal[-64:] += marker
    canaries.append(Canary("canary_s0_pulse.npy", synth.npy_bytes(signal), signal[-64:].tobytes()))
    return canaries


def _check_record(path: Path, data: bytes) -> list[str]:
    problems = []
    if len(data) > MAX_RECORD_BYTES:
        problems.append(f"{path.name}: feature record is {len(data)} bytes, limit {MAX_RECORD_BYTES}")
    try:
        record = json.loads(data)
    except ValueError:
        return problems + [f"{path.name}: feature record is not valid JSON"]
    if set(record) != {"record", "modality", "features"}:
        problems.append(f"{path.name}: unexpected fields {sorted(set(record) - {'record', 'modality', 'features'})}")
    feats = record.get("features", {})
    if not isinstance(feats, dict) or len(feats) > MAX_FEATURES:
        problems.append(f"{path.name}: features must be a short list of named numbers")
    elif not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in feats.values()):
        problems.append(f"{path.name}: a feature is not a single number")
    return problems


def scan(workspace: Path, canaries: list[Canary], features_dir: Path, inbox: Path, since: float) -> Report:
    """Search the workspace, and new files in the system temp folder, for traces."""
    report = Report(label="")
    needles = [(c.name, n) for c in canaries for n in c.needles()]
    markers = [(c.name, c.marker) for c in canaries]

    temp_root = Path(tempfile.gettempdir())
    temp_files = []
    if workspace not in temp_root.parents and temp_root != workspace:
        for p in temp_root.rglob("*"):
            try:
                if p.is_file() and p.stat().st_mtime >= since and workspace not in p.parents:
                    temp_files.append(p)
            except OSError:
                continue

    for path in sorted(p for p in workspace.rglob("*") if p.is_file()) + temp_files:
        try:
            if path.stat().st_size > 50_000_000:
                continue
            data = path.read_bytes()
        except OSError:
            continue
        report.files_scanned += 1
        in_workspace = workspace in path.parents
        shown = path.relative_to(workspace) if in_workspace else path

        if in_workspace and inbox in path.parents:
            report.findings.append(f"{shown}: raw recording still in the inbox")
        hit = next((name for name, needle in needles if needle in data), None)
        if hit:
            report.findings.append(f"{shown}: contains bytes of {hit}")
        if not in_workspace:
            continue

        is_record = features_dir in path.parents and path.suffix == ".json"
        if is_record:
            report.findings.extend(_check_record(path, data))
            continue
        report.findings.append(f"{shown}: unexpected file outside the feature records")
        try:
            with Image.open(io.BytesIO(data)) as img:
                pixels = np.asarray(img.convert("RGB")).tobytes()
            report.findings.append(f"{shown}: decodes as an image")
            hit = next((name for name, marker in markers if marker in pixels), None)
            if hit:
                report.findings.append(f"{shown}: decoded pixels contain the marker of {hit}")
        except Exception:
            pass
        try:
            np.load(io.BytesIO(data), allow_pickle=False)
            report.findings.append(f"{shown}: decodes as a numeric array")
        except Exception:
            pass
    return report


def run(workspace: Path, leak: str | None = None, seed: int = 0) -> Report:
    """Plant canaries, run the pipeline, scan. `leak` selects a deliberately faulty pipeline."""
    workspace = Path(workspace).resolve()
    if workspace.exists():
        shutil.rmtree(workspace)
    inbox, features_dir = workspace / "inbox", workspace / "features"
    inbox.mkdir(parents=True)
    canaries = make_canaries(seed)
    started = time.time() - 1.0
    for canary in canaries:
        (inbox / canary.name).write_bytes(canary.file_bytes)
    pipeline.process_inbox(inbox, features_dir, leak=leak)
    report = scan(workspace, canaries, features_dir, inbox, started)
    report.label = "clean pipeline" if leak is None else f"faulty pipeline: {leak}"
    return report


def run_all(workspace: Path, seed: int = 0) -> dict:
    """Run the clean pipeline and every deliberately faulty one.

    The test passes when the clean pipeline leaves no finding and every
    faulty pipeline is caught.
    """
    workspace = Path(workspace)
    clean = run(workspace / "clean", None, seed)
    faulty = [run(workspace / f"leak_{mode}", mode, seed) for mode in pipeline.LEAK_MODES]
    return {
        "passed": clean.clean and all(not r.clean for r in faulty),
        "clean": {"findings": clean.findings, "files_scanned": clean.files_scanned},
        "faulty": {r.label: {"caught": not r.clean, "findings": r.findings} for r in faulty},
    }
