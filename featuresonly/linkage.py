# SPDX-License-Identifier: Apache-2.0
"""Linkage demonstration on synthetic data.

Question: given the features of one person from a new session, can an attacker
find that person among everyone's features from an earlier session?

This is a first, simple attack (nearest neighbour) on invented data. Its
numbers show that the experiment runs end to end; they are not evidence about
real people.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from . import features


def load_records(features_dir: Path) -> dict[tuple[str, str], dict[str, dict[str, float]]]:
    """Read feature records into {(person, session): {modality: features}}."""
    table: dict[tuple[str, str], dict[str, dict[str, float]]] = {}
    for path in sorted(Path(features_dir).glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        person, session, modality = record["record"].split("_")
        table.setdefault((person, session), {})[modality] = record["features"]
    return table


def _vector(by_modality: dict[str, dict[str, float]], keys: list[tuple[str, str]]) -> list[float]:
    return [by_modality[m][k] for m, k in keys]


def nearest_neighbour_accuracy(gallery: np.ndarray, probe: np.ndarray) -> float:
    """Share of probe rows whose nearest gallery row (after scaling) is the same person."""
    mean, std = gallery.mean(axis=0), gallery.std(axis=0) + 1e-9
    g, p = (gallery - mean) / std, (probe - mean) / std
    distances = ((p[:, None, :] - g[None, :, :]) ** 2).sum(axis=2)
    return float(np.mean(distances.argmin(axis=1) == np.arange(len(p))))


def category_accuracy(gallery: list[tuple], probe: list[tuple]) -> float:
    """Expected success of an attacker who picks at random among exact category matches."""
    counts = Counter(gallery)
    return float(np.mean([1.0 / counts[p] if p == g else 0.0 for g, p in zip(gallery, probe)]))


def entropy_bits(items: list[tuple]) -> float:
    counts = Counter(items)
    total = sum(counts.values())
    return -sum(c / total * math.log2(c / total) for c in counts.values())


def evaluate(table: dict, sessions: tuple[str, str] = ("s0", "s1")) -> dict:
    """Linkage accuracy for full numeric features, by modality and combined, and for categories."""
    people = sorted({p for p, s in table if s == sessions[0]} & {p for p, s in table if s == sessions[1]})
    first = [table[(p, sessions[0])] for p in people]
    second = [table[(p, sessions[1])] for p in people]
    result: dict = {"people": len(people), "chance": 1.0 / len(people), "numeric": {}}

    groups = {m: [(m, k) for k in features.NUMERIC_KEYS[m]] for m in features.NUMERIC_KEYS}
    groups["all"] = [pair for m in features.NUMERIC_KEYS for pair in groups[m]]
    groups["colour_only"] = [pair for pair in groups["all"] if pair[1] in features.COLOUR_KEYS]
    for name, keys in groups.items():
        g = np.array([_vector(r, keys) for r in first])
        p = np.array([_vector(r, keys) for r in second])
        result["numeric"][name] = nearest_neighbour_accuracy(g, p)

    def categories(record: dict) -> tuple:
        merged: dict[str, str] = {}
        for modality in features.NUMERIC_KEYS:
            merged.update(features.coarsen(modality, record[modality]))
        return tuple(sorted(merged.items()))

    g_cat, p_cat = [categories(r) for r in first], [categories(r) for r in second]
    result["categories"] = {
        "accuracy": category_accuracy(g_cat, p_cat),
        "distinct_combinations": len(set(g_cat)),
        "entropy_bits": entropy_bits(g_cat),
        "max_bits": math.log2(len(people)),
    }
    return result
