# SPDX-License-Identifier: Apache-2.0
"""Unit tests. Run with: python -m unittest discover -s tests"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from featuresonly import colour, features, linkage, pipeline, retention, synth


class ColourTests(unittest.TestCase):
    def test_lab_round_trip(self):
        rng = np.random.default_rng(1)
        lin = rng.uniform(0.02, 0.98, size=(50, 3))
        back = colour.lab_to_linear(colour.linear_to_lab(lin))
        self.assertLess(np.abs(back - lin).max(), 1e-9)

    def test_white_is_L100(self):
        lab = colour.linear_to_lab(np.array([1.0, 1.0, 1.0]))
        self.assertAlmostEqual(lab[0], 100.0, places=3)
        self.assertLess(abs(lab[1]) + abs(lab[2]), 0.01)

    def test_correction_reduces_card_error(self):
        person = synth.make_person(3)
        for session in range(5):
            img = synth.render_tongue(person, session)
            lin = colour.srgb_to_linear(img / 255.0)
            _, before, after = colour.correct_image(lin)
            self.assertLess(after, 1.0)
            self.assertLess(after, before)

    def test_correction_recovers_true_tongue_colour(self):
        person = synth.make_person(5)
        corrected = features.tongue_features(synth.render_tongue(person, 0), correct=True)
        truth = np.array(person.tongue_lab)
        got = np.array([corrected["body_L"], corrected["body_a"], corrected["body_b"]])
        self.assertLess(float(colour.delta_e(got, truth)), 4.0)  # includes day-to-day variation


class FeatureTests(unittest.TestCase):
    def test_heart_rate_close_to_truth(self):
        for pid in range(10):
            person = synth.make_person(pid)
            f = features.pulse_features(synth.render_pulse(person, 0))
            self.assertLess(abs(f["heart_rate"] - person.heart_rate), 8.0)

    def test_coating_fraction_tracks_truth(self):
        people = [synth.make_person(pid) for pid in range(30)]
        truth = [p.coating_fraction for p in people]
        measured = [features.tongue_features(synth.render_tongue(p, 0))["coating_fraction"] for p in people]
        self.assertGreater(np.corrcoef(truth, measured)[0, 1], 0.9)

    def test_coarsen_returns_labels(self):
        person = synth.make_person(1)
        f = features.tongue_features(synth.render_tongue(person, 0))
        self.assertEqual(set(features.coarsen("tongue", f)), {"tongue_colour", "coating"})

    def test_synthesis_is_deterministic(self):
        person = synth.make_person(2)
        self.assertEqual(synth.png_bytes(synth.render_face(person, 1)), synth.png_bytes(synth.render_face(person, 1)))


class PipelineTests(unittest.TestCase):
    def test_extract_and_forget_deletes_raw_and_writes_small_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            inbox, out = Path(tmp) / "inbox", Path(tmp) / "features"
            inbox.mkdir()
            raw = inbox / "p0001_s0_tongue.png"
            raw.write_bytes(synth.png_bytes(synth.render_tongue(synth.make_person(1), 0)))
            record_path = pipeline.extract_and_forget(raw, out)
            self.assertFalse(raw.exists())
            self.assertLess(record_path.stat().st_size, retention.MAX_RECORD_BYTES)
            record = json.loads(record_path.read_text())
            self.assertEqual(record["modality"], "tongue")

    def test_unknown_modality_is_rejected(self):
        with self.assertRaises(ValueError):
            pipeline.modality_of(Path("p0001_s0_xray.png"))


class RetentionTests(unittest.TestCase):
    def test_clean_pipeline_leaves_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = retention.run(Path(tmp) / "w")
            self.assertEqual(report.findings, [])

    def test_every_faulty_pipeline_is_caught(self):
        for mode in pipeline.LEAK_MODES:
            with tempfile.TemporaryDirectory() as tmp:
                report = retention.run(Path(tmp) / "w", leak=mode)
                self.assertTrue(report.findings, f"leak mode {mode} was not caught")


class LinkageTests(unittest.TestCase):
    def test_identical_sessions_link_perfectly(self):
        g = np.random.default_rng(0).normal(size=(40, 5))
        self.assertEqual(linkage.nearest_neighbour_accuracy(g, g.copy()), 1.0)

    def test_category_accuracy_shares_credit(self):
        gallery = [("a",), ("a",), ("b",)]
        self.assertAlmostEqual(linkage.category_accuracy(gallery, gallery), (0.5 + 0.5 + 1.0) / 3)


if __name__ == "__main__":
    unittest.main()
