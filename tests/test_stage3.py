"""Public checks for event relations, curve fitting and time weights."""

import json
import unittest
from pathlib import Path

import numpy as np

from app import process
from features import scenes
from refined import detect
from relations import conflicts, guarded
from scene_nli import items
from scene_pairs import KNOWN, PAIRS
from scene_study import extra_controls, variants
from time_study import SHAPES, TIMES, area_loss, forecast


class SceneTests(unittest.TestCase):
    def test_known(self):
        self.assertEqual([scenes(detect(t))[1] for t in KNOWN], [1, 1])
        self.assertEqual([guarded(t)[1] for t in KNOWN], [1, 0])
        self.assertEqual([conflicts(t)[1] for t in KNOWN], [0, 1])

    def test_conflicts_do_not_rewrite_details(self):
        seq = [KNOWN[0], KNOWN[1], KNOWN[0], KNOWN[1]]
        obj = process(seq)
        for i, s in enumerate(seq):
            np.testing.assert_equal(obj["bits"][i], detect(s))
            self.assertEqual(obj["observations"][i]["conflicts"][1], i % 2)
        self.assertEqual(len(obj["observations"][0]["local_scenes"]), 6)

    def test_controls(self):
        self.assertEqual(sum(map(len, PAIRS)), 36)
        self.assertEqual(len(items([["А"] * 4])), 98)
        report = json.loads(Path("results/semantics.json").read_text())
        extra = extra_controls()
        for key in ["rules", "relations"]:
            self.assertEqual(
                int(extra[key]["pairs"]), report["extra_controls"][key]["pairs"]
            )
        self.assertGreater(extra["relations"]["pairs"], extra["rules"]["pairs"])

    def test_entailment(self):
        preds = variants(np.array([1, 1, 1]), np.zeros(3), np.eye(3))
        np.testing.assert_equal(preds["strict"], [1, 0, 0])
        np.testing.assert_equal(preds["veto"], [1, 1, 0])


class TimeTests(unittest.TestCase):
    def test_area_weights(self):
        self.assertAlmostEqual(area_loss([80, 80, 80, 80]), 0)
        self.assertAlmostEqual(area_loss(90 - TIMES), 24)
        np.testing.assert_allclose(
            area_loss(np.eye(4)), np.array([143, -6, -71, -66]) / 144
        )
        with self.assertRaises(ValueError):
            area_loss([1, 2, 3])

    def test_no_access_to_final(self):
        with self.assertRaises(ValueError):
            forecast(np.ones((22, 4)), "exponential")
        for key, shapes in SHAPES.items():
            shape = shapes[len(shapes) // 2]
            y = np.arange(60.0, 65.0)[:, None] - shape
            p, _ = forecast(y[:, :3], key)
            np.testing.assert_allclose(p[0], y[:, 3], atol=1e-8)

    def test_boundary(self):
        a = np.array([[40, 44, 47], [25, 35, 38], [77, 78, 79]])
        for key in SHAPES:
            p, grid = forecast(a, key)
            np.testing.assert_allclose(p[0], a.mean(1))
            self.assertTrue((grid == -1).all())

    def test_all_replicates_excluded(self):
        x = np.array([[70, 50, 45], [55, 52, 48], [80, 78, 70], [75, 68, 73]], float)
        w = np.array([[4, 2, 1, 1], [1, 2, 1, 1]])
        for key in SHAPES:
            pred, _ = forecast(x, key, w)
            self.assertAlmostEqual(pred[0, 0], pred[1, 0])
            self.assertTrue(np.all((pred >= 0) & (pred <= 100)))

    def test_against_weighted_least_squares(self):
        x = np.array([[62, 58, 56], [50, 44, 48], [73, 69, 67], [91, 89, 82]], float)
        w = np.array([[2, 1, 3, 2]])
        for key, fs in SHAPES.items():
            p, _ = forecast(x, key, w)
            for i in range(len(x)):
                others = np.delete(
                    np.repeat(x, w[0], axis=0),
                    np.flatnonzero(np.repeat(np.arange(len(x)), w[0]) == i),
                    axis=0,
                )
                c = others - others.mean(1, keepdims=True)
                fits = []
                for curve in fs:
                    q = curve - curve[:3].mean()
                    v = np.tile(q[:3], len(others))
                    b = max(
                        0.0, np.linalg.lstsq(v[:, None], -c.ravel(), rcond=None)[0][0]
                    )
                    fits.append(
                        (
                            np.sum((c.ravel() + b * v) ** 2),
                            np.clip(x[i].mean() - b * q[3], 0, 100),
                        )
                    )
                self.assertAlmostEqual(p[0, i], min(fits)[1], places=7)


if __name__ == "__main__":
    unittest.main()
