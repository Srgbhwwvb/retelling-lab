"""Public controls with no participant-level fixtures."""

import itertools
import json
import unittest
from pathlib import Path

import numpy as np
from scipy import stats

from app import process
from contrast import stress
from evaluate_change import crossfit, gap, review_cost, steps
from exact import exact_p
from extended import changes, chronology_control, profile, sign_p
from language import events, mattr, order_score, repeats
from refined import detect


class ExtensionTests(unittest.TestCase):
    def test_exact_ties(self):
        for x, y in [
            ([1, 1, 2, 4, 4], [0, 2, 2, 1, 2]),
            ([7, 4, 4, 3], [2, 1, 1, 2]),
            ([1, 2, 3, 4], [1, 2, 3, 4]),
        ]:
            target = abs(stats.spearmanr(x, y).statistic)
            brute = np.mean(
                [
                    abs(stats.spearmanr(x, z).statistic) >= target - 1e-10
                    for z in itertools.permutations(y)
                ]
            )
            self.assertAlmostEqual(exact_p(x, y), brute)
            self.assertAlmostEqual(exact_p(y, x), brute)

    def test_undefined(self):
        with self.assertRaises(ValueError):
            exact_p([1, 1], [0, 1])
        out = process(["Текст"] * 4)
        self.assertIsNone(out["omission"])
        self.assertIsNone(out["stable"])

    def test_omission_vs_volume(self):
        b = np.array([[1, 1, 0], [1, 0, 1], [1, 1, 0], [1, 0, 1]])
        d, s, g = gap(b)
        self.assertAlmostEqual(d, 100 / 3)
        self.assertEqual(s, 50)
        np.testing.assert_equal(g, [50, 0, 50])
        self.assertEqual(np.ptp(b.sum(1)), 0)

    def test_direction(self):
        y = np.array([[[0], [1], [1], [0]]])
        self.assertEqual(steps(y, 1 - y)["f1"], 0)
        self.assertEqual(steps(y, y)["tp"], 2)

    def test_mask(self):
        y = np.zeros((1, 4, 24), int)
        p = y.copy()
        p[0, 2, 3] = 1
        result = review_cost(y, p)
        self.assertEqual(result["both"]["checks"], 27)
        self.assertAlmostEqual(result["changes"]["mae"], 0.0)

    def test_crossfit(self):
        x = np.arange(10, dtype=float)
        y = 2 * x + 3
        y[2] = 100
        self.assertAlmostEqual(crossfit(x, y)[2], 7)

    def test_mixed(self):
        for seq, t, expected in [
            ([1, 2, 2, 1], 1, "flat"),
            ([1, 2, 2, 1], 0, "mixed"),
            ([1, 3, 3, 3], 0, "up"),
            ([3, 2, 2, 0], 1, "down"),
        ]:
            self.assertEqual(profile(seq, t), expected)
        np.testing.assert_equal(changes(np.array([[1.0, 2.0, 3.0, 4.0]])), [2.0])

    def test_permutation(self):
        self.assertEqual(chronology_control(), dict(correct=120, total=120))
        self.assertIsNone(order_score("Только обряд.")["concordance"])

    def test_language(self):
        self.assertAlmostEqual(mattr(["a", "b", "a", "a"], 2), 100 * 2.5 / 3)
        self.assertEqual(repeats("был там был там вчера".split()), 1)
        self.assertEqual(events("Папа снял повязку. Юноша уснул.")[1::10], [1, 1])
        self.assertEqual(sum(events("Отец охранял сына всю ночь.")), 0)

    def test_sign_mc(self):
        signs = np.array(list(itertools.product([-1, 1], repeat=4)))
        self.assertEqual(sign_p(np.ones(4), signs), 3 / 17)
        self.assertEqual(sign_p(np.zeros(4), signs), 1.0)

    def test_contrasts(self):
        self.assertEqual(stress(detect)["correct"], 28)
        for s in json.loads(Path("example.json").read_text()):
            self.assertEqual(detect(s), [int(bool(x)) for x in detect(s, True)])

    def test_multiplicity(self):
        res = json.loads(Path("results/extended.json").read_text())["clinical"]
        cells = [c for row in res["associations"].values() for c in row.values()]
        self.assertEqual(len(cells), 144)
        for k, method in [("q", "bh"), ("q_by", "by")]:
            np.testing.assert_allclose(
                [c[k] for c in cells],
                stats.false_discovery_control([c["p"] for c in cells], method=method),
            )
