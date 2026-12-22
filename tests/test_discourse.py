"""Public checks using invented inputs, including weighted refits and controls."""

import itertools
import json
import unittest
from hashlib import sha256
from pathlib import Path

import numpy as np

from coherence import MEASURES, blocks, measure, unit
from discourse_study import ridge_loo, summaries
from features import words


class DiscourseTests(unittest.TestCase):
    def test_partition(self):
        for size in range(24, 240):
            s = " ".join(map(str, range(size)))
            for width in (12, 16):
                chunks = blocks(s, width)
                self.assertEqual(" ".join(chunks), s)
                sizes = [len(words(c)) for c in chunks]
                self.assertGreaterEqual(len(sizes), 3)
                self.assertGreaterEqual(min(sizes), 8)
                self.assertLessEqual(max(sizes) - min(sizes), 1)

    def test_short(self):
        self.assertEqual(blocks("мальчик " * 23), [])
        with self.assertRaises(ValueError):
            measure(np.eye(2), np.eye(2))

    def test_expected_shuffle(self):
        v = unit(np.random.default_rng(16).normal(size=(5, 6)))
        proto = np.eye(6)
        items = [
            measure(v[list(idx)], proto) for idx in itertools.permutations(range(5))
        ]
        for k in ("local", "progression"):
            self.assertAlmostEqual(np.mean([d[k] for d in items]), 0)
            self.assertAlmostEqual(
                items[0][k], items[-1][k] * (1 if k == "local" else -1)
            )
        self.assertAlmostEqual(np.std([d["topic"] for d in items]), 0)
        np.testing.assert_allclose(items[0]["weights"].sum(1), 1)

    def test_identical_and_ordered(self):
        p = np.eye(6)
        same = measure(p[[1, 1, 1]], p)
        self.assertAlmostEqual(same["topic"], 1)
        self.assertAlmostEqual(same["local"], 0)
        self.assertAlmostEqual(same["progression"], 0)
        self.assertGreater(measure(p, p)["progression"], 0.99)
        self.assertLess(measure(p[::-1], p)["progression"], -0.99)

    def test_duplicate_exclusion_and_standardization(self):
        rng = np.random.default_rng(120)
        x = rng.normal(size=(8, 5)) * [2, 0.01, 400, 0.0001, 0] + [1, 2, 40, 0, 9]
        y = rng.normal(size=8)
        counts = np.array([[1] * 8, [3, 1, 0, 0, 2, 1, 0, 1]])
        actual = ridge_loo(x, y, counts)
        for k, row in enumerate(counts):
            for i in range(len(x)):
                index = np.repeat(np.arange(len(x)), row)
                train = index[index != i]
                a = x[train]
                scale = a.std(axis=0)
                scale[scale == 0] = 1
                z = (x - a.mean(axis=0)) / scale
                b = z[train]
                target = y[train]
                beta = np.linalg.solve(
                    b.T @ b + len(b) * np.eye(b.shape[1]),
                    b.T @ (target - target.mean()),
                )
                expected = target.mean() + z[i] @ beta
                self.assertAlmostEqual(expected, actual[k, i], places=8)
        y[0] += 100
        np.testing.assert_allclose(actual[:, 0], ridge_loo(x, y, counts)[:, 0])

    def test_invalid_refit(self):
        with self.assertRaises(ValueError):
            ridge_loo(np.ones((3, 2)), np.ones(3), [[0, 3, 0]])

    def test_example_integrity(self):
        fixture = json.loads(Path("results/demo_discourse.json").read_text())
        data = Path("example.json").read_bytes()
        self.assertEqual(fixture["example_sha256"], sha256(data).hexdigest())
        for s, v in zip(json.loads(data), fixture["scores"], strict=True):
            self.assertEqual(sum(v["sizes"]), len(words(s)))
            weights = np.array(v["weights"])
            self.assertEqual(weights.shape, (len(blocks(s)), 6))
            np.testing.assert_allclose(weights.sum(1), 1)
            np.testing.assert_equal(weights.argmax(1), v["closest"])
            self.assertAlmostEqual(np.mean(v["similarity"]), v["topic"])

    def test_aggregate_consistency(self):
        r = json.loads(Path("results/discourse.json").read_text())
        self.assertEqual(len(r["clinical"]["tests"]), 6)
        self.assertEqual(len(r["contrasts"]), 6)
        self.assertEqual(r["n"] * 4, r["reversal_checks"])
        for k in MEASURES:
            x = np.array([r["means"][k]])
            self.assertAlmostEqual(
                summaries(x)["change"][0], r["contrasts"][k + "_change"]["mean"]
            )
        for k in ("primary", "automatic"):
            for name in ("carry", "basic"):
                row = r[k][name]
                self.assertEqual(row["better"] + row["worse"] + row["equal"], r["n"])
                self.assertAlmostEqual(
                    r[k]["full"]["mae"] - row["mae"], row["full_minus_baseline"]
                )
            self.assertEqual(
                r[k]["recommend_full"],
                all(r[k][b]["simultaneous"][1] < 0 for b in ("basic", "carry")),
            )
