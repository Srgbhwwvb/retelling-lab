import itertools
import json
import os
import unittest
from pathlib import Path

import numpy as np
from scipy import stats

from app import process, review_page
from corpus import DEV, order, read
from features import NAMES, dynamics, lexical, scenes
from rules import detect
from statistics_lab import adjust, compare, rho, sign_test


class UnitTests(unittest.TestCase):
    def test_numeric_example(self):
        d = process(json.loads(Path("example.json").read_text()))
        self.assertEqual(list(d["counts"]), [18, 11, 15, 12])
        self.assertAlmostEqual(d["loss"], 200 / 9)
        self.assertEqual(list(d["gone"]), [7, 1, 5])
        self.assertAlmostEqual(d["loss"], d["missing"] - d["added"])

    def test_length(self):
        for a in [[], ["я"] * 3, ["я"] * 5, ["я", "я", "я", "..."]]:
            with self.assertRaises(ValueError):
                process(a)

    def test_equal_but_different(self):
        b = np.eye(24)[:4]
        d = dynamics(b)
        self.assertAlmostEqual(d["loss"], 0)
        self.assertAlmostEqual(d["turnover"], 200 / 24)
        self.assertEqual(d["gone"].tolist(), [1] * 3)

    def test_recovery(self):
        b = np.zeros((4, 24))
        b[[0, 2, 3], 0] = 1
        self.assertAlmostEqual(dynamics(b)["loss"], 100 / 72)
        self.assertEqual(dynamics(b)["end"], 0)
        self.assertLess(dynamics(1 - b)["loss"], 0)

    def test_full_and_empty(self):
        for a in [np.ones((4, 24)), np.zeros((4, 24))]:
            self.assertEqual(dynamics(a)["loss"], 0)
            self.assertEqual(dynamics(a)["turnover"], 0)
        with self.assertRaises(ValueError):
            dynamics(np.full((4, 24), 2))

    def test_role(self):
        self.assertFalse(detect("Утром отец снял повязку с сына.")[17])
        self.assertTrue(detect("Утром юноша снял повязку с глаз.")[17])
        self.assertFalse(detect("Юноша не снял повязку.")[17])

    def test_windows(self):
        self.assertFalse(detect("Темной ночью он завязал глаза.")[7])
        self.assertTrue(detect("На глазах была чёрная повязка.")[7])
        self.assertFalse(detect("Это был смелый поступок.")[14])
        self.assertTrue(detect("Он услышал шаги.")[14])

    def test_scene_templates(self):
        z = np.zeros(24)
        z[[4, 5, 12, 14, 20]] = 1
        self.assertEqual(scenes(z).tolist(), [0, 0, 0, 1, 0, 0])
        z[[6, 21]] = 1
        self.assertEqual(scenes(z).tolist(), [0, 1, 0, 1, 0, 1])

    def test_spearman(self):
        x = [0, 5, 5, 7, 10, 10]
        y = [1, 4, 0, 2, 3, 3]
        self.assertAlmostEqual(rho(x, y), stats.spearmanr(x, y).statistic)

    def test_sign_test(self):
        x = np.array([1, -3, 3, 0, 1, 1]) * 100 / 72
        all_sums = [
            abs(np.dot(x, s)) for s in itertools.product([-1, 1], repeat=len(x))
        ]
        self.assertAlmostEqual(
            sign_test(x), np.mean(np.array(all_sums) >= abs(x.sum()) - 1e-8)
        )

    def test_adjustment(self):
        ps = [0.04, 0.001, 0.02, 0.59]
        np.testing.assert_allclose(adjust(ps, "holm"), [0.08, 0.004, 0.06, 0.59])
        np.testing.assert_allclose(adjust(ps, "bh"), stats.false_discovery_control(ps))

    def test_cluster_exchange(self):
        y = np.ones((5, 4, 24), int)
        p = compare(y, y, np.zeros_like(y), np.random.default_rng(42))
        self.assertEqual(p["p"], 2 / 32)
        self.assertEqual(p["gain"], 1.0)

    def test_rouge(self):
        a, b = lexical("лес лес зверь", "лес лес лес")
        self.assertAlmostEqual(a[1], 2 / 3)
        self.assertEqual(len(b), 24)

    def test_disjoint(self):
        a, b = map(lambda d: set(order(22, d)), [True, False])
        self.assertEqual(len(a | b), 88)
        self.assertFalse({i for i, j in a} & {i for i, j in b})
        self.assertEqual(len(DEV), 10)

    def test_safe_html(self):
        attack = "</script><script>alert(1)</script>"
        html = review_page([{"texts": [attack]}], attack)
        self.assertNotIn(attack, html)

    def test_explanation(self):
        seq = json.loads(Path("example.json").read_text())
        for s in seq:
            self.assertEqual([int(bool(x)) for x in detect(s, True)], detect(s))

    @unittest.skipUnless(os.getenv("COURSE_DOCX"), "Private DOCX not provided")
    def test_course(self):
        source, texts, clinic, a = read(os.environ["COURSE_DOCX"])
        self.assertEqual(
            [a[k] for k in ["chains", "matched", "multipart", "distinct"]],
            [22, 21, 5, 88],
        )
        self.assertEqual(detect(source), [1] * 24)
        self.assertEqual(sum(v is None for v in clinic), 1)
        self.assertEqual(len(set(NAMES)), 24)
        self.assertTrue(all(len(seq) == 4 for seq in texts))
