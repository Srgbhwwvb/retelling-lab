"""Exploratory simulation. Oracle edits are a ceiling, not observed human performance."""

import sys
from pathlib import Path

import numpy as np

from corpus import DEV, labels, read
from features import dynamics
from rules import detect
from statistics_lab import SEED, B, interval
from study import STORE, write


def simulate(path):
    _, texts, *_ = read(path)
    y = np.array(labels(texts, STORE, False)).reshape(-1, 4, 24)
    p = np.array(
        [[detect(t) for t in seq] for i, seq in enumerate(texts, 1) if i not in DEV]
    )

    def delta(v):
        return np.round(dynamics(v)["loss"], 8)

    gold = delta(y)
    rng = np.random.default_rng(SEED)
    boot = rng.integers(len(y), size=(B, len(y)))

    def measures(pred):
        estimate = delta(pred)
        good = np.sign(estimate) == np.sign(gold)
        err = abs(estimate - gold)
        return err, good

    base, _ = measures(p)

    def strategy(mask):
        pred = np.where(mask, y, p)
        err, good = measures(pred)
        return dict(
            checks=int(mask.sum()),
            fixed=int(((y != p) & mask).sum()),
            mae=err.mean(),
            gain_ci=interval((base - err)[boot].mean(1)),
            matches=int(good.sum()),
        )

    flip = np.broadcast_to(p.min(1, keepdims=True) != p.max(1, keepdims=True), p.shape)
    start = np.zeros_like(p, dtype=bool)
    start[:, 0] = True
    result = dict(
        automatic=strategy(start & False),
        start=strategy(start),
        changed=strategy(flip),
        both=strategy(flip | start),
    )
    # Uniformly random positions within each chain at the same per-participant budget.
    for name, mask in [("random_changed", flip), ("random_start", start)]:
        k = mask.sum((1, 2))
        err, good = [], []
        for _ in range(50):
            draws = rng.random((100, len(y), 96)).argsort(-1) < k[None, :, None]
            a, b = measures(np.where(draws.reshape(100, *p.shape), y, p))
            err.extend(a.mean(1))
            good.extend(b.sum(1))
        result[name] = dict(mae=np.mean(err), matches=np.mean(good))
    result["band"] = []
    for margin in [0, 1, 2]:
        selected = abs(delta(p)) > margin * 100 / 24 + 1e-7
        result["band"].append(
            [margin, int(selected.sum()), int(measures(p)[1][selected].sum())]
        )
    result["matrix"] = [
        [
            int(((np.sign(delta(p)) == i) & (np.sign(gold) == j)).sum())
            for j in [-1, 0, 1]
        ]
        for i in [-1, 0, 1]
    ]
    print(result)
    write(Path("results"), "review.json", result)


if __name__ == "__main__":
    simulate(sys.argv[1])
