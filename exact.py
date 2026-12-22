"""Finite permutation distribution of Spearman's rank statistic with repeated scores."""

import math
from functools import lru_cache

import numpy as np

from statistics_lab import ranks


def doubled(v):
    return (2 * ranks(np.asarray(v)) - len(v) - 1).astype(int)


@lru_cache(maxsize=180)
def distribution(xs, ys):
    """Integer histogram of dot products over the distinct permutations of ys.

    Construct one position at a time. A state records the counts of each clinical
    rank already used. Appending a rank shifts the histogram by x_i*y_j, with
    no multiplicity factor because equal labels are indistinguishable.
    """
    values, limit = np.unique(ys, return_counts=True)
    total = math.factorial(len(ys)) // math.prod(math.factorial(k) for k in limit)
    if total > np.iinfo(np.int64).max or math.prod(int(k) + 1 for k in limit) > 20000:
        raise ValueError("This exact implementation is for small tied samples")
    states = {(0,) * len(limit): np.ones(1, dtype=np.int64)}
    bound = 0
    for v in sorted(xs, key=abs):
        radius = abs(v) * int(np.abs(values).max())
        bound += radius
        new = {}
        for prefix, hist in states.items():
            for j, k in enumerate(prefix):
                if k >= limit[j]:
                    continue
                key = prefix[:j] + (k + 1,) + prefix[j + 1 :]
                if key not in new:
                    new[key] = np.zeros(2 * bound + 1, dtype=np.int64)
                i = radius + int(v * values[j])
                new[key][i : i + len(hist)] += hist
        states = new
    hist = states[tuple(limit)]
    if int(hist.sum()) != total:
        raise ArithmeticError("Permutation count mismatch")
    return hist, bound, total


def exact_p(x, y):
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("Check sample sizes")
    a, b = doubled(x), doubled(y)
    if not a.any() or not b.any():
        raise ValueError("Constant input")
    hist, m, n = distribution(tuple(sorted(map(int, a))), tuple(sorted(map(int, b))))
    obs = abs(int(a @ b))
    return int(hist[np.abs(np.arange(len(hist)) - m) >= obs].sum()) / n
