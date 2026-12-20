"""Resampling at the participant level. No random split of retellings."""

from collections import Counter

import numpy as np
from scipy.stats import rankdata

B = 10000
P = 99999
SEED = 20261019


def interval(x):
    return np.nanpercentile(x, [2.5, 97.5], axis=0).tolist()


def ranks(x):
    return rankdata(np.round(x, 9), axis=-1)


def center(x):
    return x - x.mean(axis=-1, keepdims=True)


def rho(x, y):
    a, b = center(ranks(x)), center(ranks(y))
    den = np.sqrt((a * a).sum(-1) * (b * b).sum(-1))
    with np.errstate(divide="ignore", invalid="ignore"):
        return (a * b).sum(-1) / den


def partial(x, y, *covariates):
    z = np.column_stack([np.ones(len(x)), *(ranks(v) for v in covariates)])
    v = np.column_stack([ranks(x), ranks(y)])
    residuals = v - z @ np.linalg.lstsq(z, v, rcond=None)[0]
    return np.corrcoef(residuals.T)[0, 1]


def association(x, y, boot, perms):
    r = rho(x, y)
    a, b = center(ranks(x)), center(ranks(y))
    obs = abs(a @ b)
    count = np.count_nonzero(np.abs(np.einsum("ij,j->i", b[perms], a)) >= obs - 1e-10)
    return dict(
        rho=r, ci=interval(rho(x[boot], y[boot])), p=(count + 1) / (len(perms) + 1)
    )


def sign_test(x, scale=72):
    # L is an integer multiple of 100 / 72. Sum counts of all 2**n assignments.
    raw = np.rint(x * scale / 100).astype(int)
    if not np.allclose(raw * 100 / scale, x):
        raise ValueError("Check the grid of the statistic")
    counts = Counter({0: 1})
    for v in raw:
        nxt = Counter()
        for k, m in counts.items():
            nxt[k + v] += m
            nxt[k - v] += m
        counts = nxt
    return sum(m for k, m in counts.items() if abs(k) >= abs(raw.sum())) / 2 ** len(x)


def adjust(ps, method):
    ps = np.asarray(ps)
    ix = ps.argsort()
    n = len(ps)
    if method == "holm":
        a = np.maximum.accumulate(ps[ix] * np.arange(n, 0, -1))
    elif method == "bh":
        a = np.minimum.accumulate((ps[ix] * n / np.arange(1, n + 1))[::-1])[::-1]
    else:
        raise ValueError(method)
    return np.minimum(1, a[np.argsort(ix)])


def compare(y, p, q, rng):
    # The numerator and denominator of micro-F1 are additive across participants.
    def terms(pred):
        return np.column_stack([2 * (y * pred).sum((1, 2)), (y + pred).sum((1, 2))])

    def f(t):
        return t[..., 0] / t[..., 1]

    n = len(y)
    a, b = terms(p), terms(q)
    diff = f(a.sum(0)) - f(b.sum(0))
    swaps = (np.arange(1 << n)[:, None] >> np.arange(n)) & 1
    change = swaps @ (b - a)
    null = f(a.sum(0) + change) - f(b.sum(0) - change)
    resample = rng.integers(n, size=(B, n))
    fa, fb = f(a[resample].sum(1)), f(b[resample].sum(1))
    return dict(
        gain=diff,
        ci=interval(fa - fb),
        p=float((abs(null) >= abs(diff) - 1e-12).mean()),
        f1_ci=interval(fa),
        n=n,
    )
