"""Forecast the fourth coverage from the first three. All times are in hours."""

import argparse
from pathlib import Path

import numpy as np

from corpus import read
from evaluate_change import extract, targets
from refined import detect
from statistics_lab import SEED, B, interval
from study import write

TIMES = np.array([0.0, 2.0 / 3, 4.0, 48.0])
RATES = np.array([0.01, 0.03, 0.1, 0.3, 1.0, 3.0])
SHAPES = {
    "linear": TIMES[None, :],
    "log": np.log1p(TIMES)[None, :],
    "exponential": -np.expm1(-RATES[:, None] * TIMES),
    "power": -np.expm1(-RATES[:, None] * np.log1p(TIMES)),
}


def area_loss(coverage):
    """Mean loss from the start under piecewise-linear interpolation."""
    x = np.asarray(coverage, float)
    if x.shape[-1] != 4:
        raise ValueError("Four measurements required")
    return x[..., 0] - np.sum((x[..., 1:] + x[..., :-1]) * np.diff(TIMES), axis=-1) / (
        2 * TIMES[-1]
    )


def centered_shapes(kind):
    f = SHAPES[kind]
    centered = f - f[:, :3].mean(1, keepdims=True)
    return centered / np.linalg.norm(centered[:, :3], axis=1, keepdims=True)


def forecast(x, kind, counts=None, individual=False):
    """Within-person least squares with a shared nonnegative drop coefficient.

    Rows of counts describe bootstrap multiplicities. At each held-out index
    remove all its copies before fitting. With unit-norm centered predictors,
    the projection is the fitted drop and its square is the SSE reduction.
    """
    x = np.asarray(x, float)
    if x.ndim != 2 or x.shape[1] != 3 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Expected n × 3 early measurements")
    n = len(x)
    f = centered_shapes(kind)
    avg = x.mean(1)
    dots = -(x - avg[:, None]) @ f[:, :3].T
    if individual:
        proj = dots[None, :, :]
    else:
        w = np.ones((1, n)) if counts is None else np.asarray(counts, float)
        if w.ndim != 2 or w.shape[1] != n or np.any(w < 0):
            raise ValueError("Bad resampling weights")
        den = w.sum(1, keepdims=True) - w
        if np.any(den <= 0):
            raise ValueError("At least two distinct people required")
        proj = ((w @ dots)[:, None, :] - w[:, :, None] * dots[None, :, :]) / den[
            :, :, None
        ]
    proj = np.where(proj > 1e-10, proj, 0.0)
    best = proj.argmax(axis=2)
    amplitude = proj.max(axis=2)
    prediction = avg - amplitude * f[best, 3]
    return np.clip(prediction, 0, 100), np.where(amplitude == 0, -1, best)


def metric(p, y, ref):
    err = p - y
    delta = np.abs(err) - abs(ref - y)
    return dict(
        mae=np.mean(abs(err)),
        rmse=np.sqrt(np.mean(err**2)),
        bias=err.mean(),
        delta_mae=delta.mean(),
        better=int((delta < -1e-8).sum()),
        worse=int((delta > 1e-8).sum()),
        equal=int((abs(delta) <= 1e-8).sum()),
    )


def compare(x, y, counts):
    avg = x.mean(1)
    out = {}
    for name, p in [("start", x[:, 0]), ("last", x[:, 2]), ("mean", avg)]:
        out[name] = metric(p, y, avg)
        out[name]["ci"] = interval(counts @ abs(p - y) / len(y))
        out[name]["delta_ci"] = interval(counts @ (abs(p - y) - abs(avg - y)) / len(y))
    for k in SHAPES:
        p, idx = forecast(x, k)
        sim, _ = forecast(x, k, counts)
        diff = (counts * (abs(sim - y) - abs(avg - y))).sum(1) / len(y)
        out[k] = dict(
            **metric(p[0], y, avg),
            ci=interval((counts * abs(sim - y)).sum(1) / len(y)),
            delta_ci=interval(diff),
            simultaneous=np.percentile(diff, [0.625, 99.375]),
            flat=int((idx < 0).sum()),
            grid_counts=[int((idx == j).sum()) for j in range(len(SHAPES[k]))],
            individual=metric(forecast(x, k, individual=True)[0][0], y, avg),
        )
    return out


def analyze(automatic, reference=None):
    n = len(automatic)
    rng = np.random.default_rng(SEED + 48)
    counts = rng.multinomial(n, np.full(n, 1.0 / n), size=B)
    shape = dict(hours=TIMES, grid=RATES, bootstrap=B, n=n)
    for name, c in [("automatic", automatic), ("reference", reference)]:
        if c is None:
            continue
        loss = area_loss(c)
        shape[name] = dict(
            means=c.mean(0),
            area=loss.mean(),
            ci=interval(counts @ loss / n),
            net=(c[:, 0] - c[:, 1:].mean(1)).mean(),
            rise=int((c[:, 3] > c[:, 2]).sum()),
            fall=int((c[:, 3] < c[:, 2]).sum()),
            same=int((c[:, 3] == c[:, 2]).sum()),
        )
    result = dict(
        descriptive=shape, automatic=compare(automatic[:, :3], automatic[:, 3], counts)
    )
    if reference is not None:
        result["primary"] = compare(automatic[:, :3], reference[:, 3], counts)
        result["reference"] = compare(reference[:, :3], reference[:, 3], counts)
        err = abs(area_loss(automatic) - area_loss(reference))
        shape["area_mae"] = err.mean()
        shape["area_mae_ci"] = interval(counts @ err / n)
        shape["area_signs"] = int(
            (
                np.sign(np.round(area_loss(automatic), 8))
                == np.sign(np.round(area_loss(reference), 8))
            ).sum()
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("docx")
    parser.add_argument("--keys", action="store_true")
    args = parser.parse_args()
    texts = read(args.docx)[1]
    observed = extract(texts, detect).mean(-1) * 100
    key = targets(texts)[0].mean(-1) * 100 if args.keys else None
    dest = Path("results" if args.keys else "private")
    dest.mkdir(exist_ok=True, mode=0o700)
    write(dest, "time.json", analyze(observed, key))
    print(dest / "time.json")
