"""Exploratory stage IV. Only participant-level aggregates leave this process."""

import argparse
from pathlib import Path

import numpy as np

from coherence import MEASURES, Discourse
from corpus import read
from evaluate_change import extract, targets
from exact import exact_p
from features import words
from refined import detect
from statistics_lab import SEED, B, P, adjust, interval, partial, rho
from study import write


def summaries(x):
    return {"level": x.mean(1), "change": x[:, 1:].mean(1) - x[:, 0]}


def holm(rows):
    for row, corrected in zip(
        rows.values(), adjust([r["p"] for r in rows.values()], "holm")
    ):
        row["holm"] = corrected
    return rows


def contrasts(values, rng):
    n = len(values["topic"])
    boot = rng.integers(n, size=(B, n))
    signs = 2 * rng.integers(2, size=(P, n), dtype=np.int8) - 1
    rows = {}
    for k in MEASURES:
        a = values[k]
        control = a - values["intrusion"] if k == "topic" else a
        for kind, x in [
            ("control", control.mean(1)),
            ("change", summaries(a)["change"]),
        ]:
            p = (1 + (np.abs(signs @ x) >= abs(x.sum()) - 1e-12).sum()) / (P + 1)
            rows[k + "_" + kind] = {
                "mean": x.mean(),
                "ci": interval(x[boot].mean(1)),
                "positive_people": (x > 0).sum(),
                "p": p,
            }
        rows[k + "_control"]["positive_texts"] = (control > 0).sum()
    return holm(rows)


def clinical(values, clinic, length, coverage, rng):
    mask = np.array([v is not None for v in clinic])
    total, _, _, age = np.array([v for v in clinic if v is not None]).T
    boot = rng.integers(len(total), size=(B, len(total)))
    rows = {}
    for k in MEASURES:
        for kind, x in summaries(values[k][mask]).items():
            rows[k + "_" + kind] = {
                "rho": rho(x, total),
                "p": exact_p(x, total),
                "ci": interval(rho(x[boot], total[boot])),
                "adjusted": partial(
                    x,
                    total,
                    age,
                    summaries(length[mask])[kind],
                    summaries(coverage[mask])[kind],
                ),
            }
    return {"n": len(total), "tests": holm(rows)}


def ridge_loo(x, residual, counts):
    """Weighted leave-one-person-out predictions of the residual.

    Use training population SD for standardization. In the original units
    the penalty then adds diag(training variances) to the covariance.
    Weighted centering is repeated after removing ALL copies of the test row.
    """
    x, residual, counts = (np.asarray(z, dtype=float) for z in (x, residual, counts))
    n, d = x.shape
    if (
        residual.shape != (n,)
        or counts.ndim != 2
        or counts.shape[1] != n
        or np.any(counts < 0)
    ):
        raise ValueError("Check outcomes and multiplicities")
    if np.any((counts > 0).sum(1) < 2):
        raise ValueError("At least two distinct people required")
    out = []
    for start in range(0, len(counts), 256):
        w = counts[start : start + 256, None, :] * (1 - np.eye(n))
        w /= w.sum(-1, keepdims=True)
        mu = w @ x
        centered = x - mu[:, :, None, :]
        weighted = centered * w[:, :, :, None]
        cov = centered.swapaxes(-1, -2) @ weighted
        diag = np.arange(d)
        var = cov[..., diag, diag]
        cov[..., diag, diag] += np.where(var > 1e-14, var, 1.0)
        z = residual - (w @ residual)[:, :, None]
        rhs = weighted.swapaxes(-1, -2) @ z[..., None]
        coef = np.linalg.solve(cov, rhs)[..., 0]
        out.append(w @ residual + ((x - mu) * coef).sum(-1))
    return np.concatenate(out)


def forecasts(length4, coverage4, discourse4, target, counts):
    """Training labels are 48-hour outcomes of the OTHER people."""
    n = len(target)
    basic = np.column_stack((length4, coverage4))
    full = np.column_stack((basic, discourse4))
    weights = np.vstack([np.ones(n), counts])
    preds = {"carry": np.broadcast_to(coverage4, weights.shape)}
    for k, x in [("basic", basic), ("full", full)]:
        correction = ridge_loo(x, target - coverage4, weights)
        preds[k] = np.clip(coverage4 + correction, 0, 100)
    errors = {k: abs(p - target) for k, p in preds.items()}
    maes = {k: (err * weights).sum(1) / n for k, err in errors.items()}
    rows = {k: {"mae": a[0], "ci": interval(a[1:])} for k, a in maes.items()}
    for k in ("carry", "basic"):
        diff = maes["full"] - maes[k]
        paired = errors["full"][0] - errors[k][0]
        rows[k].update(
            full_minus_baseline=diff[0],
            simultaneous=np.percentile(diff[1:], [1.25, 98.75]),
            better=(paired < -1e-8).sum(),
            worse=(paired > 1e-8).sum(),
            equal=(abs(paired) <= 1e-8).sum(),
        )
    rows["recommend_full"] = all(
        rows[k]["simultaneous"][1] < 0 for k in ("carry", "basic")
    )
    return rows


def sensitivity(values, wide):
    result = {}
    for k in MEASURES:
        base = summaries(values[k])
        result[k] = {kind: rho(base[kind], a) for kind, a in summaries(wide[k]).items()}
    for temp in ("0.025", "0.1"):
        base = summaries(values["progression"])
        result[temp] = {
            kind: rho(base[kind], a) for kind, a in summaries(values[temp]).items()
        }
    return result


def collect(texts, model, width):
    out = [
        [model.analyze(text, width, controls=width == 12) for text in row]
        for row in texts
    ]
    if any(v is None for row in out for v in row):
        raise ValueError("For the group analysis each text must have at least 24 words")
    keys = list(MEASURES) + (["intrusion", "0.025", "0.1"] if width == 12 else [])
    blocks = sum(len(v["sizes"]) for row in out for v in row)
    return {k: np.array([[v[k] for v in row] for row in out]) for k in keys}, blocks


def analyze(texts, clinic, values, wide, reference=None):
    rng = np.random.default_rng(SEED + 4)
    n = len(texts)
    length = np.array([[len(words(t)) for t in seq] for seq in texts])
    coverage = extract(texts, detect).mean(-1) * 100
    out = {
        "n": n,
        "bootstrap": B,
        "sign_flips": P,
        "seed": SEED + 4,
        "means": {k: values[k].mean(0) for k in MEASURES},
        "contrasts": contrasts(values, rng),
        "sensitivity": sensitivity(values, wide),
        "clinical": clinical(values, clinic, length, coverage, rng),
    }
    counts = rng.multinomial(n, np.full(n, 1 / n), size=B)
    x = np.column_stack([values[k][:, 2] for k in MEASURES])
    for name, y in [("automatic", coverage), ("primary", reference)]:
        if y is not None:
            out[name] = forecasts(length[:, 2], coverage[:, 2], x, y[:, 3], counts)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("docx")
    parser.add_argument("--keys", action="store_true")
    args = parser.parse_args()
    _, texts, clinic, _ = read(args.docx)
    ref = targets(texts)[0].mean(-1) * 100 if args.keys else None
    model = Discourse()
    values, count = collect(texts, model, 12)
    wide, count16 = collect(texts, model, 16)
    result = analyze(texts, clinic, values, wide, ref)
    result.update(blocks=count, blocks16=count16, reversal_checks=4 * len(texts))
    folder = Path("results" if args.keys else "private")
    folder.mkdir(exist_ok=True, mode=0o700)
    write(folder, "discourse.json", result)
    print(folder / "discourse.json")
