"""Local comparisons with the fixed first-round key and additional event annotation."""

from pathlib import Path

import numpy as np

from contrast import stress
from corpus import DEV, digest, labels, order
from features import dynamics
from language import CODES, events, speech
from refined import detect
from rules import detect as legacy
from statistics_lab import SEED, B, interval, rho

PRIVATE = Path("private")


def event_labels(texts, folder):
    if (folder / "fingerprint").read_text() != digest(texts):
        raise ValueError("Ключ событий относится к другому корпусу")
    y = np.zeros((len(texts), 4, len(CODES) + 1), dtype=int)
    for flag, name in [(True, "dev"), (False, "test")]:
        lines = (folder / f"{name}.events").read_text().splitlines()
        for k, ((i, j), line) in enumerate(
            zip(order(len(texts), flag), lines, strict=True), 1
        ):
            num, d, a, r = line.split()
            if (
                int(num) != k
                or r not in ("0", "1")
                or any(
                    codes != "-"
                    and (not set(codes) <= set(valid) or len(set(codes)) != len(codes))
                    for codes, valid in [(d, CODES[:7]), (a, CODES[7:])]
                )
            ):
                raise ValueError(f"Некорректная строка {name} {k}")
            y[i, j] = [int(c in d + a) for c in CODES] + [int(r)]
    return y


def targets(texts):
    dev = np.array([i + 1 in DEV for i in range(len(texts))])
    gold = np.zeros((len(dev), 4, 24), int)
    for mask, flag in [(dev, True), (~dev, False)]:
        gold[mask] = np.array(labels(texts, PRIVATE, flag)).reshape(-1, 4, 24)
    return gold, dev


def extract(texts, fn):
    return np.array([[fn(t) for t in seq] for seq in texts], dtype=int)


def gap(bits):
    # Numerator only includes items actually present in the first retelling.
    b = np.asarray(bits, dtype=float)
    start = b[..., :1, :]
    den = start.sum((-1, -2))
    changes = ((1 - b[..., 1:, :]) * start).sum(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        gaps = 100 * changes / den[..., None]
        stable = 100 * b.prod(axis=-2).sum(-1) / den
    return gaps.mean(-1), stable, gaps


def classification(y, p):
    y, p = np.array(y, bool), np.array(p, bool)
    tp = int((y & p).sum())
    fp = int((~y & p).sum())
    fn = int((y & ~p).sum())
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        f1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
    )


def steps(y, p):
    dy, dp = np.diff(y.astype(int), axis=1), np.diff(p.astype(int), axis=1)
    return classification(np.stack([dy == 1, dy == -1]), np.stack([dp == 1, dp == -1]))


def reg(y, p, base, boot):
    y, p, base = [np.round(np.asarray(x), 8) for x in (y, p, base)]
    errors = abs(y - p)
    gain = abs(y - base) - errors
    assoc = rho(y, p) if np.ptp(p) > 0 and np.ptp(y) > 0 else None
    return dict(
        mae=errors.mean(),
        ci=interval(errors[boot].mean(1)),
        rmse=np.sqrt(np.mean(errors**2)),
        gain=gain.mean(),
        gain_ci=interval(gain[boot].mean(1)),
        bias=(p - y).mean(),
        rank=assoc,
        signs=int((np.sign(y) == np.sign(p)).sum()),
        better=int((gain > 1e-7).sum()),
        worse=int((gain < -1e-7).sum()),
        ties=int((abs(gain) <= 1e-7).sum()),
    )


def crossfit(x, y):
    # One held-out participant at a time. Only the linear fit is cross-fitted.
    out = np.empty_like(x, dtype=float)
    for i in range(len(y)):
        train = np.arange(len(y)) != i
        X = np.column_stack([np.ones(len(y)), x])
        out[i] = X[i] @ np.linalg.lstsq(X[train], y[train], rcond=None)[0]
    return out


def estimator(y, methods):
    n = len(y)
    boot = np.random.default_rng(SEED + 11).integers(n, size=(B, n))
    gold = dynamics(y)["loss"]
    base = dynamics(methods["v1"])["loss"]
    gd = gap(y)[0]
    out = {}
    for name, p in methods.items():
        l = dynamics(p)["loss"]
        out[name] = dict(
            loss=reg(gold, l, base, boot),
            details=classification(y, p),
            steps=steps(y, p),
            gap=reg(gd, gap(p)[0], gap(methods["v1"])[0], boot),
            turnover_mae=abs(dynamics(y)["turnover"] - dynamics(p)["turnover"]).mean(),
        )
    for name, est in [
        ("zero", np.zeros(n)),
        ("linear_v1", crossfit(base, gold)),
        ("linear_v2", crossfit(dynamics(methods["v2"])["loss"], gold)),
    ]:
        out[name] = dict(loss=reg(gold, est, base, boot))
    out["zero"]["gap"] = reg(gd, np.zeros(n), gap(methods["v1"])[0], boot)
    return out


def review_cost(y, p):
    mask = np.broadcast_to(p.min(1, keepdims=True) != p.max(1, keepdims=True), p.shape)
    baseline = np.zeros_like(p, dtype=bool)
    baseline[:, 0] = True
    out = {}
    for key, m in [
        ("none", mask & False),
        ("changes", mask),
        ("start", baseline),
        ("both", mask | baseline),
    ]:
        corrected = np.where(m, y, p)
        delta = lambda x: np.round(dynamics(x)["loss"], 8)
        out[key] = dict(
            checks=int(m.sum()),
            mae=abs(delta(y) - delta(corrected)).mean(),
            signs=int((np.sign(delta(y)) == np.sign(delta(corrected))).sum()),
            transitions=steps(y, corrected)["f1"],
        )
    return out


def perturb(y):
    # Flip each of 96 possible labels once per chain, without refitting anything.
    mod = np.bitwise_xor(y[:, None], np.eye(96, dtype=int).reshape(1, 96, 4, 24))
    raw = dynamics(y)["loss"]
    changed = dynamics(mod)["loss"]
    return dict(
        n=int(mod.shape[0] * 96),
        sign_changes=int(
            (np.sign(np.round(raw[:, None], 7)) != np.sign(np.round(changed, 7))).sum()
        ),
        unstable=int(
            (np.sign(np.round(raw[:, None], 7)) != np.sign(np.round(changed, 7)))
            .any(1)
            .sum()
        ),
        L_mean=abs(changed - raw[:, None]).mean(),
        D_mean=abs(gap(mod)[0] - gap(y)[0][:, None]).mean(),
    )


def validate(texts, events_gold, methods, truth, dev):
    result = {
        name: estimator(truth[mask], {k: v[mask] for k, v in methods.items()})
        for name, mask in [
            ("all", np.ones(len(dev), bool)),
            ("former_test", ~dev),
            ("dev", dev),
        ]
    }
    result["stress"] = {"v1": stress(legacy), "v2": stress(detect)}
    result["sensitivity"] = perturb(truth)
    result["review"] = review_cost(truth[~dev], methods["v2"][~dev])
    audit = PRIVATE / "audit"
    if (audit / "test.key").is_file():
        checked = np.array(labels(texts, audit, False)).reshape(-1, 4, 24)
        result["audit"] = estimator(
            checked, {k: methods[k][~dev] for k in ("v1", "v2")}
        )
    p = methods["v2"][~dev]
    y = truth[~dev]
    budget = 4 * (p.min(1) != p.max(1)).sum(1)
    rng = np.random.default_rng(SEED + 13)
    random_errors = []
    for _ in range(50):
        draws = rng.random((100, len(p), 96)).argsort(-1) < budget[None, :, None]
        pred = np.where(draws.reshape(100, *p.shape), y, p)
        random_errors.extend(abs(dynamics(y)["loss"] - dynamics(pred)["loss"]).mean(1))
    result["random_review"] = dict(
        draws=len(random_errors),
        checks=int(budget.sum()),
        mae=np.mean(random_errors),
        central95=interval(random_errors),
    )
    preds = extract(texts, lambda t: events(t) + [int(speech(t)["repairs"] > 0)])
    result["events"] = {
        name: classification(events_gold[..., i], preds[..., i])
        for i, name in enumerate(CODES + "X")
    }
    for name, s in [("distortions", slice(0, 7)), ("additions", slice(7, 12))]:
        result["events"][name] = classification(events_gold[..., s], preds[..., s])
        result["events"][name + "_any"] = classification(
            events_gold[..., s].any(-1), preds[..., s].any(-1)
        )
    return result


def versions(texts):
    return {
        key: extract(texts, fn)
        for key, fn in [
            ("v1", legacy),
            ("sense", lambda t: detect(t, mode="sense")),
            ("context", lambda t: detect(t, mode="context")),
            ("v2", detect),
        ]
    }


if __name__ == "__main__":
    import sys

    from corpus import read
    from study import write

    _, texts, _, _ = read(sys.argv[1])
    y, dev = targets(texts)
    result = validate(
        texts, event_labels(texts, PRIVATE / "v2"), versions(texts), y, dev
    )
    write(Path("results"), "validation.json", result)
    for key in ["former_test", "dev", "all"]:
        print(key)
        for k, v in result[key].items():
            print(
                k,
                *[
                    round(x, 3) if x is not None else "-"
                    for x in [
                        v["loss"]["mae"],
                        v["loss"]["signs"],
                        v["loss"]["rank"],
                        v.get("steps", {}).get("f1"),
                        v.get("gap", {}).get("mae"),
                    ]
                ],
            )
    print(result["stress"], result["sensitivity"], result["review"])
    print({k: (v["tp"], v["fp"], v["fn"]) for k, v in result["events"].items()})
