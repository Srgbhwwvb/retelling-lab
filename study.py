"""Full local study. Only aggregate outputs go to results/."""

import json
import sys
from pathlib import Path

import numpy as np

from corpus import labels, read
from features import dynamics, scenes, words
from models import CONFIG, STORE, data, predict, scores
from statistics_lab import (
    SEED,
    B,
    P,
    adjust,
    association,
    compare,
    interval,
    partial,
    rho,
    sign_test,
)


def write(folder, name, obj):
    (folder / name).write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
            default=lambda x: x.tolist(),
        )
        + "\n",
        encoding="utf8",
    )


def analysis(bits, clinic):
    rng = np.random.default_rng(SEED)
    d = dynamics(bits)
    n = len(bits)
    boot = rng.integers(n, size=(B, n))
    loss = np.round(d["loss"], 9)
    c = d["coverage"]
    s = d["scenes"]

    def summary(v):
        return dict(
            mean=v.mean(0), ci=interval(v[boot].mean(1)), median=np.median(v, axis=0)
        )

    def counts(v):
        return [
            int((v > 1e-8).sum()),
            int((abs(v) <= 1e-8).sum()),
            int((v < -1e-8).sum()),
        ]

    endpoint = c[:, 0] - c[:, -1]
    out = {
        k: summary(d[k])
        for k in (
            "coverage",
            "loss",
            "missing",
            "added",
            "end",
            "turnover",
            "gone",
            "gained",
        )
    }
    out.update(
        p_loss=sign_test(loss),
        signs=counts(loss),
        end_signs=counts(endpoint),
        decreasing=int((np.diff(c, axis=1) <= 0).all(1).sum()),
        strict=int((np.diff(c, axis=1) < 0).all(1).sum()),
        switched=int(((endpoint == 0) & (bits[:, 0] != bits[:, -1]).any(1)).sum()),
        scenes=s.sum(0),
        detail_counts=bits.sum(0),
        scene_mean=s.sum(2).mean(0),
        both=((d["gone"] > 0) & (d["gained"] > 0)).sum(0),
        returns=int(
            ((bits[:, 0] == 1) & (bits[:, 1:3].min(1) == 0) & (bits[:, -1] == 1)).sum()
        ),
        original_final=int((bits[:, 0] * bits[:, -1]).sum()),
        original_start=int(bits[:, 0].sum()),
        lost_final=int((bits[:, 0] * (1 - bits[:, -1])).sum()),
        new_final=int(((1 - bits[:, 0]) * bits[:, -1]).sum()),
        topic_darkness=bits[:, :, [6, 7, 5]].mean((0, 2)) * 100,
        topic_sound=bits[:, :, 12:15].mean((0, 2)) * 100,
    )
    ix = np.array([v is not None for v in clinic])
    clinical = np.array([v for v in clinic if v is not None])
    total, sub1, sub2, age = clinical.T
    m = len(total)
    bi = rng.integers(m, size=(B, m))
    perms = rng.permuted(np.broadcast_to(np.arange(m), (P, m)), axis=1)
    metrics = {
        "start": c[:, 0],
        "average": c.mean(1),
        "end": c[:, -1],
        "loss": loss,
        "turnover": d["turnover"],
        "scenes": s.sum(2).mean(1),
    }
    grid = {
        k: [association(x[ix], y, bi, perms) for y in [total, sub1, sub2]]
        for k, x in metrics.items()
    }
    cells = [cell for row in grid.values() for cell in row]
    for cell, q in zip(cells, adjust([v["p"] for v in cells], "bh")):
        cell["q"] = q
    out["end_gone_by_detail"] = (bits[:, 0] * (1 - bits[:, -1])).sum(0)
    out["end_new_by_detail"] = ((1 - bits[:, 0]) * bits[:, -1]).sum(0)
    out["loss_range"] = [loss.min(), loss.max()]
    out["clinical"] = grid
    out["clinical_bounds"] = [clinical.min(0), np.median(clinical, 0), clinical.max(0)]
    out["unique"] = [len(set(x)) for x in clinical.T]
    out["loo"] = [rho(np.delete(loss[ix], i), np.delete(total, i)) for i in range(m)]
    out["loo"] = [min(out["loo"]), max(out["loo"])]
    out["age_partial"] = partial(loss[ix], total, age)
    out["baseline_partial"] = partial(loss[ix], total, c[ix, 0])
    out["rho_end_loss"] = rho(endpoint[ix], total)
    out["rho_baseline_loss"] = rho(loss, c[:, 0])
    out["loo_mean"] = np.array([(loss.sum() - v) / (n - 1) for v in loss])
    out["loo_mean"] = [out["loo_mean"].min(), out["loo_mean"].max()]
    # Sensitivity to treating scenes as equally weighted binary units.
    scene_cov = s.mean(-1) * 100
    scene_loss = scene_cov[:, 0] - scene_cov[:, 1:].mean(1)
    out["scene_loss"] = summary(scene_loss)
    out["scene_rho"] = rho(scene_loss[ix], total)
    out["topic_counts"] = {
        k: bits[:, :, g].sum((0, 2))
        for k, g in [
            ("blind", [5, 6, 7]),
            ("sound", [12, 13, 14]),
            ("warmth", [18, 19]),
            ("danger", [8, 9, 10, 11]),
        ]
    }
    return out


def evaluate(path):
    texts, clinic, stats, base, lit, rule, e, dev = data(path)
    config = json.loads(CONFIG.read_text())
    models = predict(lit, rule, e, config)
    pred = models[config["chosen"]]
    n = len(pred)
    gold = np.zeros_like(pred)
    for mask, flag in [(dev, True), (~dev, False)]:
        gold[mask] = np.array(labels(texts, STORE, flag)).reshape(-1, 4, 24)
    test = ~dev
    y = gold[test]
    rng = np.random.default_rng(SEED)
    h1 = compare(y, pred[test], lit[test], rng)
    bench = {k: scores(y, p[test]) for k, p in models.items()}
    quality = {}

    def correlation(a, b):
        l = lambda v: v[:, 0] - v[:, 1:].mean(1)
        return dict(level=rho(a.ravel(), b.ravel()), loss=rho(l(a), l(b)))

    ref = dynamics(y)["coverage"]
    for i, k in enumerate(["words", "rouge", "lemmas", "whole_e5"]):
        quality[k] = correlation(base[test, :, i], ref)
    for k, p in models.items():
        quality[k] = correlation(dynamics(p[test])["coverage"], ref)
    test_p = pred[test]
    detail_errors = dict(
        fp=((1 - y) * test_p).sum((0, 1)),
        fn=(y * (1 - test_p)).sum((0, 1)),
        support=y.sum((0, 1)),
        tp=(test_p * y).sum((0, 1)),
    )
    sy, sp = scenes(y), scenes(test_p)
    story_eval = dict(
        f1=2 * (sy * sp).sum() / (sy.sum() + sp.sum()),
        mae=abs(sy.sum(-1) - sp.sum(-1)).mean(),
        fp=((1 - sy) * sp).sum(),
        fn=(sy * (1 - sp)).sum(),
    )
    delta = lambda p: np.round(dynamics(p)["loss"], 8)
    agree = np.sign(delta(y)) == np.sign(delta(test_p))
    checks = dict(
        sign_match=int(agree.sum()),
        count=len(agree),
        equal=int((delta(y) == 0).sum()),
        exact_text=int((test_p == y).all(2).sum()),
        loss_mae_ci=interval(
            abs(delta(y) - delta(test_p))[rng.integers(len(y), size=(B, len(y)))].mean(
                1
            )
        ),
    )
    analysis_main = analysis(pred, clinic)
    # Optional second copy of the test key, for auditing corrections separately.
    audit_path = STORE / "audit"
    review = {"raw": bench["rules"]["micro"]}
    if (audit_path / "test.key").is_file():
        reviewed = np.array(labels(texts, audit_path, False)).reshape(y.shape)
        review.update(
            audited=scores(reviewed, test_p)["micro"],
            changes=int((reviewed != y).sum()),
        )
    annotations = analysis(gold, clinic)
    idx = np.array([v is not None for v in clinic])
    total = np.array([v[0] for v in clinic if v is not None])
    length = base[:, :, 0]
    length_loss = length[:, 0] - length[:, 1:].mean(1)
    loss = dynamics(pred)["loss"]
    controls = dict(
        words_mean=length.mean(0),
        words_median=np.median(length, axis=0),
        words_range=[length.min(), length.max()],
        words_loss_rho=rho(length_loss, loss),
        words_partial=partial(loss[idx], total, length_loss[idx]),
        words_age_partial=partial(
            loss[idx],
            total,
            length_loss[idx],
            np.array([v[3] for v in clinic if v is not None]),
        ),
        words_level=rho(length.mean(1), dynamics(pred)["coverage"].mean(1)),
        words_score=rho(length.mean(1)[idx], total),
        original_words=len(words(read(path)[0])),
        level_partial=partial(
            dynamics(pred)["coverage"].mean(1)[idx], total, length.mean(1)[idx]
        ),
    )
    raw = [h1["p"], analysis_main["p_loss"], analysis_main["clinical"]["loss"][0]["p"]]
    primary = dict(raw=raw, holm=adjust(raw, "holm"), H1=h1)
    result = dict(
        audit=stats,
        benchmark=bench,
        quality=quality,
        detail_errors=detail_errors,
        story_eval=story_eval,
        checks=checks,
        annotation_audit=review,
        primary=primary,
        study=analysis_main,
        reference=annotations,
        controls=controls,
    )
    write(Path("results"), "study.json", result)
    print(
        json.dumps(
            {k: result[k] for k in ["primary", "controls", "checks", "story_eval"]},
            default=lambda x: x.tolist(),
            indent=2,
        )
    )
    print("Main:", analysis_main["loss"], analysis_main["clinical"]["loss"])
    print("Reference:", annotations["loss"], annotations["clinical"]["loss"][0])


if __name__ == "__main__":
    evaluate(sys.argv[1])
