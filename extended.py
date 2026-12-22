"""Exploratory follow-up, aggregated over people. Raw transcripts stay local."""

import argparse
import itertools
from collections import Counter
from pathlib import Path

import numpy as np

from corpus import read
from evaluate_change import event_labels, extract, gap, targets
from exact import exact_p
from features import dynamics
from language import CODES, events, order_score, speech
from refined import detect
from statistics_lab import (
    SEED,
    B,
    P,
    adjust,
    association,
    interval,
    partial,
    ranks,
    rho,
)
from study import write


def profile(counts, tolerance=0):
    steps = np.diff(counts)
    up = bool((steps > tolerance).any())
    down = bool((steps < -tolerance).any())
    return {
        (False, False): "flat",
        (True, False): "up",
        (False, True): "down",
        (True, True): "mixed",
    }[up, down]


def profiles(bits):
    c = bits.sum(2)
    result = {}
    for k in (0, 1):
        cs = Counter(profile(v, k) for v in c)
        result[str(k)] = {key: cs[key] for key in ["flat", "up", "down", "mixed"]}
    result["switches"] = sum(profile(v, 0) != profile(v, 1) for v in c)
    result["range_mean"] = np.ptp(c, axis=1).mean()
    result["range_median"] = np.median(np.ptp(c, axis=1))
    result["range_max"] = np.ptp(c, axis=1).max()
    result["reversals"] = sum(
        np.any(np.diff(v) > 0) and np.any(np.diff(v) < 0) for v in c
    )
    return result


def chronology_control():
    examples = [
        "В племени был обряд.",
        "Ему завязали глаза.",
        "Он слышал шорохи.",
        "Наступило утро.",
        "Отец охранял сына.",
    ]
    n = correct = 0
    for ids in itertools.permutations(range(5)):
        o = order_score(" ".join(examples[i] for i in ids))
        expected = sum(i < j for i, j in itertools.combinations(ids, 2)) * 10
        correct += int(o["concordance"] == expected and o["anchors"] == list(ids))
        n += 1
    return dict(correct=correct, total=n)


def changes(x):
    return np.round(x[:, 1:].mean(1) - x[:, 0], 10)


def cohort(bits):
    d = dynamics(bits)
    drop, stable, depart = gap(bits)
    if not np.isfinite(drop).all():
        raise ValueError(
            "Групповой расчёт D требует непустого стартового набора у каждого участника"
        )
    return dict(
        L=d["loss"],
        D=drop,
        stable=stable,
        turnover=d["turnover"],
        span=np.ptp(bits.sum(-1), axis=1),
        mixed=np.array([int(profile(v) == "mixed") for v in bits.sum(2)]),
    )


def count_events(flags):
    out = {}
    for key, sel in [("distortions", slice(0, 7)), ("additions", slice(7, 12))]:
        a = flags[..., sel]
        any_at = a.any(-1)
        new = (a[:, 0] == 0) & (a[:, 1:].max(1) == 1)
        out[key] = dict(
            by_time=any_at.sum(0),
            persons=any_at.any(1).sum(),
            texts=any_at.sum(),
            total_flags=a.sum(),
            new_categories=int(new.sum()),
            people_new=int(new.any(1).sum()),
            repeated=((a.sum(1) >= 2).any(1)).sum(),
            never=int((~any_at.any(1)).sum()),
        )
    out["by_category"] = {c: flags[:, :, j].sum(0) for j, c in enumerate(CODES)}
    return out


def describe(bits):
    d = dynamics(bits)
    n = len(bits)
    first, last = bits[:, 0], bits[:, -1]
    disappeared = first * (1 - last)
    appeared = (1 - first) * last

    def by_scene(x):
        return x.reshape(-1, 6, 4).sum((0, 2))

    start = by_scene(first)
    loss = by_scene(disappeared)
    add = by_scene(appeared)
    _, _, depart = gap(bits)
    return dict(
        coverage=d["coverage"].mean(0),
        counts=bits.sum((0, 2)),
        scenes=d["scenes"].sum(0),
        missed=depart.mean(0),
        gone=d["gone"].sum(0),
        gained=d["gained"].sum(0),
        both=((d["gone"] > 0) & (d["gained"] > 0)).sum(0),
        always=bits.prod(axis=1).sum(),
        base=first.sum(),
        recovered=((first == 1) & (bits[:, 1:3].min(1) == 0) & (last == 1)).sum(),
        ever=bits.max(1).sum(),
        new_end=appeared.sum(),
        lost_end=disappeared.sum(),
        groups=dict(
            start=start,
            end=by_scene(last),
            lost=loss,
            added=add,
            at_risk_new=4 * n - start,
            drop_rate=loss / start * 100,
            add_rate=add / (4 * n - start) * 100,
        ),
        profiles=profiles(bits),
    )


def ci_summary(x, boot):
    return dict(
        mean=x.mean(), median=np.median(x), ci=interval(x[boot].mean(1)), n=len(x)
    )


def sign_p(x, signs):
    # Approximate two-sided paired sign-flip p, symmetric null. Zero pairs are retained.
    total = abs(x.sum())
    if total < 1e-10:
        return 1.0
    a = abs(np.einsum("ij,j->i", signs, x))
    return (np.count_nonzero(a >= total - 1e-9) + 1) / (len(a) + 1)


def clinical(metrics, clinic, mean_length):
    valid = np.array([x is not None for x in clinic])
    m = valid.sum()
    y = np.array([x for x in clinic if x is not None])
    rng = np.random.default_rng(SEED + 22)
    boot = rng.integers(m, size=(B, m))
    perms = rng.permuted(np.broadcast_to(np.arange(m), (P, m)), axis=1)
    result = {}
    for k, raw in metrics.items():
        row = {}
        x = np.round(np.array(raw)[valid], 9)
        if not np.isfinite(x).all():
            raise ValueError(k)
        for j, key in enumerate(["total", "sub1", "sub2"]):
            if len(np.unique(x)) < 2:
                continue
            cell = association(x, y[:, j], boot, perms)
            cell["p_mc"] = cell["p"]
            cell["p"] = exact_p(x, y[:, j])
            cell["n"] = int(m)
            cell["unique"] = len(np.unique(x))
            # Sensitivity only, not additional tests or a variable selection procedure.
            if k != "length_mean":
                cell["partial"] = partial(x, y[:, j], y[:, 3], mean_length[valid])
            leaves = [rho(np.delete(x, i), np.delete(y[:, j], i)) for i in range(m)]
            cell["loo"] = [np.nanmin(leaves), np.nanmax(leaves)]
            row[key] = cell
        result[k] = row
    cells = [v for row in result.values() for v in row.values()]
    # Report the automatic-only family as a sensitivity check even when keys exist.
    auto = [
        cell
        for name, row in result.items()
        if not name.startswith("ref_")
        for cell in row.values()
    ]
    for cell, q in zip(auto, adjust([c["p"] for c in auto], "bh")):
        cell["q_auto"] = q
    for cell, q in zip(cells, adjust([c["p"] for c in cells], "bh")):
        cell["q"] = q
        cell["q_by"] = min(1.0, q * sum(1 / i for i in range(1, len(cells) + 1)))
    for cell, p in zip(cells, adjust([c["p"] for c in cells], "holm")):
        cell["holm"] = p
    return dict(
        associations=result,
        tests=len(cells),
        min_p=min(v["p"] for v in cells),
        min_q=min(v["q"] for v in cells),
    )


def run(path, keys=False):
    origin, texts, clinic, audit = read(path)
    n = len(texts)
    bits = extract(texts, detect)
    flags = extract(texts, events)
    items = [[speech(t) for t in seq] for seq in texts]
    series = {
        k: np.array([[v[k] for v in row] for row in items], dtype=float)
        for k in [
            "length",
            "content_length",
            "order",
            "anchors",
            "mattr",
            "fillers",
            "repeats",
            "repairs",
        ]
    }
    if not np.isfinite(series["order"]).all() or series["content_length"].min() <= 0:
        raise ValueError(
            "Для расширенной групповой оценки нужны хотя бы два ориентира и содержательные слова в каждом тексте."
        )
    series["density"] = bits.sum(-1) * 100 / series["length"]
    series["density_clean"] = bits.sum(-1) * 100 / series.pop("content_length")
    series["coverage"] = bits.mean(-1) * 100
    series["distortions"] = flags[:, :, :7].sum(2)
    series["additions"] = flags[:, :, 7:].sum(2)
    seq = cohort(bits)
    out = dict(
        audit=audit,
        details=describe(bits),
        events=count_events(flags),
        speech_checks=dict(
            anchor_counts=dict(
                sorted(Counter(map(int, series["anchors"].ravel())).items())
            ),
            perfect=int((series["order"] == 100).sum()),
            avg_pairs=sum(x["pairs"] for row in items for x in row) / (4 * n),
            rho_density_length=rho(series["density"].mean(1), series["length"].mean(1)),
            rho_count_length=rho(series["coverage"].mean(1), series["length"].mean(1)),
            chrono_control=chronology_control(),
            source_order=order_score(origin)["concordance"],
            repair_texts=int((series["repairs"] > 0).sum()),
            repeat_texts=int((series["repeats"] > 0).sum()),
        ),
    )
    rng = np.random.default_rng(SEED + 12)
    boot = rng.integers(n, size=(B, n))
    signs = rng.choice(np.array([-1, 1], np.int8), size=(P, n))
    out["indices"] = {k: ci_summary(x, boot) for k, x in seq.items()}
    out["levels"] = {
        k: dict(means=x.mean(0), average=x.mean(), median_person=np.median(x.mean(1)))
        for k, x in series.items()
    }
    metrics = seq.copy()
    paired = {"L": seq["L"]}
    for k, x in series.items():
        metrics[k + "_mean"] = x.mean(1)
        if k != "coverage":  # identical to -L
            metrics[k + "_change"] = paired[k] = changes(x)
    for j in range(6):
        group = bits[:, :, 4 * j : 4 * j + 4]
        paired[f"group{j + 1}"] = metrics[f"group{j + 1}"] = 100 * (
            group[:, 0].mean(1) - group[:, -1].mean(1)
        )
    core = np.arange(24) % 4 < 2
    contrast = []
    for name, mask in [("core", core), ("extra", ~core)]:
        sub = bits[:, :, mask]
        x = 100 * (sub[:, 0].mean(1) - sub[:, -1].mean(1))
        contrast.append(x)
        out[name] = dict(
            at_start=sub[:, 0].sum(),
            lost=(sub[:, 0] * (1 - sub[:, -1])).sum(),
            added=((1 - sub[:, 0]) * sub[:, -1]).sum(),
            net=x.mean(),
        )
    paired["detail_gap"] = metrics["detail_gap"] = contrast[1] - contrast[0]
    if keys:
        truth, _ = targets(texts)
        annotated = event_labels(texts, Path("private/v2"))
        out["reference"] = describe(truth)
        out["reference_events"] = count_events(annotated[:, :, :12])
        out["reference_repairs"] = int(annotated[:, :, 12].sum())
        out["reference_indices"] = {
            k: ci_summary(x, boot) for k, x in cohort(truth).items()
        }
        out["profile_match"] = [
            sum(
                profile(a, m) == profile(b, m)
                for a, b in zip(bits.sum(2), truth.sum(2))
            )
            for m in (0, 1)
        ]
        for k, x in cohort(truth).items():
            metrics["ref_" + k] = x
        for k, x in [
            ("substitutions", annotated[:, :, :7].sum(2)),
            ("intrusions", annotated[:, :, 7:12].sum(2)),
            ("repairs", annotated[:, :, 12]),
        ]:
            metrics["ref_" + k + "_mean"] = x.mean(1)
            metrics["ref_" + k + "_change"] = changes(x)
    tests = {
        k: dict(**ci_summary(x, boot), p=sign_p(x, signs)) for k, x in paired.items()
    }
    for cell, p in zip(
        tests.values(), adjust([v["p"] for v in tests.values()], "holm")
    ):
        cell["holm"] = p
    out["paired"] = tests
    out["clinical"] = clinical(metrics, clinic, series["length"].mean(1))
    if keys:
        out["robustness"] = robustness(flags, annotated, series, clinic)
    return out


def robustness(flags, annotated, series, clinic):
    valid = np.array([v is not None for v in clinic])
    total, sub1, _, age = np.array([x for x in clinic if x is not None]).T
    length = series["length"][valid]
    result = {}

    def stratified(x, y):
        # Conditional shuffle within the two age groups specified in the DOCX.
        rng = np.random.default_rng(SEED + 31)
        xr = ranks(x)
        yr = ranks(y)
        draws = np.zeros((P, len(x)))
        for mask in [age <= 33, age > 33]:
            xr[mask] -= xr[mask].mean()
            yr[mask] -= yr[mask].mean()
            draws[:, mask] = rng.permuted(
                np.broadcast_to(yr[mask], (P, mask.sum())), axis=1
            )
        p = (
            1
            + np.count_nonzero(
                abs(np.einsum("ij,j->i", draws, xr)) >= abs(xr @ yr) - 1e-10
            )
        ) / (P + 1)
        return dict(rho=np.corrcoef(xr, yr)[0, 1], p=p)

    for name, z in [
        ("automatic", flags[valid, :, :7]),
        ("annotated", annotated[valid, :, :7]),
    ]:
        by = z.sum(2)
        mean = by.mean(1)
        leave = {
            c: rho((by - z[:, :, i]).mean(1), total) for i, c in enumerate(CODES[:7])
        }
        result[name] = dict(
            omit=leave,
            without_BG=rho((by - z[:, :, 0] - z[:, :, 4]).mean(1), total),
            stratified=stratified(mean, total),
            person_any=rho((by > 0).mean(1), total),
            per100=rho((by / length).mean(1), total),
            per_time=[rho(v, total) for v in by.T],
            controlling_start=partial(
                by[:, 1:].mean(1), total, by[:, 0], age, length.mean(1)
            ),
            first_half=rho(by[:, :2].mean(1), total),
            second_half=rho(by[:, 2:].mean(1), total),
            first_to_last=rho(by[:, -1] - by[:, 0], total),
            pooled=rho(by.sum(1) / length.sum(1), total),
            omit_pairs=[
                min(
                    o := [
                        rho((by - z[:, :, i] - z[:, :, j]).mean(1), total)
                        for i, j in itertools.combinations(range(7), 2)
                    ]
                ),
                max(o),
            ],
        )
    for name, a in [
        ("auto_repair", series["repairs"][valid]),
        ("coded_repair", annotated[valid, :, 12]),
    ]:
        x = changes(a)
        # Recode one session at a time, keeping its length fixed.
        rr = []
        for i, j in itertools.product(range(len(total)), range(4)):
            b = a.copy().astype(float)
            b[i, j] = (
                0
                if b[i, j] > 0
                else (100 / length[i, j] if name == "auto_repair" else 1)
            )
            rr.append(rho(changes(b), sub1))
        result[name] = dict(
            stratified=stratified(x, sub1),
            nonzero=int((a.sum(1) > 0).sum()),
            nonzero_change=int((x != 0).sum()),
            positive=int((x > 0).sum()),
            binary_rho=rho(changes((a > 0).astype(float)), sub1),
            one_edit=[min(rr), max(rr)],
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Восемь направлений анализа пересказов"
    )
    parser.add_argument("docx")
    parser.add_argument(
        "--keys",
        action="store_true",
        help="Добавить сопоставление с локальными ключами",
    )
    args = parser.parse_args()
    res = run(args.docx, args.keys)
    root = Path("results" if args.keys else "private")
    root.mkdir(exist_ok=True, mode=0o700)
    write(root, "extended.json", res)
    print(root / "extended.json", res["clinical"]["tests"], res["clinical"]["min_q"])
