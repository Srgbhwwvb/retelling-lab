"""Semantic scene benchmark. Only aggregate evaluations leave private/."""

import argparse
from pathlib import Path

import numpy as np

from corpus import digest, order, read
from evaluate_change import classification, extract, steps, targets
from features import scenes, words
from refined import detect
from relations import guarded
from scene_nli import predict
from scene_pairs import KNOWN, PAIRS
from scene_transfer import TRANSFER
from statistics_lab import SEED, B, interval
from study import write


def holistic(texts, folder=Path("private/v3")):
    if (folder / "fingerprint").read_text() != digest(texts):
        raise ValueError("Ключ сцен относится к другой версии документа")
    y = np.zeros((len(texts), 4, 6), int)
    for dev, name in [(True, "dev"), (False, "test")]:
        lines = (folder / f"{name}.scenes").read_text().splitlines()
        for k, ((i, j), line) in enumerate(
            zip(order(len(texts), dev), lines, strict=True), 1
        ):
            num, bits = line.split()
            if num != f"{k:02d}" or len(bits) != 6 or set(bits) - set("01"):
                raise ValueError(f"Некорректная запись {name} {k}")
            y[i, j] = list(map(int, bits))
    return y


def local_scenes(text):
    w = words(text)
    starts = list(range(0, max(len(w) - 39, 1), 10))
    if starts[-1] + 40 < len(w):
        starts.append(len(w) - 40)
    return scenes([detect(" ".join(w[i : i + 40])) for i in starts]).max(0)


def variants(base, window, logits):
    classes = np.argmax(logits, axis=-1)
    if base.shape != classes.shape or base.shape != window.shape:
        raise ValueError("Shape mismatch")
    return dict(
        rules=base,
        window=window,
        nli=(classes == 0).astype(int),
        strict=base * (classes == 0),
        veto=base * (classes != 2),
    )


def controls(logits):
    inputs = [(s, j) for j, g in enumerate(PAIRS) for pair in g for s in pair] + [
        (s, 1) for s in KNOWN
    ]
    b = np.array([scenes(detect(s))[j] for s, j in inputs])
    w = np.array([local_scenes(s)[j] for s, j in inputs])
    out = {}
    predictions = variants(b, w, logits)
    predictions["relations"] = np.array([guarded(s)[j] for s, j in inputs])
    for k, z in predictions.items():
        m = z[:-2].reshape(6, 6, 2)
        good = (m[..., 0] == 1) & (m[..., 1] == 0)
        out[k] = dict(
            pairs=int(good.sum()),
            by_scene=good.sum(1),
            fp=int(m[..., 1].sum()),
            fn=int((1 - m[..., 0]).sum()),
            known=z[-2:],
        )
    return out


def evaluate(y, p, base, boot):
    def score(a):
        u = (2 * (a * y).sum((1, 2)))[boot].sum(1)
        v = ((a + y).sum((1, 2)))[boot].sum(1)
        return u / v

    diff = score(p) - score(base)
    return dict(
        **classification(y, p),
        delta_ci=interval(diff),
        per_scene=[classification(y[..., j], p[..., j]) for j in range(6)],
        transitions=steps(y, p),
        changed=int((p != base).sum()),
        rescued=int(((base != y) & (p == y)).sum()),
        spoiled=int(((base == y) & (p != y)).sum()),
    )


def extra_controls():
    out = {}
    for name, fn in [("rules", lambda s: scenes(detect(s))), ("relations", guarded)]:
        m = np.array(
            [
                [[fn(text)[j] for text in pair] for pair in block]
                for j, block in enumerate(TRANSFER)
            ]
        )
        ok = (m[..., 0] == 1) & (m[..., 1] == 0)
        out[name] = dict(
            pairs=ok.sum(),
            by_scene=ok.sum(1),
            fp=m[..., 1].sum(),
            fn=(1 - m[..., 0]).sum(),
        )
    return out


def run(texts, keys=True, full=False):
    logits = predict(texts)
    n = len(texts)
    z = logits[-n * 24 :].reshape(n, 4, 6, 3)
    b = scenes(extract(texts, detect))
    w = extract(texts, local_scenes)
    methods = variants(b, w, z)
    tests = controls(logits[: -n * 24])
    methods["relations"] = extract(texts, guarded)
    if full:
        fp = predict(texts, fp32=True)
        for k, r in variants(b, w, fp[-n * 24 :].reshape(n, 4, 6, 3)).items():
            if k not in ("rules", "window"):
                methods[k + "_fp32"] = r
        for k, r in controls(fp[: -n * 24]).items():
            if k not in ("rules", "window", "relations"):
                tests[k + "_fp32"] = r
    result = dict(
        n=n,
        controls=tests,
        extra_controls=extra_controls(),
        decisions={k: int(p.sum()) for k, p in methods.items()},
    )
    result["class_counts"] = {"int8": np.bincount(z.argmax(-1).ravel(), minlength=3)}
    if full:
        result["class_counts"]["fp32"] = np.bincount(
            fp[-n * 24 :].argmax(-1), minlength=3
        )
    if not keys:
        return result
    y = holistic(texts)
    old = scenes(targets(texts)[0])
    boot = np.random.default_rng(SEED + 41).integers(n, size=(B, n))
    for key, ref in [("direct", y), ("derived", old)]:
        result[key] = {k: evaluate(ref, p, b, boot) for k, p in methods.items()}
    result["agreement"] = dict(
        **classification(y, old),
        different=int((y != old).sum()),
        by_scene=(y != old).sum((0, 1)),
    )
    result["flags"] = {}
    for name, p in methods.items():
        flag = p != b
        result["flags"][name] = dict(
            count=int(flag.sum()),
            errors=int(((b != y) & flag).sum()),
            total=int((b != y).sum()),
        )
    alert = (b == 1) & ((w == 0) | (methods["relations"] == 0))
    result["manual_review"] = dict(
        flagged=int(alert.sum()),
        contained_errors=int(((y != b) & alert).sum()),
        all_errors=int((y != b).sum()),
        oracle=classification(y, np.where(alert, y, b)),
    )
    result["direct_counts"] = y.sum((0, 1))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("docx")
    parser.add_argument("--keys", action="store_true")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    res = run(read(args.docx)[1], args.keys, args.full)
    folder = Path("results" if args.keys and args.full else "private")
    folder.mkdir(exist_ok=True, mode=0o700)
    write(folder, "semantics.json", res)
    print(folder / "semantics.json")
