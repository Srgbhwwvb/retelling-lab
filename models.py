import json
from pathlib import Path

import numpy as np

from corpus import DEV, digest, labels, read
from features import dynamics, lexical
from rules import detect

STORE = Path("private")
CONFIG = Path("results/model.json")


def scores(y, p):
    y, p = np.asarray(y, dtype=bool), np.asarray(p, dtype=bool)
    tp = (y & p).sum()
    n = y.sum() + p.sum()
    den = y.sum((0, 1)) + p.sum((0, 1))
    macro = 2 * (y & p).sum((0, 1)) / np.maximum(den, 1)
    true, pred = dynamics(y), dynamics(p)
    return dict(
        precision=tp / max(1, p.sum()),
        recall=tp / max(1, y.sum()),
        micro=2 * tp / max(1, n),
        macro=macro.mean(),
        mae=np.abs(true["coverage"] - pred["coverage"]).mean(),
        mae_loss=np.abs(true["loss"] - pred["loss"]).mean(),
        fp=int((~y & p).sum()),
        fn=int((y & ~p).sum()),
    )


def data(path):
    origin, texts, clinic, stats = read(path)
    cached = np.load(STORE / "e5.npz")
    if cached["digest"].item() != digest([origin, texts]):
        raise ValueError("Пересчитайте E5 для этого документа")
    flat = sum(texts, [])
    control, literal = zip(*(lexical(origin, t) for t in flat))
    base = np.column_stack([control, cached["full"]]).reshape(-1, 4, 4)
    literal = np.array(literal).reshape(-1, 4, 24)
    rule = np.array([detect(t) for t in flat]).reshape(-1, 4, 24)
    local = cached["local"].reshape(-1, 4, 24)
    dev = np.array([i + 1 in DEV for i in range(len(texts))])
    return texts, clinic, stats, base, literal, rule, local, dev


def predict(literal, rule, local, config):
    return {
        "literal": literal,
        "e5": (local >= config["threshold"]).astype(int),
        "rules": rule,
        "hybrid": (rule | (local >= config["extra"])).astype(int),
    }


def train(path):
    texts, _, _, _, lit, r, e, mask = data(path)
    y = np.array(labels(texts, STORE, True)).reshape(-1, 4, 24)
    grid = np.round(np.arange(0.70, 1.001, 0.005), 3)

    def key(p):
        a = scores(y, p[mask])
        return (a["micro"], -a["mae"])

    hp = dict(
        threshold=float(max(grid, key=lambda t: key(e >= t))),
        extra=float(max(grid, key=lambda t: key(r | (e >= t)))),
    )
    preds = predict(lit, r, e, hp)
    hp["chosen"] = max(preds, key=lambda k: key(preds[k]))
    hp["development"] = {k: scores(y, p[mask]) for k, p in preds.items()}
    CONFIG.parent.mkdir(exist_ok=True)
    CONFIG.write_text(json.dumps(hp, indent=2, ensure_ascii=False) + "\n")
    print(CONFIG.read_text())


if __name__ == "__main__":
    import sys

    train(sys.argv[1])
