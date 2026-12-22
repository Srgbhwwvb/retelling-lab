"""The same story, detector and change definitions as the research CLI."""

import hashlib
import threading
from pathlib import Path

import numpy as np

from app import process
from coherence import MEASURES, Discourse
from evaluate_change import gap
from features import NAMES, SCENES, dynamics
from refined import detect

ROOT = Path(__file__).resolve().parents[1]
SLOTS = (0, 40, 240, 2880)
ENGINE = "loneliness-v1/rules-v2/discourse-v1"


class ModelUnavailable(Exception):
    pass


def score(bits, edits):
    b = np.array(bits, dtype=int, copy=True)
    for (row, kind, i), value in edits.items():
        if kind == "detail":
            b[row, i] = value
    d = dynamics(b)
    scenes = d["scenes"]
    for (row, kind, i), value in edits.items():
        if kind == "scene":
            scenes[row, i] = value
    missing, _, _ = gap(b)
    return {
        "bits": b.tolist(),
        "counts": b.sum(1).tolist(),
        "coverage_pct": d["coverage"].tolist(),
        "loss_pp": float(d["loss"]),
        "omission_pct": float(missing) if np.isfinite(missing) else None,
        "scenes": scenes.tolist(),
        "transitions": [
            {
                "from_min": a,
                "to_min": z,
                "lost": (np.flatnonzero(delta < 0) + 1).tolist(),
                "gained": (np.flatnonzero(delta > 0) + 1).tolist(),
            }
            for a, z, delta in zip(
                SLOTS[:-1], SLOTS[1:], np.diff(b, axis=0), strict=True
            )
        ],
    }


class Engine:
    def __init__(self, folder=None):
        self.folder = folder or ROOT / ".models"
        self.model = None
        self.gate = threading.Lock()

    def load(self):
        if self.model is None:
            for line in (ROOT / "weights.sha256").read_text().splitlines():
                digest, file = line.split()
                with (self.folder / Path(file).name).open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                        raise ModelUnavailable()
            self.model = Discourse(self.folder)
        return self.model

    def analyze(self, texts, profile):
        result = process(texts)
        discourse = None
        if profile == "e5":
            try:
                model = self.load()
                discourse = []
                for t in texts:
                    v = model.analyze(t)
                    discourse.append(
                        None if v is None else {k: float(v[k]) for k in MEASURES}
                    )
            except Exception:  # noqa: BLE001  Keep runtime diagnostics out of HTTP responses.
                raise ModelUnavailable() from None
            finally:
                # The research encoder caches text blocks. Never share them between cases.
                if self.model is not None:
                    self.model.vector.cache_clear()
        return {
            "automatic": score(result["bits"], {}),
            "detail_names": NAMES,
            "scene_names": SCENES,
            "discourse": discourse,
            "scene_checks": [
                [
                    i + 1
                    for i, (conflict, local, seen) in enumerate(
                        zip(o["conflicts"], o["local_scenes"], sc, strict=True)
                    )
                    if seen and (conflict or not local)
                ]
                for o, sc in zip(result["observations"], result["scenes"], strict=True)
            ],
        }


def evidence(texts):
    return [[v or None for v in detect(t, True)] for t in texts]
