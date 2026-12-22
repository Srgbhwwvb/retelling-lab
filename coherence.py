"""Discourse measures with external attention over six fixed scene prototypes."""

import itertools
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import softmax

from features import PROMPTS, words

MEASURES = ("topic", "local", "progression")
DISTRACTOR = [
    "кассир",
    "распечатал",
    "чек",
    "покупатель",
    "оплатил",
    "покупки",
    "банковской",
    "картой",
    "забрал",
    "пакет",
    "и",
    "вышел",
    "из",
    "магазина",
    "на",
    "парковку",
    "к",
    "автомобилю",
]


def blocks(text, width=12):
    tokens = words(text)
    if len(tokens) < 24:
        return []
    if width not in (12, 16):
        raise ValueError("Block target must be 12 or 16")
    k = max(3, (len(tokens) + width // 2) // width)
    size, extra = divmod(len(tokens), k)
    cuts = [i * size + min(extra, i) for i in range(k + 1)]
    return [" ".join(tokens[a:b]) for a, b in itertools.pairwise(cuts)]


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def encoder(folder):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = 2
    cfg.inter_op_num_threads = 1
    model = ort.InferenceSession(
        str(Path(folder) / "model.onnx"), cfg, providers=["CPUExecutionProvider"]
    )
    tokenizer = Tokenizer.from_file(str(Path(folder) / "tokenizer.json"))

    @lru_cache(maxsize=2048)
    def vector(text):
        ids = np.asarray([tokenizer.encode("query: " + text).ids], dtype=np.int64)
        if ids.size > 512:
            raise ValueError("E5 input too long")
        v = model.run(
            None,
            {
                "input_ids": ids,
                "attention_mask": np.ones_like(ids),
                "token_type_ids": np.zeros_like(ids),
            },
        )[0][0]
        return unit(v.mean(0, dtype=np.float64))

    return vector


def measure(vectors, prototypes, temperature=0.05):
    """Inputs are unit vectors. No information from the other retellings is used."""
    if len(vectors) < 3 or temperature <= 0:
        raise ValueError("Need at least three blocks and a positive temperature")
    cos = vectors @ prototypes.T
    weights = softmax(cos / temperature, axis=1)
    ids = np.arange(len(prototypes))
    direction = np.sign(ids[None, :] - ids[:, None])
    pairs = np.triu_indices(len(vectors), 1)
    sims = vectors @ vectors.T
    progression = (weights @ direction @ weights.T)[pairs].mean()
    return {
        "topic": cos.max(1).mean(),
        "local": np.diag(sims, 1).mean() - sims[pairs].mean(),
        "progression": progression,
        "weights": weights,
        "closest": cos.argmax(1),
        "similarity": cos.max(1),
    }


class Discourse:
    def __init__(self, folder=".models"):
        self.vector = encoder(folder)
        prompts = np.stack([self.vector(t) for t in PROMPTS])
        self.prototypes = unit(prompts.reshape(6, 4, -1).mean(1))

    def analyze(self, text, width=12, controls=False):
        chunks = blocks(text, width)
        if not chunks:
            return None
        vecs = np.stack([self.vector(t) for t in chunks])
        values = measure(vecs, self.prototypes)
        values["sizes"] = [len(c.split()) for c in chunks]
        if controls:
            reverse = measure(vecs[::-1], self.prototypes)
            for k in MEASURES:
                factor = -1 if k == "progression" else 1
                if not np.isclose(values[k], factor * reverse[k], atol=1e-10, rtol=0):
                    raise ArithmeticError("Reversal check failed")
            mid = len(chunks) // 2
            n = values["sizes"][mid]
            altered = vecs.copy()
            # Cycle for exceptionally long blocks while preserving word count.
            replacement = " ".join((DISTRACTOR * (1 + n // len(DISTRACTOR)))[:n])
            altered[mid] = self.vector(replacement)
            values["intrusion"] = measure(altered, self.prototypes)["topic"]
            for temp in (0.025, 0.1):
                values[str(temp)] = measure(vecs, self.prototypes, temp)["progression"]
        return values
