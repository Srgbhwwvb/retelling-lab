"""Offline inference only. The score cache and document fingerprint stay local."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from corpus import read
from scene_pairs import HYPOTHESES, KNOWN, PAIRS

FOLDER = Path(".models/nli")
CACHE = Path("private/v3/scores.npz")


def items(texts):
    pairs = [
        (s, HYPOTHESES[j])
        for j, group in enumerate(PAIRS)
        for pair in group
        for s in pair
    ]
    known = [(s, HYPOTHESES[1]) for s in KNOWN]
    return pairs + known + [(s, h) for seq in texts for s in seq for h in HYPOTHESES]


def fingerprint(requests, fp32=False):
    return hashlib.sha256(
        repr(requests).encode()
        + Path("nli_full.sha256" if fp32 else "nli.sha256").read_bytes()
    ).hexdigest()


def verify(fp32):
    for row in (
        Path("nli_full.sha256" if fp32 else "nli.sha256").read_text().splitlines()
    ):
        digest, name = row.split()
        with Path(name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Bad checksum for {name}")


class NLI:
    def __init__(self, fp32=False):
        import onnxruntime as rt
        from tokenizers import Tokenizer

        verify(fp32)
        c = json.loads((FOLDER / "config.json").read_text())
        assert [c["id2label"][str(i)] for i in range(3)] == [
            "entailment",
            "neutral",
            "contradiction",
        ]
        self.tokenizer = Tokenizer.from_file(str(FOLDER / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        config = rt.SessionOptions()
        config.intra_op_num_threads = 3
        config.inter_op_num_threads = 1
        self.model = rt.InferenceSession(
            str(FOLDER / ("model.onnx" if fp32 else "model_quantized.onnx")),
            config,
            providers=["CPUExecutionProvider"],
        )

    def __call__(self, premise, hypothesis):
        t = self.tokenizer.encode(premise, hypothesis)
        x = np.asarray([t.ids], np.int64)
        if x.size > 512:
            raise ValueError("Слишком длинная пара, автоматическое обрезание отключено")
        out = self.model.run(None, {"input_ids": x, "attention_mask": np.ones_like(x)})[
            0
        ][0]
        if out.shape != (3,) or not np.isfinite(out).all():
            raise ValueError("Invalid logits")
        return out


def predict(texts, refresh=False, fp32=False):
    cache = CACHE.with_name("full.npz") if fp32 else CACHE
    pairs = items(texts)
    digest = fingerprint(pairs, fp32)
    if not refresh and cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            if str(data["digest"]) == digest and data["logits"].shape == (
                len(pairs),
                3,
            ):
                return data["logits"]
    model = NLI(fp32)
    logits = []
    for i, (p, h) in enumerate(pairs, 1):
        logits.append(model(p, h))
        if i % 100 == 0:
            print(i, len(pairs), flush=True)
    CACHE.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    np.savez(cache, digest=digest, logits=logits)
    return np.array(logits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("docx")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    print(predict(read(args.docx)[1], refresh=True, fp32=args.full).shape)
