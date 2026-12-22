"""Offline demo or complete local data analysis. No external API or server."""

import argparse
import json
from html import escape
from pathlib import Path

import numpy as np

from coherence import Discourse
from corpus import TIMES, read
from evaluate_change import gap
from features import NAMES, SCENES, dynamics, words
from language import TITLES, events, speech
from refined import detect
from relations import conflicts
from rules import detect as legacy_detect
from scene_study import local_scenes
from time_study import area_loss

HERE = Path(__file__).resolve().parent


def process(chain, legacy=False):
    if (
        not isinstance(chain, list)
        or len(chain) != 4
        or not all(isinstance(t, str) and words(t) for t in chain)
    ):
        raise ValueError("Нужны четыре непустых текста в хронологическом порядке")
    detector = legacy_detect if legacy else detect
    bits = np.array([detector(t) for t in chain])
    drop, stable, missed = gap(bits)
    annotations = []
    for text, count in zip(chain, bits.sum(1)):
        flags = events(text)
        metrics = speech(text)
        annotations.append(
            dict(
                conflicts=conflicts(text),
                local_scenes=local_scenes(text).tolist(),
                substitutions=[k for k, on in zip(TITLES[:7], flags[:7]) if on],
                additions=[k for k, on in zip(TITLES[7:], flags[7:]) if on],
                density=float(count * 100 / metrics["length"]),
                **metrics,
            )
        )
    d = dynamics(bits)
    return dict(
        bits=bits,
        version=1 if legacy else 2,
        omission=float(drop) if np.isfinite(drop) else None,
        stable=float(stable) if np.isfinite(stable) else None,
        omitted_by_time=missed if np.isfinite(drop) else None,
        observations=annotations,
        area_loss=area_loss(d["coverage"]),
        counts=bits.sum(1),
        **d,
        review=[NAMES[i] for i in np.flatnonzero(bits.max(0) != bits.min(0))],
        transitions=[
            dict(
                lost=[NAMES[k] for k in np.flatnonzero(a > b)],
                gained=[NAMES[k] for k in np.flatnonzero(b > a)],
            )
            for a, b in zip(bits, bits[1:])
        ],
    )


def review_page(records, title):
    payload = dict(names=NAMES, scenes=SCENES, times=TIMES, records=records)
    js = json.dumps(payload, ensure_ascii=False, default=lambda v: v.tolist()).replace(
        "<", "\\u003c"
    )
    return (
        (HERE / "review.html")
        .read_text(encoding="utf8")
        .replace("@@TITLE@@", escape(title))
        .replace("@@PAYLOAD@@", js)
    )


def main():
    parser = argparse.ArgumentParser(description="Динамика пересказов «Об одиночестве»")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--docx", type=Path)
    group.add_argument("--json", type=Path, help="Массив из четырёх пересказов")
    group.add_argument("--demo", action="store_true")
    parser.add_argument(
        "--legacy",
        action="store_true",
        help="Использовать правила первого этапа для 24 деталей",
    )
    parser.add_argument(
        "--coherence",
        action="store_true",
        help="Рассчитать связность локальной моделью E5 (см. prepare.sh)",
    )
    args = parser.parse_args()
    base = Path("private")
    base.mkdir(mode=0o700, exist_ok=True)
    if args.docx:
        _, texts, clinic, audit = read(args.docx)
        print(audit)
        title = "Пересказы из документа"
        tag = "corpus"
    else:
        source = HERE / "example.json" if args.demo else args.json
        texts = [json.loads(source.read_text(encoding="utf8"))]
        title = "Учебный пример" if args.demo else "Четыре пересказа"
        tag = "example" if args.demo else "chain"
    detector = legacy_detect if args.legacy else detect
    if args.legacy:
        tag += "_v1"
        title += " · этап I"
    values = [process(seq, args.legacy) for seq in texts]
    if args.coherence:
        folder = HERE / ".models"
        if not all((folder / f).is_file() for f in ("model.onnx", "tokenizer.json")):
            parser.error(
                "Нужны локальные веса E5. Выполните sh prepare.sh из корня проекта."
            )
        model = Discourse(folder)
        for seq, result in zip(texts, values):
            for text, observation in zip(seq, result["observations"]):
                observation["discourse"] = model.analyze(text)
    elif args.demo:
        # Keep the downloadable example usable offline with only core dependencies.
        from hashlib import sha256

        fixture = json.loads(
            (HERE / "results/demo_discourse.json").read_text(encoding="utf8")
        )
        if fixture["example_sha256"] == sha256(source.read_bytes()).hexdigest():
            for obs, score in zip(
                values[0]["observations"], fixture["scores"], strict=True
            ):
                obs["discourse"] = score
    records = [
        dict(
            texts=seq,
            bits=v["bits"],
            evidence=[detector(t, True) for t in seq],
            observations=v["observations"],
        )
        for seq, v in zip(texts, values)
    ]

    def save(name, obj):
        (base / name).write_text(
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

    save(f"{tag}.json", values)
    html = base / f"{tag}.html"
    html.write_text(review_page(records, title), encoding="utf8")
    if args.docx and not args.legacy:
        print(
            "Средняя потеря L, п. п.",
            round(float(np.mean([v["loss"] for v in values])), 2),
        )
        print("Групповой анализ доступен через extended.py")
    elif args.docx:
        from study import analysis

        result = analysis(np.array([v["bits"] for v in values]), clinic)
        save("summary.json", result)
        print("Средний индекс, п. п.:", round(result["loss"]["mean"], 2))
    else:
        d = values[0]
        print(
            "Детали из 24:",
            *d["counts"],
            " | Потеря, п. п.:",
            round(float(d["loss"]), 2),
        )
    print(html)


if __name__ == "__main__":
    main()
