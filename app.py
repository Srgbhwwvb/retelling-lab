"""Offline demo or complete local data analysis. No external API or server."""

import argparse
import json
from html import escape
from pathlib import Path

import numpy as np

from corpus import TIMES, read
from features import NAMES, SCENES, dynamics, words
from rules import detect

HERE = Path(__file__).resolve().parent


def process(chain):
    if (
        not isinstance(chain, list)
        or len(chain) != 4
        or not all(isinstance(t, str) and words(t) for t in chain)
    ):
        raise ValueError("Нужны четыре непустых текста в хронологическом порядке")
    bits = np.array([detect(t) for t in chain])
    d = dynamics(bits)
    return dict(
        bits=bits,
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
    values = [process(seq) for seq in texts]
    records = [
        dict(texts=seq, bits=v["bits"], evidence=[detect(t, True) for t in seq])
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
    if args.docx:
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
