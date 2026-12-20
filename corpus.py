"""Read the course DOCX locally. Never use row order to join the two sources."""

import hashlib
import random
import re
from pathlib import Path

from docx import Document

DEV = {1, 2, 3, 7, 10, 14, 16, 20, 21, 22}
TIMES = ("сразу", "40 мин", "4 ч", "48 ч")


def clean(t):
    return " ".join(t.replace("\u200e", "").replace("\u200f", "").split())


def read(path):
    doc = Document(path)
    rows = doc.tables[0].rows
    if len(rows[0].cells) != 7 or "КНОКС" not in rows[0].cells[2].text.upper():
        raise ValueError("Ожидалась таблица КНОКС из задания")
    clinic = {}
    for row in rows[1:]:
        key, age, score, first, second, *_ = [clean(c.text) for c in row.cells]
        if not key or key in clinic or int(score) != int(first) + int(second):
            raise ValueError("Проверьте код или сумму КНОКС")
        clinic[key] = [int(score), int(first), int(second), int(age)]
    stories, origin = {}, []
    current, stage = None, "header"
    for p in doc.paragraphs:
        s = clean(p.text)
        if not s:
            continue
        if s == "Исходный текст":
            stage = "title"
        elif stage == "title":
            stage = "story"
        elif re.match(r"^Группа\s+\d", s):
            stage, current = "body", None
        elif stage == "story":
            origin.append(s)
        elif stage == "body":
            if s.startswith("G40."):
                break
            if re.fullmatch("[А-ЯЁ]{3}", s) and p.style.name == "List Paragraph":
                if s in stories:
                    raise ValueError("Повтор кода")
                current = s
                stories[current] = []
            elif re.match(r"^[абвг]\)", s):
                expected = len(stories[current])
                if (
                    expected > 3
                    or s[0] != "абвг"[expected]
                    or not re.search(
                        [r"непосредственно", r"40\s*мин", r"4\s*час", r"48\s*час"][
                            expected
                        ],
                        s.lower(),
                    )
                ):
                    raise ValueError("Нарушена последовательность сессий")
                stories[current].append([])
            elif current and stories[current]:
                stories[current][-1].append(s)
            else:
                raise ValueError("Абзац вне сессии")
    if (
        not origin
        or not stories
        or any(len(v) != 4 or not all(v) for v in stories.values())
    ):
        raise ValueError("Неполная цепочка или пустой оригинал")
    texts = [[" ".join(part) for part in seq] for seq in stories.values()]
    stats = dict(
        chains=len(texts),
        clinical=len(clinic),
        matched=len(stories.keys() & clinic.keys()),
        text_only=len(stories.keys() - clinic.keys()),
        table_only=len(clinic.keys() - stories.keys()),
        multipart=sum(len(part) > 1 for v in stories.values() for part in v),
        distinct=len({s for seq in texts for s in seq}),
    )
    return " ".join(origin), texts, [clinic.get(k) for k in stories], stats


def order(n, dev):
    rows = [(i, j) for i in range(n) if ((i + 1 in DEV) == dev) for j in range(4)]
    random.Random(391 if dev else 491).shuffle(rows)
    return rows


def forms(texts, folder):
    for dev, name in [(True, "dev"), (False, "test")]:
        lines = [
            f"{k:02d} {texts[i][j]}"
            for k, (i, j) in enumerate(order(len(texts), dev), 1)
        ]
        (folder / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf8")
    (folder / "fingerprint").write_text(digest(texts))


def digest(texts):
    return hashlib.sha256(repr(texts).encode()).hexdigest()


def labels(texts, folder, dev):
    if (folder / "fingerprint").read_text() != digest(texts):
        raise ValueError("Разметка относится к другому корпусу")
    name = "dev" if dev else "test"
    lines = (folder / f"{name}.key").read_text().splitlines()
    indices = order(len(texts), dev)
    if len(lines) != len(indices):
        raise ValueError("Неверное количество разметок")
    out = {}
    for k, (idx, s) in enumerate(zip(indices, lines), 1):
        num, *bits = s.split()
        if (
            int(num) != k
            or len(bits) != 6
            or not all(re.fullmatch("[01]{4}", b) for b in bits)
        ):
            raise ValueError(f"Проверьте строку {k} в {name}")
        out[idx] = list(map(int, "".join(bits)))
    return [out[t] for t in sorted(out)]


if __name__ == "__main__":
    import sys

    folder = Path("private")
    folder.mkdir(mode=0o700, exist_ok=True)
    source, texts, clinical, stats = read(sys.argv[1])
    print(stats)
    forms(texts, folder)
