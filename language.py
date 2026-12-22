"""Closed inventories for changes to this story and observable transcript features."""

import itertools
import re

import numpy as np

from features import words

CODES = "BRTSGFHQWEPN"
TITLES = [
    "Сам завязал глаза",
    "Отец снял повязку",
    "Другая длительность",
    "Место, оружие или условия",
    "Другое испытание",
    "Поза или место отца",
    "Другое чувство",
    "Указание отца",
    "Дополнительные звуки",
    "Намерение прервать",
    "Новое действие отца",
    "Сон или пробуждение",
]
FILLER = r"как бы|в общем|ну|вот|короче|скажем|типа|получается|значит|э+|эм+|мм+"
REPAIR = r"точнее|вернее|а нет|нет (?:это|инициац\w*)|ой|в смысле|я ошиб\w*|сутки (?:ну )?ночь|а не в (?:лесу|джунглях)"
LANDMARKS = [
    r"обряд\w*|инициа\w*|обыча\w*|традиц\w*|посвящ\w*|ритуал\w*|правило",
    r"повязк\w*|платок|(?:завяз\w*|закры\w*|перевяз\w*|повяз\w*)(?: \w+){0,4} глаз\w*",
    r"страх\w*|боял\w*|побаи\w*|страшно|волнов\w*|пережива\w*|слыш\w*|услыш\w*|слух\w*|шорох\w*|шаг\w*",
    r"наутро|утр\w*|рассвет\w*|света\w*|ночь (?:прошла|закончил\w*)|прошла (?:вся )?ночь|солнц\w*|потепл\w*|снял\w* повязк\w*",
    r"охраня\w*|оберега\w*|защищал\w*|стерег\w*|(?:увид\w*|видит|рядом|напротив)(?: \w+){0,6} (?:отца|отец|пап\w*)|(?:отец|папа)(?: \w+){0,4} (?:рядом|неподалеку|охранял\w*)",
]


def bounded(p):
    return r"\b(?:" + p + r")\b"


def events(text):
    s = " ".join(words(text))

    def has(p):
        return bool(re.search(bounded(p), s))

    flags = [
        has(
            r"(?:завяз\w*|перевяз\w*|закрыл\w*|надел\w*|надева\w*)(?: \w+){0,2} (?:себе|на себя)(?: \w+){0,3} (?:глаз\w*|повяз\w*)|(?:сын|парень|мальчик|юноша)(?: \w+){0,6} (?:одеть|надеть|надел) (?:черн\w* )?повяз\w*"
        ),
        has(
            r"(?:отец|папа)(?: \w+){0,2} (?:снял|развязал|сдернул)(?: \w+){0,4} (?:глаз\w*|повяз\w*)|развязал ему глаза"
        ),
        has(r"сутки|суток|около дня|(?:два|2)\w* дня|на (?:1|один) день")
        and not has(r"сутки (?:ну )?ночь"),
        has(
            r"хижин\w*|избушк\w*|пещер\w*|в дом\w*|привяз\w*(?: \w+){0,3} к дерев\w*|клин\w*"
        )
        and not has(r"викинг\w*|по аналогии"),
        has(
            r"охот\w*|бороться с (?:хищн\w*|звер\w*)|защищаться от хищн\w*|провер\w*(?: \w+){0,5} (?:страх|боязнь|мужественность)|справляться с хищн\w*|считать что он смел\w*"
        ),
        has(
            r"пне|пеньке|(?:стоя\w*|стоящ\w*)(?: \w+){0,2} (?:отца|отец|пап\w*)|(?:отец|папа) (?:стоял|стоит)"
        ),
        has(r"обоняни\w*|вкус\w*") and not has(r"слух\w*"),
        has(
            r"сказал(?: \w+){0,6} (?:нельзя|сидеть|должен|не снимай)|запретил|приказал"
        ),
        has(r"визг\w*|крик\w*|рык\w*|вой|вои|рычани\w*|пени\w* птиц|пень\w* птиц"),
        has(
            r"(?:хотел|готов|решил|собирался)(?: \w+){0,3} (?:снять|сбежать|убежать|сорвать|прервать)"
        ),
        has(r"(?:дал|давал|дает|передал|давая)(?: \w+){0,3} копь\w*|отпуг\w*"),
        has(r"проснул\w*|уснул\w*|очнул\w*|спал|потерял сознание|заснул\w*"),
    ]
    return list(map(int, flags))


def order_score(text):
    s = " ".join(words(text))
    pairs = []
    for i, pat in enumerate(LANDMARKS):
        m = re.search(bounded(pat), s)
        if m:
            pairs.append((m.start(), i))
    ids = [j for _, j in sorted(pairs)]
    checks = [a < b for a, b in itertools.combinations(ids, 2)]
    return dict(
        anchors=ids,
        concordance=100 * sum(checks) / len(checks) if checks else None,
        pairs=len(checks),
    )


def repeats(tokens):
    # Count one repeated span per restart and prefer the longest matching span.
    total = i = 0
    while i < len(tokens):
        size = next(
            (k for k in (3, 2, 1) if i >= k and tokens[i - k : i] == tokens[i : i + k]),
            0,
        )
        total += int(bool(size))
        i += max(1, size)
    return total


def mattr(tokens, window=20):
    k = min(len(tokens), window)
    if not k:
        raise ValueError("Empty transcript")
    return 100 * np.mean(
        [len(set(tokens[i : i + k])) / k for i in range(len(tokens) - k + 1)]
    )


def speech(text):
    w = words(text)
    s = " ".join(w)
    fs = list(re.finditer(bounded(FILLER), s))
    filler_words = sum(len(x.group().split()) for x in fs)
    repairs = len(re.findall(bounded(REPAIR), s))
    o = order_score(text)
    return dict(
        length=len(w),
        content_length=len(w) - filler_words,
        mattr=mattr(w),
        fillers=100 * len(fs) / len(w),
        repeats=100 * repeats(w) / len(w),
        repairs=100 * repairs / len(w),
        order=o["concordance"],
        anchors=len(o["anchors"]),
        pairs=o["pairs"],
    )
