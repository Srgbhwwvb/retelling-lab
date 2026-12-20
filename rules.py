"""Interpretable local detectors for the specific story in the assignment."""

import re

from features import words


def detect(text, explain=False):
    tokens = words(text)
    s = " ".join(tokens)

    def ix(pattern):
        return [i for i, w in enumerate(tokens) if re.fullmatch(pattern, w)]

    def hit(pattern):
        return next(iter(ix(pattern)), None)

    def near(left, right, gap=6):
        right_ids = ix(right)
        return next(
            (i for i in ix(left) if any(abs(i - j) <= gap for j in right_ids)), None
        )

    def phrase(pattern):
        m = re.search(pattern, s)
        return s[: m.start()].count(" ") if m else None

    def first(*values):
        return next((v for v in values if v is not None), None)

    dad = "отец|отц[а-я]*|пап[а-я]*"
    sat = "сид[а-я]*|просид[а-я]*|воссед[а-я]*|сидя"
    cloth = "повяз[а-я]*|плат[оак][а-я]*|ткан[а-я]*|тряп[а-я]*|повестк[а-я]*|матери[а-я]*|шарф[а-я]*"
    eye = "глаз[а-я]*"
    night = "ноч[а-я]*"
    tied = first(
        hit("повязк.*|повязоч.*"),
        near(eye, "[а-я]*вяз.*|закры.*|прикры.*|пере[кв].*|[а-я]*мот.*|" + cloth),
        near(cloth, "завяз.*|наде.*|оде.*|сня.*"),
    )
    noise = hit(
        "звук.*|шорох.*|[уы]?слыш.*|шаг.*|крик.*|вой|вои|рыч.*|шум.*|поступ[ьи]|поступью|шелест.*"
    )
    dawn = first(
        hit("утр.*|наутр.*|рассвет.*|рассвел.*|посветл.*"),
        near(
            night,
            "прошл.*|[а-я]*кончил.*|минова.*|прошел|заверш.*|проход.*|истек.*|конц.*|конец",
            4,
        ),
        near("перв.*|1", "луч.*", 3),
        near("наступ.*|настал.*", "день", 2),
    )
    removed = None
    for i in ix(
        "снял.*|сним[ае].*|сдер[нг].*|сорв.*|убрал.*|открыл.*|развяз.*|стянул.*|скинул.*|срыва.*"
    ):
        before = tokens[max(0, i - 3) : i]
        if (
            (tokens[i].startswith("развяз") and "ему" in tokens[i : i + 3])
            or "не" in before[-2:]
            or (before and re.fullmatch(dad, before[-1]))
        ):
            continue
        if any(
            re.fullmatch(cloth + "|ее|его", w) for w in tokens[max(i - 2, 0) : i + 8]
        ) or (
            tied is not None
            and i > tied
            and any(re.fullmatch(eye, w) for w in tokens[i : i + 5])
        ):
            removed = i
    guard = hit("охран.*|защищ.*|защитил.*|оберег.*|стерег.*|сторож.*|караул.*|берег")
    if guard is not None and (
        tokens[guard].endswith("ся") or "не" in tokens[max(0, guard - 1) : guard]
    ):
        guard = None
    if not ix(dad):
        guard = None
    # Link the father to the ending and distinguish his sitting from the boy's.
    fathers = ix(dad)
    last = len(tokens)
    father_end = next(
        (
            i
            for i in fathers
            if i >= last * 0.45
            and (
                i >= last * 0.74
                or any(
                    abs(i - j) <= 10
                    for j in ix(
                        "рядом|[ву]?вид.*|напротив|неподалеку|недалеко|поблизости|оказал.*|находил.*|"
                        + sat
                    )
                )
            )
        ),
        None,
    )
    sitter = next(
        (
            i
            for i in ix(sat)
            if i >= last * 0.50
            and any(
                abs(i - j) <= 7
                and not (
                    i < j
                    and re.fullmatch("просид.*", tokens[i])
                    and "ночь" in tokens[i:j]
                )
                for j in fathers
            )
            and not any(
                re.fullmatch("мальчик|сын|юноша|тот", w)
                for w in tokens[max(0, i - 2) : i]
            )
        ),
        None,
    )
    alone = first(
        hit("наедине|одиночеств.*|одинок.*|одинешен.*"),
        phrase(
            r"\b(?:ни души|никого (?:не было|нет)|один на один|один в лесу|один в джунглях)\b"
        ),
        near(
            "один|одного",
            "остал.*|остав.*|был|будет|думал.*|сидел|просид.*|совсем|сам",
            4,
        ),
    )
    signals = [
        hit(
            "обыча.*|обыч[аеийю].*|традиц.*|обряд.*|инициац.*|инаугурац.*|ритуал.*|правил.*|посвящ.*"
        ),
        hit("мужчин.*|мужик.*|взросл.*|полноправн.*|член.*|совершеннолет.*"),
        hit("африк.*"),
        hit("плем.*"),
        hit("лес|лес[уаеом]|лесом|джунгл.*|тайг.*|чащ[аеу]"),
        first(hit(night), phrase(r"\bдо утра\b")),
        tied,
        near("черн.*|темн.*", cloth, 4),
        hit("звер.*|животн.*|хищн.*"),
        hit(
            "страх.*|страшно|страшнее|страшен.*|боя.*|боится|испуг.*|напугал.*|побаив.*|побоя.*|волн.*|пережива.*|тревож.*"
        ),
        hit("голод.*|изголод.*"),
        alone,
        noise,
        near("слух.*", "[а-я]*остр.*|усил.*|улучш.*|чут.*|тоньше|лучше"),
        hit("шаг.*|поступ[ьи]|поступью"),
        hit("копь.*|коп[еья]м|копи[ея].*"),
        dawn,
        removed,
        first(
            hit("[а-я]*тепл.*|[а-я]*гре[втлй].*|согре.*|грело|греет"),
            near("холод.*|прохлад.*", "уш.*|про[шп].*|исчез.*|отступ.*|уход.*"),
        ),
        hit("солн.*"),
        first(father_end, guard, sitter),
        guard,
        sitter,
        first(
            hit("бревн.*|пне|пен[еь]к.*"),
            near(
                "дерев[оаеу]|деревом|ствол.*",
                "повал.*|упав.*|завал.*|спил.*|свал.*|сруб.*|лежач.*|падав.*|лежав.*|слом.*",
                4,
            ),
        ),
    ]
    if explain:
        return [
            " ".join(tokens[max(0, i - 5) : i + 6]) if i is not None else ""
            for i in signals
        ]
    return [int(i is not None) for i in signals]
