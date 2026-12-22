"""Version 2 of the fixed-story detector. Never reads codes, scores or labels."""

import re

from features import words
from rules import detect as legacy


def detect(text, explain=False, mode="full"):
    if mode not in {"sense", "context", "full"}:
        raise ValueError(mode)
    tokens = words(text)
    s = " ".join(tokens)
    evidence = legacy(text, True)

    def match(expr):
        return re.search(r"\b(?:" + expr + r")\b", s)

    def sethit(index, m):
        if not m:
            evidence[index] = ""
            return
        i = s[: m.start()].count(" ")
        end = i + len(m.group().split())
        evidence[index] = " ".join(tokens[max(0, i - 5) : end + 5])

    def add(index, expr):
        if not evidence[index] and (m := match(expr)):
            sethit(index, m)

    if mode in {"sense", "full"}:
        add(0, r"инициализац\w*|(?:было|существовало) (?:такое )?понятие")
        add(9, r"пугал\w*|перепуга\w*|страшный момент|опасался|страшновато")
        add(11, r"в одиночку|одному|наедине|одиночеств\w*")
        add(12, r"слуша\w*(?: \w+){0,3} (?:голос\w*|пени\w*|пень\w*|шум\w*|рык\w*)")
        add(
            13,
            r"(?:ясн\w*|лучше|отчетлив\w*|острее|остро|чутко)(?: \w+){0,2} слыш\w*|слыш\w* (?:яснее|лучше|острее|четче)",
        )
        add(
            16,
            r"света(?:ло|ет|ть)|рассвет\w*|(?:взош\w*|встав\w*|поднял\w*|вышл\w*) (?:солнц\w*|солнышк\w*)|(?:солнц\w*|солнышк\w*) (?:взош\w*|встав\w*|встал\w*|поднял\w*)",
        )
        if evidence[18] and evidence[19]:
            add(16, r"прохлад\w*|холод\w*")
        add(
            17,
            r"(?:сняв|развязав|сдернув|стянув|сорвав|открывает|развязал)(?: \w+){0,3} (?:глаза|повяз\w*|ткан\w*|платок)|(?:завязал|завязали|повязал)(?: \w+){0,3} глаз\w* .{1,260}?(?:открыв|открыл) глаза",
        )
        add(
            20,
            r"(?:отец|папа) (?:отпугивал|отогнал|прогнал) (?:от сына )?(?:зверей|животных|хищников)",
        )
        if evidence[20]:
            add(21, r"отпуг\w*(?: \w+){0,5} (?:звер\w*|животн\w*|хищн\w*)")
        if match(r"пахан\w*"):
            add(20, r"пахан\w*")
            add(21, r"охраня\w*|защища\w*")
            add(22, r"сид\w* пахан\w*")
    if mode in {"context", "full"}:
        # Distinguish testing for fear from the narrator describing fear.
        if match(r"провер\w*(?: \w+){0,5} (?:страх|боязнь)") and not match(
            r"боял\w*|страшно|напуг\w*|волн\w*|испуг\w*|чувствовал страх"
        ):
            sethit(9, None)
        if match(r"(?:мужчин\w*|мужик\w*)") and not match(
            r"взросл\w*|член\w*|совершеннолет\w*|мужчиной|мужчиною|мужиком|в мужчин\w*|из (?:\w+ ){0,3}(?:мальчик\w*|ребен\w*|детск\w*)(?: \w+){0,3} (?:мужик\w*|мужчин\w*)|сделать(?: \w+){0,4} мужчин\w*"
        ):
            sethit(1, None)
        if match(
            r"один из|одного из|не один|одному (?:парню|юноше|мальчику|ребенку)"
        ) and not match(
            r"остал\w* (?:совсем )?один|остав\w*(?: \w+){0,4} одного|в одиночку|наедине|один в лесу|один на один|совсем один|ни души"
        ):
            sethit(11, None)
        if (
            match(r"одному")
            and not match(
                r"(?:одному (?:в|на|с|то)|ночь одному|остаться одному|наедине|остал\w* один|одного|в одиночку|ни души|совсем один)"
            )
            and "один" not in tokens
        ):
            sethit(11, None)
        if match(r"пне|пенек|пеньке") and not match(
            r"бревн\w*|(?:упав\w*|повал\w*|свал\w*) дерев\w*"
        ):
            sethit(23, None)
        if match(r"открыл глаза") and not match(
            r"завяз\w*|перевяз\w*|повяз\w*|платок|ткан\w*|развяз\w*"
        ):
            sethit(17, None)
        if match(
            r"(?:папа|отец)(?: сам| ему| затем| уже| быстро){0,2} (?:развязал|снял|стянул|сдернул)"
        ) and not match(r"(?:сын|юноша|мальчик) (?:сам )?(?:снял|стянул)"):
            sethit(17, None)
        if match(
            r"(?:не|хотел|пытался) (?:снял|снимал|снять|развязать|срывал)"
        ) and not match(r"(?<!не )(?:снял|сдернул|сорвал|развязал)"):
            sethit(17, None)
        if match(
            r"наступил день когда|настал день когда|и вот (?:настал|наступил) (?:один )?день"
        ) and not match(
            r"утр\w*|наутро|света\w*|рассвет\w*|ночь (?:прошла|закончилась)|прошла (?:вся )?ночь"
        ):
            sethit(16, None)
    return evidence if explain else [int(bool(v)) for v in evidence]
