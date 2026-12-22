"""Conservative post-hoc flags for conflicting roles, negation and time.

A flag concerns a relation between details. It never erases a detail or
changes the coverage index. It can be accepted or dismissed by a reader.
"""

import re

import numpy as np

from features import scenes, words
from refined import detect

DAD = r"(?:отец|папа|дед|дедушка|старик|брат)"
BOY = r"(?:мальчик|сын|юноша|ребенок|парень|подросток)"
BEAST = r"(?:звери|животные|хищники)"
GUARD = r"(?:охранял|оберегал|защищал|стерег|сторожил)"
SLEEP = r"(?:провел|пробыл|остался|просидел|проспал|ночевал|переночевал)"
CLOTH = r"(?:повязк\w*|глаз\w*|плат\w*)"


def conflicts(text):
    s = " ".join(words(text))

    def hit(*patterns):
        return any(re.search(r"\b(?:" + p + r")\b", s) is not None for p in patterns)

    def linked(a, b, n=3):
        return rf"{a}(?: \w+){{0,{n}}} {b}"

    ritual = hit(
        r"не (?:надо|нужно|требуется)(?: \w+){0,4} (?:обряд|ритуал|инициацию)",
        r"не (?:для |ради )?(?:превращени\w*|посвящени\w*|переход\w*)",
        r"(?:обряд|ритуал|обычай|традиция) (?:был |была )?(?:в честь|поминать|праздновать)",
    )
    # A parent taking a boy to the forest is allowed. A parent spending the
    # night there separately from the child is a different relation.
    other_actor = hit(
        linked(DAD, SLEEP, 2),
        linked(DAD, r"(?:ходил|ушел|отправился) в лес", 1),
        linked(DAD, r"(?:завязал|закрыл) себе глаза", 1),
        linked(SLEEP, DAD, 0),
    )
    boy_present = hit(
        linked(BOY, SLEEP, 3),
        r"с сыном|с отцом|вместе с (?:мальчиком|сыном)|они (?:просидели|провели)",
    )
    trial = (other_actor and not boy_present) or hit(
        r"без (?:черной |темной )?повязки",
        r"с открытыми глазами",
        r"на ночь (?:они )?(?:вернулись|ушли|вернулся|ушел|остался) (?:домой|дома|в деревню)",
        r"(?:ночью|ночь) (?:дома|в деревне)",
        r"(?:завязали|закрыли) глаза (?:лишь |только )?утром",
        r"(?:утром|днем)(?: \w+){0,5} (?:завязали|закрыли|завязал) (?:ему )?глаза",
        r"не (?:провел|ночевал|остался) (?:ночь )?в лесу",
    )
    danger = hit(
        linked(BEAST, r"(?:боялись|испугались|пугались)", 1),
        linked(
            BOY, r"(?:пугал|напугал|испугал) (?:диких )?(?:зверей|животных|хищников)", 2
        ),
        r"страшно (?:было )?(?:его )?(?:отцу|папе)",
        r"страх перед (?:мальчиком|юношей|сыном)",
        r"не (?:боялся|испугался)(?: \w+){0,3} (?:звери|зверей|животных|хищников)",
        r"(?:зверей|животных|хищников) не боялся",
    )
    sound = hit(
        linked(DAD, r"(?:услышал|слышал|различал)", 2),
        linked(BEAST, r"(?:различали|слышали|услышали)", 2),
        r"(?:у |только у )(?:папы|отца)(?: \w+){0,3} слух",
        r"слух был (?:только )?у (?:отца|папы)",
        r"не (?:услышал|слышал|различал)(?: \w+){0,3} шаг\w*",
        r"(?:услышит|ждал|ожидал)(?: \w+){0,2} шаг\w*",
    )
    morning = hit(
        r"(?:снял|сорвал|стянул|развязал)(?: \w+){0,4} (?:вечером|до рассвета|до того как наступило утро)",
        linked(DAD, r"(?:снял|сорвал|стянул|развязал)(?: \w+){0,4} " + CLOTH, 2),
        r"(?:не смог|не стал|передумал)(?: \w+){0,2} (?:снять|стянуть|развязать)",
    )
    final = hit(
        linked(BOY, GUARD + r" (?:своего )?(?:отца|папу)", 5),
        linked(GUARD, r"(?:старший брат|сосед|дедушка|дед|сторож)", 1),
        linked(GUARD, r"(?:лошадей|дом|стадо|деревню|хижину)", 0),
        r"(?:собирался|хотел) (?:охранять|защищать|оберегать)",
        r"(?:отец|папа) (?:вернулся|пришел|появился) (?:лишь |только )?утром",
    )
    return [int(x) for x in (ritual, trial, danger, sound, morning, final)]


def guarded(text):
    return scenes(detect(text)) * (1 - np.asarray(conflicts(text)))
