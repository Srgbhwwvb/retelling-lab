"""Twenty-four independent binary observations and six scene templates."""

import re
from collections import Counter
from functools import lru_cache

import numpy as np

SCENES = ["Обряд", "Испытание", "Опасность", "Звуки", "Утро", "Развязка"]
NAMES = [
    "Обычай",
    "Взросление",
    "Африка",
    "Племя",
    "Лес",
    "Ночь",
    "Закрытые глаза",
    "Тёмная повязка",
    "Звери",
    "Страх",
    "Голод зверей",
    "Одиночество",
    "Звуки",
    "Острый слух",
    "Шаги",
    "Копьё",
    "Рассвет",
    "Снял повязку",
    "Потепление",
    "Солнце",
    "Отец рядом",
    "Охранял",
    "Отец сидел",
    "Поваленное дерево",
]
PROMPTS = [
    "В племени был обычай, обряд инициации.",
    "Мальчик должен стать взрослым мужчиной.",
    "Эта история произошла в Африке.",
    "Люди жили в племени.",
    "Сын отправился в джунгли, в лес.",
    "Нужно провести всю ночь до утра.",
    "Мальчику завязали глаза повязкой.",
    "Повязка была из чёрной тёмной ткани.",
    "Вокруг бродили дикие животные, звери.",
    "Мальчику было страшно, он боялся.",
    "В это время звери были особенно голодны.",
    "Мальчик думал, что он совсем один.",
    "Юноша слышал вокруг звуки, шорохи зверей.",
    "У мальчика обострился слух.",
    "Были слышны шаги животных.",
    "Мальчик держал копьё в руках.",
    "Кончилась ночь и наступило утро.",
    "Юноша снял повязку с глаз.",
    "Ушла ночная прохлада и стало теплее.",
    "Появились первые лучи солнца.",
    "Оказалось, что отец всё время был рядом.",
    "Отец всю ночь охранял и защищал сына.",
    "Рядом сидел его отец.",
    "Дерево было повалено, оно лежало на земле.",
]
LITERAL = (
    "обычай мужчина африканский племя джунгли ночь повязка черный зверь "
    "бояться голодный один шорох слух шаг копье утро сдернуть греть солнце "
    "неподалеку охранять сидеть повалить"
).split()


def words(s):
    return re.findall("[а-яa-z0-9]+", s.lower().replace("ё", "е"))


@lru_cache(maxsize=1)
def morph():
    import pymorphy3

    return pymorphy3.MorphAnalyzer()


@lru_cache(maxsize=50000)
def lemma(w):
    return morph().parse(w)[0].normal_form.replace("ё", "е")


def lexical(origin, text):
    src, dst = words(origin), words(text)

    def recall(a, b):
        return sum((Counter(a) & Counter(b)).values()) / len(a)

    a, b = list(map(lemma, src)), list(map(lemma, dst))
    return [len(dst), recall(src, dst), recall(a, b)], [int(w in b) for w in LITERAL]


def scenes(bits):
    b = np.asarray(bits, dtype=bool)
    s = b[..., ::4] & b[..., 1::4]
    s[..., 1] &= b[..., 6]
    s[..., 3] = b[..., 12] & (b[..., 13] | b[..., 14])
    return s.astype(int)


def dynamics(b):
    b = np.asarray(b, dtype=float)
    if b.shape[-2:] != (4, 24) or not np.isin(b, [0, 1]).all():
        raise ValueError("Ожидается цепочка 4 × 24 из нулей и единиц")
    c = 100 * b.mean(-1)
    delta = np.diff(b, axis=-2)
    d = b[..., :1, :] - b[..., 1:, :]
    return dict(
        coverage=c,
        loss=c[..., 0] - c[..., 1:].mean(-1),
        end=c[..., 0] - c[..., -1],
        missing=100 * np.maximum(d, 0).mean((-1, -2)),
        added=100 * np.maximum(-d, 0).mean((-1, -2)),
        gone=(delta < 0).sum(-1),
        gained=(delta > 0).sum(-1),
        turnover=100 * np.abs(delta).mean((-1, -2)),
        scenes=scenes(b),
    )


def fragments(s):
    # Overlapping windows are robust to long, barely punctuated transcripts.
    tokens = words(s)
    return [" ".join(tokens[i : i + 16]) for i in range(0, max(1, len(tokens) - 6), 8)]


def embeddings(origin, texts, folder):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = 2
    cfg.inter_op_num_threads = 1
    model = ort.InferenceSession(
        str(folder / "model.onnx"), cfg, providers=["CPUExecutionProvider"]
    )
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))

    def vector(s):
        ids = np.asarray([tok.encode("query: " + s).ids], dtype=np.int64)
        if ids.size > 512:
            raise ValueError("Превышен лимит E5")
        v = model.run(
            None,
            dict(
                input_ids=ids,
                attention_mask=np.ones_like(ids),
                token_type_ids=np.zeros_like(ids),
            ),
        )[0][0].mean(0)
        return v / np.linalg.norm(v)

    ref, prompts = vector(origin), np.stack(list(map(vector, PROMPTS)))
    full, local = [], []
    for s in texts:
        full.append(float(vector(s) @ ref))
        local.append((np.stack(list(map(vector, fragments(s)))) @ prompts.T).max(0))
    return np.array(full), np.array(local)
