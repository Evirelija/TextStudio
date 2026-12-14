"""Разбиение русского текста и обратное форматирование токенов."""

import re
import unicodedata


BEGIN = "<начало>"
END = "<конец>"
UNKNOWN = "<неизвестно>"
TERMINATORS = frozenset({".", "!", "?", "…"})
PROTECTED_DOT = "\ue000"


# Точечные исправления подтверждённых артефактов извлечения из публикаций.
# Применяем их только при обучении. Исходные материалы и ввод пользователя не меняются.
TRAINING_REPAIRS = (
    (re.compile(r"\bвозмо[^\S\r\n]+жность\b", re.IGNORECASE), "возможность"),
    (re.compile(r"\bвслед[^\S\r\n]*[-‐‑][^\S\r\n]*ствие\b", re.IGNORECASE), "вследствие"),
    (re.compile(r"\bтехнологи[^\S\r\n]*[-‐‑][^\S\r\n]*ческий\b", re.IGNORECASE), "технологический"),
    (
        re.compile(r"\bсоциально[^\S\r\n]*[-‐‑][^\S\r\n]*(экономическ[а-яё]+)\b", re.IGNORECASE),
        r"социально-\1",
    ),
)

# [^\W\d_] обозначает букву Юникода без цифр и знака подчёркивания.
# Дефис между буквами входит в одно слово. Длинное тире остаётся токеном.
TOKEN_PATTERN = re.compile(
    r"\d+(?:[.,]\d+)?(?:%)?|[^\W\d_]+(?:[-’'][^\W\d_]+)*|…|[.!?,:;«»„“()\[\]—–\-]",
    re.UNICODE,
)

SHORT_FORMS = re.compile(
    r"\b(?:т\.\s*[депкчн]|им|руб|коп|см|рис|стр|гг|гл|млн|млрд|тыс|ред)\.",
    re.IGNORECASE,
)
INITIALS = re.compile(r"(?<!\w)[А-ЯЁ]\.(?=\s*[А-ЯЁ])")
DECIMAL_DOT = re.compile(r"(?<=\d)\.(?=\d)")
SENTENCE_BOUNDARY = re.compile(r"[.!?…]+[»”’\])]*\s*|\n+")
RUSSIAN = re.compile(r"[а-яё-]+\Z")
STEM_SUFFIXES = tuple(
    sorted(
        (
            "иями", "ями", "ами", "ого", "ему", "ому", "ыми", "ими", "остью", "ость",
            "ениях", "ений", "ение", "ении", "ские", "ских", "ский", "ская", "ского",
            "ироваться", "ировать", "уется", "аться", "яться", "иться", "ались",
            "ились", "ялись", "ете", "ите", "ать", "ять", "ить", "ают", "яют",
            "ило", "или", "ала", "али", "ует", "уют", "ию", "ия", "ии", "ие", "ий", "ая",
            "ое", "ые", "ей", "ой", "ый", "ых", "ую", "ым", "ом", "ем", "ам", "ям", "ах",
            "ях", "ев", "ов", "ью", "а", "я", "у", "ю", "е", "и", "о", "ы", "ь",
        ),
        key=len,
        reverse=True,
    )
)
STOP_WORDS = frozenset(
    "и в во на с со к ко по о об от до не ни для это как так чем что чтобы где кто какой какую "
    "какая которое которые можно может когда если ли же бы или но есть еще ещё уже быть мы вы "
    "он она они наш ваш свой при над под из без через за у все всё этот эта эти того том тут "
    "там тоже здесь лишь только очень каждый более менее важно почему сделать нужен нужна "
    "нужно надо какие сначала затем то его ее её их пожалуйста расскажи написать текст ".split()
)
LEFT_ATTACH = frozenset({".", ",", "!", "?", "…", ":", ";", "»", "“", ")", "]"})
RIGHT_ATTACH = frozenset({"«", "„", "(", "["})
OPENERS = {"«": "»", "„": "“", "(": ")", "[": "]"}
CLOSERS = frozenset(OPENERS.values())


def normalize_text(text):
    normalized = unicodedata.normalize("NFC", text).replace("\r\n", "\n")
    normalized = normalized.replace("\r", "\n").replace("\xa0", " ")
    normalized = normalized.replace("‐", "-").replace("‑", "-")
    return normalized.replace("\ufeff", "")


def words_and_punctuation(text):
    return tuple(match.group().lower() for match in TOKEN_PATTERN.finditer(normalize_text(text)))


def is_word(token):
    return bool(token) and (token[0].isalpha() or token[0].isdecimal()) and token not in {
        BEGIN, END, UNKNOWN,
    }


def only_words(tokens):
    return tuple(token for token in tokens if is_word(token))


def count_words(text):
    return sum(is_word(token) for token in words_and_punctuation(text))


def _protect_dots(match):
    return match.group().replace(".", PROTECTED_DOT)


def split_sentences(text):
    # В десятичных числах и распространённых сокращениях точка не заканчивает предложение.
    normalized = normalize_text(text).replace(PROTECTED_DOT, " ")
    protected = SHORT_FORMS.sub(_protect_dots, normalized)
    protected = INITIALS.sub(_protect_dots, protected)
    protected = DECIMAL_DOT.sub(PROTECTED_DOT, protected)
    start = 0
    for boundary in SENTENCE_BOUNDARY.finditer(protected):
        sentence = protected[start:boundary.end()].replace(PROTECTED_DOT, ".").strip()
        if sentence:
            yield sentence
        start = boundary.end()
    tail = protected[start:].replace(PROTECTED_DOT, ".").strip()
    if tail:
        yield tail


def training_sentence(text):
    for pattern, replacement in TRAINING_REPAIRS:
        text = pattern.sub(replacement, text)
    tokens = list(words_and_punctuation(text))
    while tokens and not is_word(tokens[0]) and tokens[0] not in RIGHT_ATTACH:
        tokens.pop(0)
    while tokens and tokens[-1] in {",", ":", ";", "-", "—", "–"}:
        tokens.pop()
    words = only_words(tokens)
    if len(words) < 4 or len(words) > 90:
        return ()
    if tokens[-1] not in TERMINATORS and not (
        tokens[-1] in CLOSERS and tokens[-2] in TERMINATORS
    ):
        tokens.append(".")
    return tuple(tokens)


def stem(word):
    # Лёгкая нормализация служит только поиску темы. Модель хранит исходные словоформы.
    normalized = word.lower().replace("ё", "е")
    if len(normalized) < 5 or not RUSSIAN.fullmatch(normalized):
        return normalized
    for suffix in STEM_SUFFIXES:
        if normalized.endswith(suffix) and len(normalized) - len(suffix) >= 4:
            return normalized[:-len(suffix)]
    return normalized


def topic_words(tokens):
    return {
        stem(token)
        for token in only_words(tokens)
        if len(token) >= 3 and token not in STOP_WORDS and token[0].isalpha()
    }


def word_bigrams(tokens):
    words = only_words(tokens)
    return set(zip(words, words[1:]))


def title_case(text):
    for position, character in enumerate(text):
        if character.isalpha():
            return text[:position] + character.upper() + text[position + 1:]
    return text


def render_sentence(tokens):
    # Модель предсказывает пунктуацию вместе со словами. При восстановлении строки
    # закрываем только действительно открытые кавычки и скобки.
    rendered = []
    pending = []
    previous = ""
    for token in tokens:
        if token in {BEGIN, END, UNKNOWN}:
            continue
        if token in CLOSERS:
            if not pending or pending[-1] != token:
                continue
            pending.pop()
        if token in OPENERS:
            pending.append(OPENERS[token])
        if rendered and token not in LEFT_ATTACH and previous not in RIGHT_ATTACH:
            rendered.append(" ")
        rendered.append(token)
        previous = token
    while rendered and rendered[-1] in {",", ":", ";", "-", "—", "–", " "}:
        rendered.pop()
    rendered.extend(reversed(pending))
    text = "".join(rendered).strip()
    if not text:
        return ""
    if text.rstrip("»“)]")[-1:] not in TERMINATORS:
        text += "."
    return title_case(text)
