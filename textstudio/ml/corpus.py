"""Формирование обучающего корпуса из встроенных и загруженных текстов."""

import hashlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from random import Random

from .options import DOMAIN_DETAILS, DOMAINS, ModelError, validate_domain
from .text import only_words, split_sentences, training_sentence


MAX_DOCUMENTS = 30
MAX_DOCUMENT_CHARS = 250_000
MAX_CORPUS_CHARS = 1_000_000
# Лимит учитывает 1 000 встроенных предложений и до 2 500 новых предложений пользователя.
MAX_SENTENCES = 3_500
MIN_CORPUS_SENTENCES = 15
MIN_DOCUMENT_WORDS = 8

DATA_PATH = Path(__file__).resolve().parent / "data"


@dataclass(frozen=True, slots=True)
class Corpus:
    domain: str
    sentences: tuple[tuple[str, ...], ...]
    builtin_sentences: int
    imported_documents: int
    imported_sentences: int
    duplicate_sentences: int
    discarded_sentences: int
    fingerprint: str

    def describe(self):
        return {
            "domain": self.domain,
            "domain_label": DOMAINS[self.domain],
            "domain_description": DOMAIN_DETAILS[self.domain],
            "total_sentences": len(self.sentences),
            "builtin_sentences": self.builtin_sentences,
            "imported_documents": self.imported_documents,
            "imported_sentences": self.imported_sentences,
            "duplicate_sentences": self.duplicate_sentences,
            "discarded_sentences": self.discarded_sentences,
            "corpus_id": self.fingerprint[:12],
        }


@lru_cache(maxsize=len(DOMAINS))
def read_builtin(domain):
    validate_domain(domain)
    try:
        return (DATA_PATH / f"{domain}.txt").read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        raise ModelError("Встроенный тематический корпус недоступен.") from error


def validate_document(text):
    if not isinstance(text, str):
        raise ModelError("Для корпуса требуется текстовый документ в UTF-8.")
    if not text.strip():
        raise ModelError("Текст документа пуст.")
    if len(text) > MAX_DOCUMENT_CHARS:
        raise ModelError(f"Лимит текста одного документа — {MAX_DOCUMENT_CHARS} символов.")
    return text


def _training_sentences(text):
    for sentence in split_sentences(text):
        yield training_sentence(sentence)


def document_statistics(text):
    validated = validate_document(text)
    sentences = list(_training_sentences(validated))
    usable = [sentence for sentence in sentences if sentence]
    word_count = sum(len(only_words(sentence)) for sentence in usable)
    if word_count < MIN_DOCUMENT_WORDS:
        raise ModelError("Добавьте хотя бы восемь слов в связных предложениях.")
    return {
        "characters": len(validated),
        "sentences": len(usable),
        "words": word_count,
        "discarded_sentences": len(sentences) - len(usable),
    }


def _sentence_keys(text):
    # Различия в пунктуации не создают отдельные обучающие предложения.
    return (only_words(sentence) for sentence in _training_sentences(text) if sentence)


@lru_cache(maxsize=len(DOMAINS))
def _builtin_sentence_keys(domain):
    return frozenset(_sentence_keys(read_builtin(domain)))


def _capacity_error(domain=None):
    genre = f" «{DOMAINS[domain]}»" if domain is not None else ""
    return ModelError(
        f"Вместе со встроенным корпусом{genre} допускается не более {MAX_SENTENCES} "
        "уникальных предложений. Сократите файл или удалите часть загруженных документов."
    )


def validate_corpus_capacity(documents):
    """Проверяет объём пользовательского корпуса для каждого доступного жанра."""
    imported = set()
    for document in documents:
        for key in _sentence_keys(document):
            imported.add(key)
            if len(imported) > MAX_SENTENCES:
                raise _capacity_error()
    # Пользователь выбирает жанр при генерации, после сохранения корпуса.
    # Встроенные предложения, уже встретившиеся в файлах, считаем один раз.
    for domain in DOMAINS:
        builtin_only = _builtin_sentence_keys(domain) - imported
        if len(imported) + len(builtin_only) > MAX_SENTENCES:
            raise _capacity_error(domain)


def _fingerprint(domain, sentences):
    digest = hashlib.sha256(domain.encode("utf-8"))
    # Служебные разделители отделяют границы токенов и предложений в ключе кэша.
    for sentence in sentences:
        digest.update(b"\x1e")
        digest.update("\x1f".join(sentence).encode("utf-8"))
    return digest.hexdigest()


def build_corpus(domain, documents=()):
    validate_domain(domain)
    if isinstance(documents, (str, bytes)):
        raise ModelError("Документы корпуса должны передаваться отдельными текстами.")
    sentence_list = []
    seen = set()
    duplicates = 0
    discarded = 0
    imported_documents = 0
    imported_chars = 0

    def append_text(text):
        nonlocal duplicates, discarded
        for sentence in _training_sentences(text):
            if not sentence:
                discarded += 1
                continue
            # Маркер конца не участвует в определении дубликата. Это убирает
            # варианты исходной фразы, отличающиеся только оформлением.
            key = only_words(sentence)
            if key in seen:
                duplicates += 1
                continue
            if len(sentence_list) >= MAX_SENTENCES:
                raise _capacity_error(domain)
            seen.add(key)
            sentence_list.append(sentence)

    append_text(read_builtin(domain))
    builtin = len(sentence_list)
    if builtin < MIN_CORPUS_SENTENCES:
        raise ModelError("Встроенный корпус содержит слишком мало предложений для обучения.")

    try:
        document_iter = iter(documents)
    except TypeError as error:
        raise ModelError("Документы корпуса должны передаваться отдельными текстами.") from error
    for document in document_iter:
        if imported_documents >= MAX_DOCUMENTS:
            raise ModelError(f"Для обучения можно объединить до {MAX_DOCUMENTS} документов.")
        validated = validate_document(document)
        imported_documents += 1
        imported_chars += len(validated)
        if imported_chars > MAX_CORPUS_CHARS:
            raise ModelError(f"Суммарный лимит документов — {MAX_CORPUS_CHARS} символов.")
        append_text(validated)

    sentences = tuple(sentence_list)
    return Corpus(
        domain=domain,
        sentences=sentences,
        builtin_sentences=builtin,
        imported_documents=imported_documents,
        imported_sentences=len(sentences) - builtin,
        duplicate_sentences=duplicates,
        discarded_sentences=discarded,
        fingerprint=_fingerprint(domain, sentences),
    )


def split_corpus(corpus, seed):
    """Держит исходное предложение целиком в одной из двух выборок."""
    if len(corpus.sentences) < MIN_CORPUS_SENTENCES:
        raise ModelError("Для оценки требуется дополнительный учебный материал.")
    rng = Random(seed)
    # Распределяем встроенный и загруженный материал по отдельности, когда
    # объём позволяет. Одиночный импорт остаётся в обучающей выборке.
    builtin = list(corpus.sentences[:corpus.builtin_sentences])
    imported = list(corpus.sentences[corpus.builtin_sentences:])
    train = []
    test = []
    for group in (builtin, imported):
        if not group:
            continue
        rng.shuffle(group)
        test_size = max(1, len(group) // 5) if len(group) >= 5 else 0
        test.extend(group[:test_size])
        train.extend(group[test_size:])
    return tuple(train), tuple(test)
