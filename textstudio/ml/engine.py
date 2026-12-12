"""Интерфейс локального обучения, генерации и оценки для сервера."""

from collections import OrderedDict
from secrets import randbelow
from threading import Lock

from .corpus import build_corpus
from .generator import generate_sentences, render_paragraphs, topical_sentences
from .ngram import NGramModel
from .options import MAX_SEED, GenerationOptions, ModelError, bounded_integer, normalize_prompt
from .quality import evaluate_corpus, quality_report
from .text import topic_words, words_and_punctuation


MODEL_NAME = "Интерполированная словная n-граммная модель"
MODEL_ID = "word-ngram-interpolated-v1"
MAX_CACHE_MODELS = 4


class Engine:
    """Один экземпляр может обслуживать несколько HTTP-запросов."""

    def __init__(self):
        self._models = OrderedDict()
        self._lock = Lock()

    def _model(self, corpus, order):
        key = (corpus.fingerprint, order)
        # Модель после обучения читается без блокировки. Саму подготовку
        # сериализуем, чтобы параллельные запросы не строили один кэш дважды.
        with self._lock:
            model = self._models.get(key)
            if model is None:
                model = NGramModel(corpus.sentences, order)
                self._models[key] = model
                if len(self._models) > MAX_CACHE_MODELS:
                    self._models.popitem(last=False)
            else:
                self._models.move_to_end(key)
            return model

    def describe(self, *, domain="general", order=3, documents=()):
        bounded_integer(order, 2, 5, "Порядок n-грамм")
        corpus = build_corpus(domain, documents)
        model = self._model(corpus, order)
        return {
            **corpus.describe(),
            **model.summary(),
            "algorithm": MODEL_NAME,
            "model_id": MODEL_ID,
        }

    def generate(
        self, prompt, *, domain="general", order=3, temperature=0.85, top_k=18,
        max_words=95, seed=None, documents=(),
    ):
        options = GenerationOptions(domain, order, temperature, top_k, max_words, seed)
        normalized = normalize_prompt(prompt)
        actual_seed = seed if seed is not None else randbelow(MAX_SEED + 1)
        corpus = build_corpus(domain, documents)
        model = self._model(corpus, options.order)
        requested = topic_words(words_and_punctuation(normalized))
        related = topical_sentences(model, corpus, requested)
        # На тематической выборке проверяем длинные переходы по корпусу,
        # сохраняя выбранный пользователем порядок для расчёта вероятностей.
        active_model = NGramModel(related, 5) if related else model
        candidates = generate_sentences(active_model, requested, options, actual_seed)
        if not candidates and related:
            candidates = generate_sentences(model, requested, options, actual_seed)
        if not candidates:
            candidates = generate_sentences(model, set(), options, actual_seed)
        if not candidates:
            raise ModelError("Не удалось построить предложение. Попробуйте повысить лимит слов.")
        metrics = quality_report(model, candidates, requested)
        metrics.update({
            "algorithm": MODEL_NAME,
            "model_id": MODEL_ID,
            "corpus_id": corpus.fingerprint[:12],
            "training_sentences": len(corpus.sentences),
            "vocabulary_size": model.word_vocabulary_size,
            "imported_sentences": corpus.imported_sentences,
        })
        return {
            "text": render_paragraphs(candidates),
            "domain": options.domain,
            "seed": actual_seed,
            "word_count": metrics["word_count"],
            "sentence_count": metrics["sentence_count"],
            "score": metrics["score"],
            "metrics": metrics,
        }

    def evaluate(self, *, domain="general", order=3, documents=(), seed=42):
        bounded_integer(order, 2, 5, "Порядок n-грамм")
        bounded_integer(seed, 0, MAX_SEED, "Начальное число")
        report = evaluate_corpus(build_corpus(domain, documents), order, seed)
        report["model_id"] = MODEL_ID
        return report
