"""Статистическая языковая модель, обучаемая подсчётом n-грамм."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import log, log1p

from .text import BEGIN, END, UNKNOWN, is_word, only_words, stem, topic_words


UNIGRAM_SMOOTHING = 0.2
CONTEXT_PRIOR = 4.0
CONTEXT_SMOOTHING = 1.4
UNIGRAM_PROPOSALS = 12


@dataclass(frozen=True, slots=True)
class Anchor:
    prefix: tuple[str, ...]
    vocabulary: frozenset[str]


@dataclass(frozen=True, slots=True)
class ContextCounts:
    tokens: Counter
    total: int
    interpolation_weight: float

    @classmethod
    def build(cls, counts):
        total = counts.total()
        diversity = len(counts)
        # Вес выше у контекстов с большим числом наблюдений и устойчивым
        # набором продолжений. Остальная вероятностная масса идёт на сглаживание.
        weight = total / (total + CONTEXT_PRIOR + CONTEXT_SMOOTHING * diversity)
        return cls(tokens=counts, total=total, interpolation_weight=weight)

    def frequency(self, token):
        return self.tokens.get(token, 0) / self.total


class NGramModel:
    """Хранит частоты, в том числе контексты более низких порядков."""

    def __init__(self, sentences, order):
        self.order = order
        self.sentence_count = len(sentences)
        self._unigrams = Counter()
        self.word_counts = Counter()
        self.topic_frequency = Counter()
        self.reference_sentences = set()
        self.anchors = []
        tables = [defaultdict(Counter) for _ in range(order)]
        for sentence in sentences:
            self._add_sentence(sentence, tables)
        self._contexts = [
            {history: ContextCounts.build(counts) for history, counts in table.items()}
            for table in tables
        ]
        self.vocabulary = frozenset(self._unigrams) | {UNKNOWN}
        self._unigram_denominator = self._unigrams.total() + (
            UNIGRAM_SMOOTHING * len(self.vocabulary)
        )
        self._common_tokens = tuple(
            token for token, _ in self._unigrams.most_common(UNIGRAM_PROPOSALS)
        )

    def _add_sentence(self, sentence, tables):
        words = only_words(sentence)
        self.word_counts.update(words)
        vocabulary = topic_words(sentence)
        self.topic_frequency.update(vocabulary)
        self.reference_sentences.add(words)
        self.anchors.append(Anchor(tuple(sentence[:9]), frozenset(vocabulary)))

        # Начальные маркеры представляют пустую историю, конечный является
        # обычной целью обучения. В словарь предсказываемых начал не включаем.
        padding = (BEGIN,) * (self.order - 1)
        sequence = padding + sentence + (END,)
        for index in range(len(padding), len(sequence)):
            token = sequence[index]
            self._unigrams[token] += 1
            for size in range(1, self.order):
                history = sequence[index - size:index]
                tables[size][history][token] += 1

    @property
    def context_count(self):
        return sum(len(level) for level in self._contexts)

    @property
    def word_vocabulary_size(self):
        return len(self.word_counts)

    def summary(self):
        return {
            "order": self.order,
            "vocabulary_size": self.word_vocabulary_size,
            "training_tokens": self.word_counts.total(),
            "context_count": self.context_count,
            "contexts_by_order": {
                str(size + 1): len(self._contexts[size]) for size in range(1, self.order)
            },
        }

    def topic_weight(self, keyword):
        count = self.topic_frequency.get(keyword, 0)
        return log1p(self.sentence_count / (count + 1))

    def probability(self, token, history=(), order=None):
        if token not in self.vocabulary:
            token = UNKNOWN
        effective_order = self.order if order is None else min(self.order, order)
        entries = self._history_entries(history, effective_order)
        return self._interpolated_probability(token, entries)

    def _history_entries(self, history, order):
        # Идём от коротких контекстов к длинным. Невстречавшийся контекст
        # никак не изменяет распределение более низкого порядка.
        entries = []
        end = min(len(history), order - 1)
        for size in range(1, end + 1):
            counts = self._contexts[size].get(tuple(history[-size:]))
            if counts is not None:
                entries.append(counts)
        return entries

    def _interpolated_probability(self, token, entries):
        base_count = self._unigrams.get(token, 0)
        chance = (base_count + UNIGRAM_SMOOTHING) / self._unigram_denominator
        for counts in entries:
            weight = counts.interpolation_weight
            chance = weight * counts.frequency(token) + (1 - weight) * chance
        return chance

    def next_tokens(self, history):
        # На этапе генерации кандидаты берутся из знакомых продолжений
        # и небольшой группы частых слов. Для оценки perplexity используется
        # полное нормированное распределение, а не это сокращённое множество.
        entries = self._history_entries(history, self.order)
        tokens = set(self._common_tokens)
        local = set()
        for counts in entries:
            tokens.update(counts.tokens)
        if entries:
            local = set(entries[-1].tokens)
        tokens.discard(UNKNOWN)
        values = [
            (token, self._interpolated_probability(token, entries), token in local)
            for token in tokens
        ]
        return sorted(values, key=lambda option: (-option[1], option[0]))

    def opening_options(self, topics, word_limit):
        if not topics:
            return ()
        ranked = {}
        for anchor in self.anchors:
            overlap = anchor.vocabulary & topics
            if not overlap:
                continue
            budget = min(5, word_limit // 3)
            if budget < 2:
                continue
            prefix = []
            direct_hits = set()
            words = 0
            for token in anchor.prefix:
                prefix.append(token)
                if is_word(token):
                    words += 1
                    key = stem(token)
                    if key in topics:
                        direct_hits.add(key)
                if words >= budget or (words >= 3 and direct_hits):
                    break
            if words < 2:
                continue
            score = sum(self.topic_weight(key) for key in sorted(overlap))
            score += sum(self.topic_weight(key) * 0.5 for key in sorted(direct_hits))
            key = tuple(prefix)
            ranked[key] = max(score, ranked.get(key, 0))
        return tuple(sorted(ranked.items(), key=lambda pair: (-pair[1], pair[0]))[:20])

    def loss(self, sentence, order=None):
        history = [BEGIN] * (self.order - 1)
        negative_log_likelihood = 0.0
        target_count = 0
        for word in (*sentence, END):
            negative_log_likelihood -= log(self.probability(word, history, order))
            target_count += 1
            history.append(word if word in self.vocabulary else UNKNOWN)
        return negative_log_likelihood, target_count
