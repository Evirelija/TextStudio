"""Ранжирование высказываний и измерение качества текста и модели."""

from collections import Counter
from dataclasses import dataclass
from math import exp

from .corpus import split_corpus
from .ngram import NGramModel
from .text import only_words, topic_words, word_bigrams


@dataclass(frozen=True, slots=True)
class Candidate:
    tokens: tuple[str, ...]
    finished: bool


@dataclass(frozen=True, slots=True)
class CandidateScore:
    total: float
    relevance: float
    continuity: float
    fluency: float
    novelty: float
    repetition: float


def _fraction(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def _weighted_overlap(words, requested, weights):
    available_weight = sum(weights[key] for key in sorted(words & requested))
    desired_weight = sum(weights[key] for key in sorted(requested))
    return _fraction(available_weight, desired_weight)


def rank_candidate(model, candidate, priority_topics, continuity_topics, used_bigrams):
    tokens = candidate.tokens
    words = only_words(tokens)
    keywords = topic_words(tokens)
    weights = {key: model.topic_weight(key) for key in priority_topics | continuity_topics}
    relevance = _weighted_overlap(keywords, priority_topics, weights)
    continuity = _weighted_overlap(keywords, continuity_topics, weights)
    negative_log_likelihood, token_count = model.loss(tokens)
    cross_entropy = negative_log_likelihood / token_count
    # Сжатие среднего log-loss сохраняет порядок высокой и низкой связности
    # и позволяет сочетать его с эвристическими компонентами в интервале [0, 1].
    fluency = exp(-cross_entropy / 2)
    bigrams = word_bigrams(tokens)
    repetition = _fraction(len(bigrams & used_bigrams), len(bigrams))
    repeated_words = sum(count - 2 for count in Counter(words).values() if count > 2)
    novelty = 0.0 if words in model.reference_sentences else 1.0
    length_preference = max(0.0, 1 - abs(len(words) - 13) / 13)
    total = (
        0.39 * relevance
        + 0.16 * continuity
        + 0.52 * fluency
        + 0.03 * novelty
        + 0.07 * length_preference
        - 0.43 * repetition
        - min(0.15, 0.06 * repeated_words)
        - (0.15 if not candidate.finished else 0)
    )
    return CandidateScore(total, relevance, continuity, fluency, novelty, repetition)


def quality_report(model, candidates, requested):
    words = tuple(word for candidate in candidates for word in only_words(candidate.tokens))
    generated_topics = set().union(*(topic_words(item.tokens) for item in candidates))
    all_bigrams = Counter(zip(words, words[1:]))
    copied = sum(only_words(item.tokens) in model.reference_sentences for item in candidates)
    unfinished = sum(not item.finished for item in candidates)
    losses = [model.loss(item.tokens) for item in candidates]
    target_count = sum(count for _, count in losses)
    total_loss = sum(loss for loss, _ in losses)
    fluency = exp(-_fraction(total_loss, target_count) / 2) if target_count else 0
    corpus_topics = model.topic_frequency.keys()
    recognized = requested & corpus_topics
    matching = generated_topics & requested
    coverage = _fraction(len(matching), len(requested))
    lexical_diversity = _fraction(len(set(words)), len(words))
    bigram_diversity = _fraction(len(all_bigrams), all_bigrams.total())
    novelty = _fraction(len(candidates) - copied, len(candidates))
    completion = _fraction(len(candidates) - unfinished, len(candidates))
    quality = (
        0.36 * fluency
        + 0.23 * (coverage if requested else fluency)
        + 0.13 * lexical_diversity
        + 0.11 * bigram_diversity
        + 0.09 * novelty
        + 0.08 * completion
    )
    return {
        "word_count": len(words),
        "sentence_count": len(candidates),
        "score": round(100 * quality, 1),
        "topic_coverage": round(coverage, 4),
        "lexical_diversity": round(lexical_diversity, 4),
        "bigram_diversity": round(bigram_diversity, 4),
        "novel_sentence_ratio": round(novelty, 4),
        "model_fluency": round(fluency, 4),
        "complete_sentence_ratio": round(completion, 4),
        "prompt_key_count": len(requested),
        "corpus_key_count": len(recognized),
        "topic_matches": len(matching),
        "unmatched_keywords": sorted(requested - matching),
        "unknown_keywords": sorted(requested - recognized),
        "copied_sentences": copied,
    }


def evaluate_corpus(corpus, order, seed):
    train, test = split_corpus(corpus, seed)
    model = NGramModel(train, order)
    evaluation_words = [word for sentence in test for word in only_words(sentence)]
    known_words = sum(word in model.word_counts for word in evaluation_words)
    comparison = []
    # Одинаковые словарь, разбиение, сглаживание и токенизация делают порядки
    # сопоставимыми. Неизвестная контрольная лексика учитывается через <неизвестно>.
    for evaluated_order in range(1, order + 1):
        loss_total = 0.0
        target_total = 0
        for sentence in test:
            loss, count = model.loss(sentence, order=evaluated_order)
            loss_total += loss
            target_total += count
        average_loss = loss_total / target_total
        comparison.append({
            "order": evaluated_order,
            "perplexity": round(exp(average_loss), 3),
            "cross_entropy": round(average_loss, 4),
            "target_count": target_total,
        })
    current = comparison[-1]
    baseline = comparison[0]
    unknown = len(evaluation_words) - known_words
    return {
        **corpus.describe(),
        "algorithm": "Интерполированная словная n-граммная модель",
        "order": order,
        "seed": seed,
        "train_sentences": len(train),
        "test_sentences": len(test),
        "evaluation_words": len(evaluation_words),
        "vocabulary_size": model.word_vocabulary_size,
        "unknown_words": unknown,
        "coverage": round(_fraction(known_words, len(evaluation_words)), 4),
        "perplexity": current["perplexity"],
        "cross_entropy": current["cross_entropy"],
        "baseline_perplexity": baseline["perplexity"],
        "comparison": comparison,
    }
