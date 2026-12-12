"""Ограниченная случайная генерация и отбор абзацев по теме запроса."""

from collections import Counter
from random import Random

from .quality import Candidate, rank_candidate
from .text import (
    BEGIN,
    CLOSERS,
    END,
    OPENERS,
    TERMINATORS,
    is_word,
    only_words,
    render_sentence,
    topic_words,
    word_bigrams,
)


CANDIDATE_COUNT = 16
MAX_WORDS_PER_SENTENCE = 28
MAX_OUTPUT_SENTENCES = 26
SENTENCES_PER_PARAGRAPH = 3
TOPICAL_SENTENCE_LIMIT = 64
MIN_TOPICAL_SENTENCES = 4


def topical_sentences(model, corpus, requested):
    """Ограничивает генерацию подходящими предложениями из полного корпуса."""
    topics = requested & model.topic_frequency.keys()
    if not topics:
        return ()
    weights = {topic: model.topic_weight(topic) for topic in topics}
    related = []
    for index, anchor in enumerate(model.anchors):
        hits = topics & anchor.vocabulary
        if hits:
            weight = sum(weights[topic] for topic in sorted(hits))
            related.append((index, weight, len(hits)))
    imported = [item for item in related if item[0] >= corpus.builtin_sentences]
    # Если пользовательский материал достаточно близок к запросу, не даём
    # гораздо большему встроенному корпусу вытеснить подходящие примеры.
    minimum_overlap = min(2, len(topics))
    if len(imported) >= MIN_TOPICAL_SENTENCES and sum(
        hits >= minimum_overlap for _, _, hits in imported
    ) >= 2:
        related = imported
    if len(related) < MIN_TOPICAL_SENTENCES:
        return ()
    ranked = sorted(related, key=lambda item: (-item[1], item[0]))[:TOPICAL_SENTENCE_LIMIT]
    return tuple(corpus.sentences[index] for index, _, _ in ranked)


def _stack_for(tokens):
    pending = []
    for token in tokens:
        if token in OPENERS:
            pending.append(OPENERS[token])
        elif pending and token == pending[-1]:
            pending.pop()
    return pending


def _following_allowed(token, tokens, pending, word_counts, size, low, high):
    previous = tokens[-1] if tokens else BEGIN
    terminated = previous in TERMINATORS or (
        previous in CLOSERS and len(tokens) > 1 and tokens[-2] in TERMINATORS
    )
    if token == END:
        return size >= low and terminated and not pending
    if terminated:
        return bool(pending) and token == pending[-1]
    if token in CLOSERS:
        return bool(pending) and token == pending[-1] and is_word(previous)
    if is_word(token):
        if size >= high or word_counts[token] >= 3:
            return False
        return not (len(tokens) >= 2 and tokens[-1] == token == tokens[-2])
    if token in TERMINATORS:
        return size >= low and (is_word(previous) or previous in CLOSERS)
    if token in OPENERS:
        return size < high and len(pending) < 2 and previous not in OPENERS
    return size < high and (is_word(previous) or previous in CLOSERS)


def _sample_token(model, history, tokens, pending, word_counts, bounds, options, rng):
    size = word_counts.total()
    lower, upper = bounds
    transitions = model.next_tokens(history, options.order)
    if not transitions:
        return None
    max_depth = max(depth for _, _, depth in transitions)
    pool = []
    for token, probability, depth in transitions:
        if depth != max_depth or not _following_allowed(token, tokens, pending, word_counts, size, lower, upper):
            continue
        if is_word(token):
            probability *= 0.55 ** word_counts[token]
        pool.append((token, probability))
    if not pool:
        return None
    # Если длинное продолжение не помещается в лимит, отклоняем весь
    # вариант, сохраняя засвидетельствованное окончание предложения.
    pool.sort(key=lambda item: (-item[1], item[0]))
    pool = pool[:options.top_k]
    inverse_temperature = 1 / options.temperature
    weights = [item[1] ** inverse_temperature for item in pool]
    return rng.choices(pool, weights=weights, k=1)[0][0]


def _complete_candidate(model, opening, upper, options, rng):
    lower = min(5, upper)
    size = len(only_words(opening))
    if size >= upper:
        return None
    history = [BEGIN] * (model.order - 1)
    history.extend(opening)
    tokens = list(opening)
    pending = _stack_for(tokens)
    word_counts = Counter(only_words(tokens))
    # Дополнительный лимит токенов защищает от цепочек пунктуации в корпусе.
    for _ in range(upper * 3):
        token = _sample_token(
            model, history, tokens, pending, word_counts, (lower, upper), options, rng,
        )
        if token == END:
            return Candidate(tuple(tokens), finished=True)
        if token is None:
            break
        tokens.append(token)
        history.append(token)
        if is_word(token):
            word_counts[token] += 1
        elif token in OPENERS:
            pending.append(OPENERS[token])
        elif token in CLOSERS:
            pending.pop()
    return None


def _general_openings(model, upper):
    if upper < 6:
        return ()
    seeds = {}
    for anchor in model.anchors:
        opening = []
        words = 0
        for token in anchor.prefix:
            opening.append(token)
            words += is_word(token)
            if words >= 2:
                break
        if words == 2:
            prefix = tuple(opening)
            seeds[prefix] = seeds.get(prefix, 0) + 1
    return tuple(seeds.items())


def _candidate_opening(themed, general, trial, rng):
    # Один кандидат начинается со случайного старта без тематической подсказки.
    # Каждый третий использует более разнообразные начала из корпуса.
    if trial == 0:
        return ()
    openings = general if trial % 3 == 0 else themed
    openings = openings or general or themed
    if not openings:
        return ()
    weights = [max(0.01, score) for _, score in openings]
    return rng.choices(openings, weights=weights, k=1)[0][0]


def _best_candidate(model, options, rng, upper, topics, focus, continuation, recent_bigrams, seen):
    themed = model.opening_options(topics, upper)
    general = _general_openings(model, upper)
    used_openings = {words[:2] for words in seen}
    fresh = tuple((prefix, score) for prefix, score in general if only_words(prefix) not in used_openings)
    general = fresh or general
    best = None
    best_rating = float("-inf")
    generated = set()
    for trial in range(CANDIDATE_COUNT):
        opening = _candidate_opening(themed, general, trial, rng)
        candidate = _complete_candidate(model, opening, upper, options, rng)
        if candidate is None:
            continue
        words = only_words(candidate.tokens)
        if words in seen or words in generated:
            continue
        if topics and not (topic_words(candidate.tokens) & topics):
            continue
        generated.add(words)
        evaluation = rank_candidate(model, candidate, focus, continuation, recent_bigrams)
        if evaluation.total > best_rating:
            best = candidate
            best_rating = evaluation.total
    return best


def _continuity_topics(model, previous, preferred):
    if not previous:
        return set()
    topics = topic_words(previous[-1].tokens) - preferred
    return set(sorted(topics, key=lambda key: (-model.topic_weight(key), key))[:4])


def generate_sentences(model, requested, options, seed):
    rng = Random(seed)
    selected = []
    recent_bigrams = set()
    seen = set()
    covered = set()
    word_count = 0
    # Слово из запроса, которого нет в учебных данных, не может стать
    # предсказанием модели. Оно сохраняется в отчёте о покрытии темы.
    preferred = requested & model.topic_frequency.keys()
    target = max(15, int(options.max_words * 0.88))
    while word_count < target and len(selected) < MAX_OUTPUT_SENTENCES:
        budget = min(MAX_WORDS_PER_SENTENCE, options.max_words - word_count)
        if budget < 5:
            break
        focus = preferred - covered or preferred
        continuation = _continuity_topics(model, selected, preferred)
        candidate = _best_candidate(
            model, options, rng, budget, preferred, focus, continuation, recent_bigrams, seen,
        )
        if candidate is None:
            break
        tokens = candidate.tokens
        words = only_words(tokens)
        selected.append(candidate)
        seen.add(words)
        covered.update(topic_words(tokens))
        recent_bigrams.update(word_bigrams(tokens))
        word_count += len(words)
    return selected


def render_paragraphs(candidates):
    sentences = [render_sentence(candidate.tokens) for candidate in candidates]
    paragraphs = []
    for offset in range(0, len(sentences), SENTENCES_PER_PARAGRAPH):
        paragraphs.append(" ".join(sentences[offset:offset + SENTENCES_PER_PARAGRAPH]))
    return "\n\n".join(paragraphs)
