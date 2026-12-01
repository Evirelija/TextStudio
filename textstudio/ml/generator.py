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
MEDIAL_PUNCTUATION = frozenset({",", ":", ";", "-", "—", "–"})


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
        return terminated and not pending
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
    pool = []
    for token, probability, from_recent_context in model.next_tokens(history):
        if not _following_allowed(token, tokens, pending, word_counts, size, lower, upper):
            continue
        # Глобальная частота допускает продолжение при разреженном контексте,
        # но знакомые переходы получают преимущество над внезапным переключением.
        if not from_recent_context:
            probability *= 0.06
        if is_word(token):
            probability *= 0.55 ** word_counts[token]
        pool.append((token, probability, from_recent_context))

    pool.sort(key=lambda item: (-item[1], item[0]))
    pool = pool[:options.top_k]
    if not pool:
        return None, False
    inverse_temperature = 1 / options.temperature
    weights = [item[1] ** inverse_temperature for item in pool]
    token, _, from_recent_context = rng.choices(pool, weights=weights, k=1)[0]
    return token, from_recent_context


def _complete_candidate(model, opening, upper, options, rng):
    lower = min(5, upper)
    size = len(only_words(opening))
    if size >= upper:
        return None
    history = [BEGIN] * (options.order - 1)
    history.extend(opening)
    tokens = list(opening)
    pending = _stack_for(tokens)
    word_counts = Counter(only_words(tokens))
    natural_termination = True
    # Дополнительный лимит токенов защищает от цепочек пунктуации в корпусе.
    for _ in range(upper * 3):
        token, from_recent_context = _sample_token(
            model, history, tokens, pending, word_counts, (lower, upper), options, rng,
        )
        if token is None or token == END:
            break
        if token in TERMINATORS and not from_recent_context:
            natural_termination = False
        tokens.append(token)
        history.append(token)
        if is_word(token):
            word_counts[token] += 1
        elif token in OPENERS:
            pending.append(OPENERS[token])
        elif token in CLOSERS:
            pending.pop()
    if word_counts.total() < lower:
        return None
    while tokens and tokens[-1] in MEDIAL_PUNCTUATION:
        tokens.pop()
    tail = next((token for token in reversed(tokens) if token not in CLOSERS), BEGIN)
    finished = natural_termination and tail in TERMINATORS and not pending
    if tail not in TERMINATORS:
        tokens.append(".")
    return Candidate(tuple(tokens), finished=finished)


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


def _best_candidate(model, options, rng, upper, preferred, continuation, recent_bigrams, seen):
    themed = model.opening_options(preferred | continuation, upper)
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
        generated.add(words)
        evaluation = rank_candidate(model, candidate, preferred, continuation, recent_bigrams)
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
        focus = preferred - covered
        if not focus and len(selected) % SENTENCES_PER_PARAGRAPH == 0:
            focus = preferred
        continuation = _continuity_topics(model, selected, preferred)
        candidate = _best_candidate(
            model, options, rng, budget, focus, continuation, recent_bigrams, seen,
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
