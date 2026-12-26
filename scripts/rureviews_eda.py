"""Лексика отзывов по классам тональности. Текст для классификатора не меняется."""

import re
from collections import Counter

import numpy as np
import pandas as pd


HEADINGS = re.compile(r"(?im)^[ \t]*(отзыв|достоинства|недостатки):[ \t]*$")
BREAKS = re.compile(r"[.!?…,;:\n]+")
WORD = re.compile(r"[а-я]+")
STOP_WORDS = set("""
    как что это для так все уже еще при она они оно мне меня его нее ему мой моя мои
    этот эта эти этом эту такой такая такие очень тоже если даже тут там где когда
    чтобы только было была были был будет есть вот потом потому или без под чем
    который которая которые пока хотя себя вам вас нам нас них него больше ничего
""".split())


def informative(word):
    return len(word) >= 3 and word not in STOP_WORDS


def lexical_profile(frame, *, min_reviews, sample_size=1000, repeats=100):
    """Частоты по отзывам, характерные пары и разнообразие при равном числе слов."""
    sizes = frame.groupby("label").size().to_dict()
    word_rows, diversity = [], []
    pairs = {}
    for label, group in frame.groupby("label"):
        vocab = Counter()
        words = Counter()
        pairs[label] = Counter()
        for text in group.text:
            doc_words, doc_pairs = set(), set()
            clean = HEADINGS.sub("", text).lower().replace("ё", "е")
            for part in BREAKS.split(clean):
                tokens = WORD.findall(part)
                vocab.update(tokens)
                doc_words.update(w for w in tokens if informative(w))
                doc_pairs.update((a, b) for a, b in zip(tokens, tokens[1:])
                                 if informative(a) or informative(b))
            words.update(doc_words)
            pairs[label].update(doc_pairs)

        for word, count in words.items():
            word_rows.append((label, word, count, 100 * count / len(group)))

        # Каждой словоформе соответствует столько позиций, сколько раз она встретилась.
        population = np.repeat(np.arange(len(vocab)), list(vocab.values()))
        if len(population) < sample_size:
            raise ValueError(f"В классе {label} меньше {sample_size} слов")
        rng = np.random.default_rng(17)
        distinct = [len(np.unique(rng.choice(population, sample_size, replace=False)))
                    for _ in range(repeats)]
        diversity.append((label, len(group), len(population), len(vocab), np.mean(distinct)))

    totals = Counter()
    for counts in pairs.values():
        totals.update(counts)
    bigram_rows = []
    for label, counts in pairs.items():
        for pair, count in counts.items():
            if count < min_reviews:
                continue
            rate = 100 * count / sizes[label]
            other = 100 * (totals[pair] - count) / (len(frame) - sizes[label])
            bigram_rows.append((label, " ".join(pair), count, rate, other, rate - other))

    words = pd.DataFrame(word_rows, columns=["label", "word", "reviews", "share_pct"])
    bigrams = pd.DataFrame(bigram_rows, columns=[
        "label", "bigram", "reviews", "share_pct", "other_pct", "gap_pp",
    ])
    vocabulary = pd.DataFrame(diversity, columns=[
        "label", "reviews", "tokens", "types", f"types_per_{sample_size}",
    ])
    return (
        words.sort_values(["label", "reviews", "word"], ascending=[True, False, True]),
        bigrams.sort_values(["label", "gap_pp", "bigram"], ascending=[True, False, True]),
        vocabulary.set_index("label"),
    )
