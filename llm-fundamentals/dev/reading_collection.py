"""Bounded latest-by-label retrieval, with term weights from the whole visible prefix."""
from __future__ import annotations

from math import sqrt

from reading_clues import counts
from reading_index import FREQ, LABEL, MAX_CUE, terms, weights, _label

MAX_BOOK = 256


def rescore(store, cue, stamps, at):
    """Use the same term order and recency tie breaking as the spaced search."""
    at = store.cutoff(at)
    query = terms(cue, store.ignored, MAX_CUE)
    freq = counts(store.db, FREQ, query, at)
    weight = weights(at, freq)
    hits = []
    for stamp in stamps:
        keys = terms(store.read(stamp, at)["body"], store.ignored)
        shared = sorted(weight.keys() & set(keys), key=lambda w: (freq[w], w))
        score = sum(weight[w] for w in shared) / sqrt(max(16, len(keys)))
        hits.append(dict(stamp=stamp, matched=shared, score=score))
    hits.sort(key=lambda h: (h["score"], h["stamp"]), reverse=True)
    return dict(at=at, lookups=len(query), reads=len(stamps), candidates=stamps, hits=hits)


def collection(store, cue, label, *, at=None, k=16):
    """Keep zero-match passages. A continuation need not repeat a single word."""
    if type(k) is not int or not 1 <= k <= 32:
        raise ValueError("choose between 1 and 32 passages")
    at = store.cutoff(at)
    stamps = [r[0] for r in store.db.execute(LABEL, (_label(label), at, MAX_BOOK))]
    result = rescore(store, cue, stamps, at)
    return dict(result, mode="book", limit=MAX_BOOK, label=label, hits=result["hits"][:k])
