"""F609 CPU audit of the four final-cutoff searches, independent of SQL.

Share only the text tokenizer. Reconstruct pair histories by intersecting
document sets, then filter one exhaustive ranking for each candidate union.
The rows expose visit totals and unique stamps, not individual SQL calls.
"""
from collections import Counter, defaultdict
from itertools import combinations, islice
from math import log, sqrt

from reading_index import terms


IGNORE = frozenset("amy anna ben bob emma jack john lily lucy max mia rose sam sara tim tom".split())
MODES = ("rescore", "spaced", "pairs_recent", "pairs")


def _documents(docs, wanted):
    postings = {word: [] for word in wanted}
    tails = {word: set() for word in wanted}
    widths = {}
    for stamp, doc in enumerate(docs, 1):
        assert type(doc["stamp"]) is int and doc["stamp"] == stamp, ("document order", stamp)
        words = terms(doc["body"], IGNORE, 192)
        if doc.get("alt") is not None:
            assert terms(doc["alt"], IGNORE, 192) == words, ("edit changes index", stamp)
        widths[stamp] = len(words)
        for word in wanted.intersection(words):
            postings[word].append(stamp)
        # Apply the window before discarding words that never occur in cues.
        for word in wanted.intersection(words[-24:]):
            tails[word].add(stamp)
    return postings, tails, widths


def _visits(lists, limit, spaced):
    # Give each list up to 16 slots in order, then truncate the full slot
    # sequence. A partially funded list still samples its entire history.
    slots = (i for i, history in enumerate(lists) for _ in history[:16])
    visits = []
    for i, count in Counter(islice(slots, limit)).items():
        history = lists[i]
        if spaced:
            visits.extend(history[int((j + 0.5) * len(history) / count)] for j in range(count))
        else:
            visits.extend(history[-count:])
    return visits


def _reference(cue, postings, tails, widths):
    at = len(widths)
    ordered = sorted((len(postings[w]), w) for w in cue if postings[w])
    matched = defaultdict(list)
    weight = {}
    for n, word in ordered:
        weight[word] = (1 + log((at + 1) / (n + 1))) ** 2
        for stamp in postings[word]:
            matched[stamp].append(word)
    scores = {s: sum(weight[w] for w in words) / sqrt(max(16, widths[s]))
              for s, words in matched.items()}
    ranked = sorted(scores, key=lambda s: (scores[s], s), reverse=True)

    selected = [w for n, w in ordered[:12]]
    singles = [postings[w] for w in selected]
    budget = sum(len(history[:16]) for history in singles)
    pairs = {(a, b): sorted(tails[a] & tails[b]) for a, b in combinations(sorted(selected), 2)}
    pair_lists = [pairs[key] for key in sorted(pairs, key=lambda k: (len(pairs[k]), k))]

    expected = {}
    for mode in MODES:
        mixed = mode in ("pairs_recent", "pairs")
        spaced = mode in ("spaced", "pairs")
        both = _visits(pair_lists, budget // 2, spaced) if mixed else []
        one = _visits(singles, budget - len(both), spaced)
        assert len(both) + len(one) == budget <= 192
        candidates = set(both + one)
        top = islice((s for s in ranked if s in candidates), 16)
        hits = [dict(stamp=s, score=scores[s], matched=matched[s]) for s in top]
        expected[mode] = dict(at=at, mode=mode, lookups=len(cue), pair_lookups=len(pairs) if mixed else 0,
                              reads=budget, pair_reads=len(both), candidates=sorted(candidates), hits=hits)
    return expected, ranked[:16]


def _equal(actual, expected, path):
    # Ordinary Python equality accepts True for stamp 1 and floats for counts.
    assert type(actual) is type(expected), (path, type(actual), type(expected))
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), (path, actual.keys() ^ expected.keys())
        for key, value in expected.items():
            _equal(actual[key], value, f"{path}.{key}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), (path, len(actual), len(expected))
        for j, value in enumerate(expected):
            _equal(actual[j], value, f"{path}[{j}]")
    else:
        assert actual == expected, (path, actual, expected)


def check(docs, queries, rows):
    """Check exactly one final row per query. Return the number of modes checked."""
    if not __debug__:
        raise RuntimeError("Run the index audit with assertions enabled")
    assert docs and queries and len(rows) == len(queries)
    assert all(type(r["i"]) is int for r in [*queries, *rows])
    cues = {q["i"]: terms(q["cue"], IGNORE, 96) for q in queries}
    assert len(cues) == len(queries) and cues.keys() == {row["i"] for row in rows}
    index = _documents(docs, set().union(*cues.values()))
    checked = 0
    for row in rows:
        i = row["i"]
        expected, exhaustive = _reference(cues[i], *index)
        _equal(row["modes"], expected, f"query {i}.modes")
        _equal(row["exhaustive"], exhaustive, f"query {i}.exhaustive")
        checked += len(expected)
    return checked


def fixture():
    """Hand-solved midpoint, tie and duplicate visits, followed by deliberate damage."""
    docs = [dict(stamp=s, body="Fox Lily hare", alt="Fox Lucy hare") for s in range(1, 33)]
    queries = [dict(i=7, cue="Hare fox fox Lucy unseen")]
    recent, spaced = list(range(17, 33)), list(range(2, 33, 2))
    modes = {}
    for mode, candidates, probes in (("rescore", recent, 0), ("spaced", spaced, 0),
                                     ("pairs_recent", recent, 1), ("pairs", spaced, 1)):
        hits = [dict(stamp=s, score=0.5, matched=["fox", "hare"]) for s in reversed(candidates)]
        modes[mode] = dict(at=32, mode=mode, lookups=3, pair_lookups=probes,
                           reads=32, pair_reads=16 * probes, candidates=candidates, hits=hits)
    row = dict(i=7, modes=modes, exhaustive=recent[::-1])
    assert check(docs, queries, [row]) == 4
    damaged = [dict(row, exhaustive=recent), dict(row, modes={"pairs": modes["pairs"]})]
    for change in (dict(reads=16), dict(pair_reads=15), dict(candidates=recent),
                   dict(hits=modes["pairs"]["hits"][::-1]), dict(pair_lookups=True)):
        damaged.append(dict(row, modes=dict(modes, pairs=dict(modes["pairs"], **change))))
    for altered in damaged:
        try:
            check(docs, queries, [altered])
        except AssertionError:
            continue
        raise ValueError("Accepted a damaged search result")
    return len(damaged)


if __name__ == "__main__":
    print(f"Rejected {fixture()} damaged search results")
