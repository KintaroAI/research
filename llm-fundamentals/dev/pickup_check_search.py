"""F610 CPU audit of the saved addresses for one split.

Use F608's independent tokenizer. Check the persisted directory separately
from search. Rebuild the two histories from the text, deriving pair lists
by intersecting sets of passage numbers. Only the counts and union of the
sampled postings are observable in the saved search traces.
"""
from collections import Counter, defaultdict
from contextlib import closing
from itertools import combinations
import json
from math import comb, log, sqrt
from pathlib import Path
import shutil
import sqlite3
import sys
from tempfile import TemporaryDirectory

from reading_audit import NAMES, lines, terms


def _directory(path, docs, vocab):
    """Stream the primary tables and their ordinal indexes in lockstep.

    Strict order rules out duplicates. Membership and the total number
    of possible keys over all passages then establish completeness.
    """
    tails = [set(words[-24:]) for words in vocab]
    writes = []
    start = 0
    for end in (len(docs) // 4, len(docs)):
        count = sum(comb(len(tails[s]), 2) for s in range(start + 1, end + 1))
        writes.append(dict(previous=start, through=end, pairs=count))
        start = end
    expected = dict(postings=sum(map(len, vocab)), pairs=sum(w["pairs"] for w in writes))
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        (version, ignored), = db.execute("SELECT * FROM configuration")
        assert version == 1 and json.loads(ignored) == sorted(NAMES)
        assert list(db.execute("SELECT * FROM pair_state")) == [(1, len(docs))]
        events = db.execute("SELECT stamp,label,body,width FROM events ORDER BY stamp")
        for s, (row, doc) in enumerate(zip(events, docs, strict=True), 1):
            assert row == (s, doc["label"], doc["body"], len(vocab[s])), ("event", s)

        for table, index in (("postings", "by_frequency"), ("pairs", "pair_frequency")):
            lookup = f"EXPLAIN QUERY PLAN SELECT stamp FROM {table} WHERE term=? AND frequency=?"
            plan, = db.execute(lookup, ("a", 1))
            assert "SEARCH" in plan[-1] and "frequency=?" in plan[-1], plan
            ordered = db.execute(f"SELECT * FROM {table} ORDER BY term,stamp")
            ordinal = db.execute(f"SELECT term,stamp,frequency FROM {table} "
                                 f"INDEXED BY {index} ORDER BY term,frequency")
            previous = None
            count = last = rank = 0
            for row, indexed in zip(ordered, ordinal, strict=True):
                word, stamp, frequency = indexed
                assert row[:3] == indexed, (table, row, indexed)
                if word != previous:
                    assert word and (previous is None or word > previous)
                    previous, last, rank = word, 0, 0
                    if table == "pairs":
                        a, b = word.split(" ")
                        assert a < b
                rank += 1
                assert last < stamp <= len(docs) and rank == frequency, (table, row)
                if table == "pairs":
                    assert a in tails[stamp] and b in tails[stamp], row
                else:
                    assert word in vocab[stamp] and row[3] == len(vocab[stamp]), row
                last = stamp
                count += 1
            assert count == expected[table], (table, count, expected[table])
    return dict(writes=writes, **expected)


def _spaced(histories, limit):
    """Midpoint of each equal-population interval, including partial allocations."""
    visits = []
    for history in histories:
        take = min(16, len(history), limit - len(visits))
        for j in range(take):
            visits.append(history[int((j + 0.5) * len(history) / take)])
    return visits


def _global(ordered, postings, tails):
    chosen = [w for n, w in ordered[:12]]
    singles = [postings[w] for w in chosen]
    budget = sum(min(len(h), 16) for h in singles)
    # Stable sorting by frequency preserves lexicographic order on ties.
    pairs = [sorted(tails[a] & tails[b]) for a, b in combinations(sorted(chosen), 2)]
    paired = _spaced(sorted(pairs, key=len), budget // 2)
    single = _spaced(singles, budget - len(paired))
    assert len(paired) + len(single) == budget <= 192
    return dict(mode="pairs", pair_lookups=len(pairs), reads=budget, pair_reads=len(paired),
                candidates=sorted(set(paired + single)))


def _best(stamps, weights, vocab, k):
    scored = []
    for s in stamps:
        words = vocab[s]
        shared = [w for w in weights if w in words]
        score = sum(weights[w] for w in shared) / sqrt(max(16, len(words)))
        scored.append((score, s, shared))
    return [dict(rank=j, score=value, stamp=s, matched=shared)
            for j, (value, s, shared) in enumerate(sorted(scored, reverse=True)[:k])]


def _check(actual, expected, key):
    # Compare types as well as values. Booleans and floats can otherwise pass as stamps.
    assert actual.keys() == expected.keys(), (key, actual.keys() ^ expected.keys())
    for field, value in expected.items():
        saved = actual[field]
        if field == "hits":
            saved = [{k: h[k] for k in ("rank", "stamp", "score", "matched")} for h in saved]
        assert json.dumps(saved, sort_keys=True) == json.dumps(value, sort_keys=True), (key, field)


def _routes(rows, docs, queries, labels, vocab):
    postings = defaultdict(list)
    tails = defaultdict(set)
    books = defaultdict(list)
    stages = {}
    last = 0
    for stage, n in (("early", 0), ("eight", 8), ("longer", 24), ("final", 0)):
        at = len(docs) // 4 if stage == "early" else len(docs)
        for s in range(last + 1, at + 1):
            books[docs[s - 1]["label"]].append(s)
            for w in vocab[s]:
                postings[w].append(s)
            for w in vocab[s][-24:]:
                tails[w].add(s)
        last = at
        assert set(books) == set(labels) and all(len(v) == at // len(labels) for v in books.values())
        counts = Counter()
        for j, q in enumerate(queries):
            key = stage, q["i"]
            row = next(rows, None)
            assert row is not None, ("missing route", key)
            cue = q["cue"]
            if n:
                cue = cue.rsplit(None, len(cue.split()) - n)[0]
            words = terms(cue, 96)
            ordered = sorted((len(postings[w]), w) for w in words if postings[w])
            weights = {w: (1 + log((at + 1) / (freq + 1))) ** 2 for freq, w in ordered}
            global_search = _global(ordered, postings, tails)
            candidates = global_search["candidates"]
            wide = stage == "final"
            hits = _best(candidates, weights, vocab, 64 if wide else 16)
            global_search.update(at=at, lookups=len(words), hits=hits)
            _check(row["global_search"], global_search, (*key, "global"))

            label = labels[j % len(labels)]
            assert q["label"] == label and q["stamp"] in books[label]
            recent = books[label][-256:][::-1]
            hinted = _best(recent, weights, vocab, 16)
            book = dict(mode="book", at=at, label=label, limit=256, lookups=len(words),
                        reads=len(recent), candidates=recent, hits=hinted)
            _check(row["book"], book, (*key, "book"))
            metadata = dict(stage=stage, i=q["i"], cue=cue, at=at, recent=recent[0])
            assert ("wrong" in row) == wide, key
            if wide:
                wrong = books[labels[(j + 1) % len(labels)]][-256:]
                metadata["wrong"] = _best(wrong, weights, vocab, 1)[0]["stamp"]
                assert q["stamp"] not in wrong
            _check({k: row[k] for k in metadata}, metadata, key)

            s = q["stamp"]
            ids = [h["stamp"] for h in hits]
            counts.update(n=1, empty=not words, lookups=len(words), candidates=len(candidates),
                          reached=s in candidates, global16=s in ids[:16], global_first=s in ids[:1],
                          book16=s in [h["stamp"] for h in hinted], book_first=s == hinted[0]["stamp"],
                          recent=s == recent[0], book_reads=len(recent))
            counts.update({k: global_search[k] for k in ("pair_lookups", "reads", "pair_reads")})
            if wide:
                counts.update(global64=s in ids)
        stages[stage] = dict(counts)
    assert sum(v["empty"] for v in stages.values()) == stages["eight"]["empty"]
    assert stages["eight"]["empty"] == (2 if len(labels) == 256 else 0)
    return stages


def audit(root):
    """Read one pilot or main split without changing its artifacts."""
    if not __debug__:
        raise RuntimeError("Run the search audit with assertions enabled")
    root = Path(root)
    docs, queries = lines(root / "docs.jsonl"), lines(root / "queries.jsonl")
    pilot = len(queries) == 24
    labels = [f"book-{i:03d}" for i in range(8 if pilot else 256)]
    assert len(docs) == len(labels) * 256
    assert all(type(q["i"]) is int and type(q["stamp"]) is int for q in queries)
    assert [q["i"] for q in queries] == [i for i in range(408) if (i % 136 < 8) == pilot]
    assert {q["stamp"] for q in queries} == {d["stamp"] for d in docs if d["alt"] is not None}
    vocab = [()]
    for stamp, doc in enumerate(docs, 1):
        assert type(doc["stamp"]) is int and doc["stamp"] == stamp
        words = terms(doc["body"])
        if doc["alt"] is not None:
            assert terms(doc["alt"]) == words, ("name changes the directory", stamp)
        vocab.append(tuple(map(sys.intern, words)))
    with (root / "routes.jsonl").open() as f:
        stages = _routes(map(json.loads, f), docs, queries, labels, vocab)
        assert not f.readline(), "extra route"
    # Keep random SQLite page reads local when artifacts live on the NAS.
    with TemporaryDirectory() as tmp:
        copy = Path(tmp) / "library.db"
        shutil.copyfile(root / copy.name, copy)
        directory = _directory(copy, docs, vocab)
    return dict(passages=len(docs), routes=sum(v["n"] for v in stages.values()), stages=stages, **directory)


if __name__ == "__main__":
    print(json.dumps(audit(sys.argv[1]), indent=2))
