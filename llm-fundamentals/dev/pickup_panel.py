"""F610. Construct interrupted stories and two chronological windows from open data."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import re

from reading_index import MAX_TEXT, terms
from reading_panel import NAMES, canonical, checked, cut, foils, interrupt, mentions


F325 = ("exp_00325/001_suffix", "8a64c6b2294be982578dfdb1c6cb71fb2a4bab4b91261b2dba52bd38837b1128")
F413 = ("exp_00413/001_freshnames", "870f9092c6b0be03ceecfe3870ccb5611adafd2adf7db63776e077e7696ac284")
ALL_NAMES = mentions(NAMES)
IGNORE = frozenset(name.casefold() for name in NAMES)


def prefix(cue, n):
    """Use F608's whitespace word count. Preserve punctuation and internal whitespace."""
    if n == 0:
        return cue
    for i, word in enumerate(re.finditer(r"\S+", cue), 1):
        if i == n:
            return cue[:word.end()]
    raise ValueError("invalid cue length")


def book(i, pilot):
    """Labels cycle in split order, before shuffling the archive."""
    return f"book-{i % (8 if pilot else 256):03d}"


def wrong(label, pilot):
    i = int(label.removeprefix("book-"))
    assert label == book(i, pilot)
    return book(i + 1, pilot)


def _rows(root, pin):
    name, digest = pin
    folder = root / name
    verified = checked(folder / "verified.json", digest)
    setup = checked(folder / "setup.json", verified["setup"])
    source = checked(folder / "source.json", setup["source"])
    rows = checked(folder / "rows.json", source["rows"])
    assert sorted({n for r in rows["names"] for n in r["pair"]}) == list(NAMES)
    return rows, source


def _documents(obj):
    """Cover embedded filler records as well as top-level rows."""
    if isinstance(obj, dict):
        if "doc" in obj:
            yield obj["doc"]
        for child in obj.values():
            yield from _documents(child)
    elif isinstance(obj, list):
        for child in obj:
            yield from _documents(child)


def _pool(shard, banned, templates, pilot):
    """First occurrence in data36 wins. Count eligible cuts before reserving foils."""
    start, stop = (0, 4096) if pilot else (4096, 4096 + 65536)
    seen, stories, cuts = set(), {}, {}
    eligible = 0
    for index, rec in enumerate(shard):
        text = rec["story"].strip()
        doc = canonical(text)
        if doc in banned or doc in seen:
            continue
        seen.add(doc)
        k = cut(text)
        if k is None:
            continue
        eligible += 1
        if eligible <= start:
            continue
        # Check for a reused F325 or F413 name template even if the ending differs.
        first = {}
        for match in ALL_NAMES.finditer(text):
            name = match.group().casefold()
            if name not in first:
                first[name] = match.span()
            elif first[name] is not None:
                left, right = first[name]
                assert canonical(text[:left] + "\0" + text[right:match.start()]) not in templates
                first[name] = None
        stories[doc], cuts[doc] = text, k
        if eligible == stop:
            return stories, cuts, index
    raise ValueError("insufficient eligible background stories")


def _sources(root, corpus, pilot):
    rows, source = _rows(root, F325)
    older, previous = _rows(root, F413)
    names = rows["names"]
    assert len(names) == 408 and len(older["names"]) == 216
    banned = set(_documents(rows)) | set(_documents(older))
    templates = {r["template"] for r in names + older["names"]}
    assert len(banned) == 3967 + 24418 and len(templates) == 408 + 216
    items = [(i, r) for i, r in enumerate(names) if (i % 136 < 8) == pilot]
    targets = {}
    for n in range(36, 42):
        name = f"data{n}.json"
        shard = checked(corpus / name, source["shards"][name])
        if n == 36:
            pool, cuts, last = _pool(shard, banned, templates, pilot)
        for i, row in items:
            if row["shard"] == name:
                text = shard[row["index"]]["story"].strip()
                assert canonical(text) == row["doc"]
                targets[i] = interrupt(row, text)
        del shard
    assert len(targets) == len(items) == (24 if pilot else 384)
    assert len(pool) == (4096 if pilot else 65536)
    meta = dict(rows325=source["rows"], rows413=previous["rows"], excluded=len(banned),
                templates=len(templates), pool=len(pool), last_index=last,
                pool_sha256=sha256("".join(pool).encode()).hexdigest())
    return items, targets, pool, cuts, meta


def _digest(rows):
    """Match memory_reading.write's JSON lines without importing the GPU reader."""
    result = sha256()
    for row in rows:
        result.update((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
    return result.hexdigest()


def panel(root, corpus, pilot):
    """Return writes in time order, questions in F325 order and reproducibility checks."""
    if not __debug__:
        raise RuntimeError("F610 source checks require assertions")
    items, targets, pool, cuts, meta = _sources(Path(root).expanduser(), Path(corpus).expanduser(), pilot)
    # Scarcest spelling pairs first. Break ties in F325 order, scan in data36 order.
    pairs, used = foils(items, pool, pool)
    seed = 6101 if pilot else 6100
    rng = random.Random(seed)
    labels = [book(i, pilot) for i in range(8 if pilot else 256)]
    docs, queries = [], []
    for j, (i, row) in enumerate(items):
        label = book(j, pilot)
        band = i // 136
        assert band == (row["gap"] - 96) // 64
        bodies, cue = targets[i]
        assert ALL_NAMES.sub("Alex", bodies[0]) == ALL_NAMES.sub("Alex", bodies[1])
        assert terms(bodies[0], IGNORE) == terms(bodies[1], IGNORE)
        base = rng.randrange(2)
        docs.append(dict(doc=row["doc"], body=bodies[base], alt=bodies[1-base], label=label))
        for (doc, body), name in zip(pairs[i], row["pair"], strict=True):
            assert mentions(row["pair"]).findall(body) == [name]
            docs.append(dict(doc=doc, body=body, alt=None, label=label))
        queries.append(dict(i=i, band=band, pair=row["pair"], base=base, cue=cue,
                            label=label, gap=row["gap"]))

    background = [doc for doc in pool if doc not in used]
    rng.shuffle(background)
    remaining = iter(background)
    # Deal shuffled fillers in ascending label order, then shuffle each window as a whole.
    counts = Counter(d["label"] for d in docs)
    later = []
    for window, per_book in ((docs, 64), (later, 192)):
        for label in labels:
            need = per_book - counts[label] if window is docs else per_book
            for _ in range(need):
                doc = next(remaining)
                window.append(dict(doc=doc, body=pool[doc][:cuts[doc]].rstrip(), alt=None, label=label))
        rng.shuffle(window)
        assert Counter(d["label"] for d in window) == {label: per_book for label in labels}
    early = len(docs)
    docs.extend(later)
    assert early == (512 if pilot else 16384) and len(docs) == 4 * early

    stamps, masked = {}, set()
    writer_inputs = set()
    for stamp, d in enumerate(docs, 1):
        d["stamp"] = stamps[d["doc"]] = stamp
        assert 0 < len(d["body"]) <= MAX_TEXT and "\0" not in d["body"]
        hidden = ALL_NAMES.sub("Alex", d["body"])
        masked.add(canonical(hidden))
        writer_inputs.update((hidden, d["body"]))
        if d["alt"] is not None:
            writer_inputs.add(d["alt"])
    assert len(masked) == len(stamps) == len(docs)
    for q, (i, row) in zip(queries, items, strict=True):
        q["stamp"] = stamps[row["doc"]]
        q["foils"] = [stamps[doc] for doc, _ in pairs[i]]
        for stamp in [q["stamp"], *q["foils"]]:
            assert 1 <= stamp <= early and docs[stamp-1]["label"] == q["label"]
    bands = [sum(q["band"] == b for q in queries) for b in range(3)]
    assert bands == [8 if pilot else 128] * 3
    empty = {}
    for n in (8, 24, 0):
        cues = [prefix(q["cue"], n) for q in queries]
        assert len({canonical(ALL_NAMES.sub("Alex", text)) for text in cues}) == len(queries)
        empty[str(n)] = [q["i"] for q, text in zip(queries, cues, strict=True) if not terms(text, IGNORE)]
    assert len(empty["8"]) == (0 if pilot else 2) and not empty["24"] and not empty["0"]
    meta.update(seed=seed, books=len(labels), cutoffs=[early, len(docs)], bands=bands, foils=len(used),
                empty=empty, writer_inputs=len(writer_inputs), docs_sha256=_digest(docs),
                queries_sha256=_digest(queries))
    return docs, queries, meta
