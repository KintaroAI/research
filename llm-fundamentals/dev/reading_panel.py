"""F608. Reconstruct the interrupted stories and chronological writes from open F413 data."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import re


SOURCE = 'd7e9b2a543c9417c6c259938077df789be5b73ba4300d09b8d822f31694fe87e'
SHARDS = tuple(f'data{i}.json' for i in range(42, 46))
NAMES = ('Amy', 'Anna', 'Ben', 'Bob', 'Emma', 'Jack', 'John', 'Lily',
         'Lucy', 'Max', 'Mia', 'Rose', 'Sam', 'Sara', 'Tim', 'Tom')
BREAK = re.compile(r'''[.?!]+["’']?\s+''')


def checked(path, digest):
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == digest, path
    return json.loads(raw)


def canonical(text):
    return sha256(' '.join(text.casefold().split()).encode()).hexdigest()


def sources(src, corpus, pilot):
    """Use only the story field. Ignore F413's padding, tokenizer and reader outputs."""
    pins = checked(src/'source.json', SOURCE)
    rows = checked(src/'rows.json', pins['rows'])
    assert len(rows['names']) == 216 and len(rows['fill']) == 24002
    assert sorted({name for row in rows['names'] for name in row['pair']}) == list(NAMES)
    assert len({r['doc'] for r in rows['names'] + rows['fill']}) == 216 + 24002
    items = [(i, r) for i, r in enumerate(rows['names']) if (i % 72 < 8) == pilot]
    fill = [r for j, r in enumerate(rows['fill']) if (j % 8 == 0) == pilot]
    selected = [r for _, r in items] + fill
    stories = {}
    for name in SHARDS:
        shard = checked(corpus/name, pins['shards'][name])
        for row in selected:
            if row['shard'] == name:
                text = shard[row['index']]['story'].strip()
                assert canonical(text) == row['doc']
                stories[row['doc']] = text
        del shard
    assert len(stories) == len(selected)
    return items, [r['doc'] for r in fill], stories


def cut(text, start=0, stop=None):
    """Earliest sentence boundary tied for the closest return length to 50 words."""
    stop = len(text) if stop is None else stop
    choices = []
    for match in BREAK.finditer(text):
        k = match.end()
        if start <= k <= stop and len(text[:k].split()) >= 24:
            words = len(text[k:].split())
            if words >= 24:
                choices.append((abs(words - 50), k))
    return min(choices)[1] if choices else None


def mentions(pair):
    return re.compile(r'\b(?:' + '|'.join(pair) + r')\b', re.IGNORECASE)


def interrupt(row, story):
    """Rebuild both earlier passages up to the same boundary before the next mention."""
    pair = row['pair']
    original = pair[row['original']]
    first, target = row['first'], row['target']
    after = first + len(original)
    pattern = mentions(pair)
    spans = [(m.start(), m.group()) for m in pattern.finditer(story)]
    assert spans[:2] == [(first, original), (target, original)]
    assert canonical(story[:first] + '\0' + story[after:target]) == row['template']
    prefix = story[:target]
    k = cut(prefix, after)
    assert k is not None
    cue = prefix[k:].rstrip()
    assert not pattern.search(cue)
    bodies = []
    for name in pair:
        edited = story[:first] + name + story[after:target]
        assert len(edited) == target and edited[k:] == prefix[k:]
        body = edited[:k].rstrip()
        assert pattern.findall(body) == [name]
        bodies.append(body)
    assert bodies[row['original']] == prefix[:k].rstrip()
    return bodies, cue


def foils(items, fill, stories):
    """Give scarce pairs first pick. Ties follow first appearance in F413."""
    groups = defaultdict(list)
    for i, row in items:
        groups[tuple(row['pair'])].append(i)
    used, result = set(), {}
    for pair, indices in sorted(groups.items(), key=lambda item: len(item[1])):
        pattern = mentions(pair)
        found = {name: [] for name in pair}
        for doc in fill:
            if doc in used:
                continue
            story = stories[doc]
            first = pattern.search(story)
            if not first or first.group() not in pair or len(found[first.group()]) == len(indices):
                continue
            second = pattern.search(story, first.end())
            k = cut(story, first.end(), second.start() if second else None)
            if k is None:
                continue
            body = story[:k].rstrip()
            assert pattern.findall(body) == [first.group()]
            found[first.group()].append((doc, body))
            used.add(doc)
            if all(len(pool) == len(indices) for pool in found.values()):
                break
        for i, a, b in zip(indices, *found.values(), strict=True):
            result[i] = (a, b)
    assert len(used) == 2 * len(items)
    return result, used


def panel(src, corpus, pilot):
    """Return writes in time order and queries in F413 order. Keep scoring fields private."""
    if not __debug__:
        raise RuntimeError('F608 source checks require assertions')
    size = 512 if pilot else 16384
    rng = random.Random(6081 if pilot else 6080)
    items, fill, stories = sources(Path(src).expanduser(), Path(corpus).expanduser(), pilot)
    pairs, used = foils(items, fill, stories)
    docs, queries = [], []
    for i, row in items:
        band = i // 72
        assert band == (row['gap'] - 96) // 64
        bodies, cue = interrupt(row, stories[row['doc']])
        label = f'group-{i}'
        base = rng.randrange(2)
        docs.append(dict(doc=row['doc'], body=bodies[base], alt=bodies[1-base], label=label))
        for doc, body in pairs[i]:
            docs.append(dict(doc=doc, body=body, alt=None, label=label))
        queries.append(dict(i=i, band=band, pair=row['pair'], base=base, cue=cue,
                            label=label, gap=row['gap']))
    for band in range(3):
        assert sum(q['band'] == band for q in queries) == (8 if pilot else 64)

    background = []
    for doc in fill:
        if doc not in used:
            story = stories[doc]
            k = cut(story)
            if k is not None:
                background.append(dict(doc=doc, body=story[:k].rstrip(), alt=None, label=''))
    rng.shuffle(background)
    # Leave the last write before the first cutoff and all subsequent writes unrelated.
    extra = size // 4 - 1 - len(docs)
    assert 0 <= extra and len(background) >= size - len(docs)
    docs.extend(background[:extra])
    rng.shuffle(docs)
    docs.extend(background[extra:extra + size - len(docs)])
    stamps = {}
    for stamp, doc in enumerate(docs, 1):
        doc['stamp'] = stamp
        stamps[doc['doc']] = stamp
    assert len(stamps) == len(docs) == size
    for q, (i, row) in zip(queries, items, strict=True):
        q['stamp'] = stamps[row['doc']]
        q['foils'] = [stamps[doc] for doc, _ in pairs[i]]
        for stamp in [q['stamp'], *q['foils']]:
            assert 0 < stamp < size // 4 and docs[stamp-1]['label'] == q['label']
    return docs, queries
