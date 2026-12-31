"""F476. Reserve previously unused suffix stories of the open data49 shard."""
import json
import numpy as np
from tokenizers import Tokenizer

from audit257 import digest, load
from story_corpus import BASE, canonical
from subword_corpus import MANIFEST
from indirect_probe import ngrams

N, B, M, Q = 3072, 1024, 4096, 768
eq = np.testing.assert_array_equal


def eligible(cache):
    assert digest(cache/'manifest.json') == MANIFEST
    m = load(cache/'manifest.json')
    allowed = {f'data{i:02d}.json' for i in [0, 49, *range(2, 24)]}
    assert set(m['shards']) == allowed and m['report']['used'] == 10831
    assert m['report']['empty'] == m['report']['duplicates'] == 0

    def shard(name):
        raw = BASE/name
        assert name in allowed and digest(raw) == m['shards'][name]
        return [x['story'].strip() for x in json.loads(raw.read_bytes())]

    stories = shard('data49.json')
    prefix = stories[:10831]
    assert all(prefix)
    assert len(b'\n\n'.join(t.encode() for t in prefix[:-1])) < m['report']['nbytes']
    assert len(b'\n\n'.join(t.encode() for t in prefix)) >= m['report']['nbytes']
    blocked = {canonical(t) for t in prefix}
    assert len(blocked) == len(prefix)
    kept, repeat, empty = {}, 0, 0
    for i in range(len(prefix), len(stories)):
        t = stories[i]
        if not t:
            empty += 1
            continue
        key = canonical(t)
        if key in blocked or key in kept:
            repeat += 1
            continue
        kept[key] = i
    before = len(kept)
    for name in sorted(allowed-{'data49.json'}):
        for text in shard(name):
            kept.pop(canonical(text), None)
    metadata = dict(size=len(stories), skip=len(prefix), empty=empty, repeated=repeat,
                    cross=before-len(kept), eligible=len(kept))
    print('Unique new stories', metadata)
    return [(i, stories[i]) for i in kept.values()], metadata


def candidates(stories, tokenizer, pieces, meta):
    rng = np.random.default_rng(4761)
    long, short = [], []
    overlaps = 0
    for start in range(0, len(stories), 256):
        batch = stories[start:start+256]
        encoded = tokenizer.encode_batch_fast([text for _, text in batch], add_special_tokens=False)
        for (i, text), row in zip(batch, encoded, strict=True):
            assert tokenizer.decode(row.ids) == text
            assert b''.join(pieces[t] for t in row.ids) == text.encode()
            length = len(row.ids)
            if length < 64:
                continue
            if length < 128:
                short.append((i, length, 0, np.array(row.ids[:64], '<u2')))
                continue
            off = int(rng.integers(length-127))
            window = np.array(row.ids[off:off+128], '<u2')
            if ngrams(window[:64], 4) & ngrams(window[64:96], 4):
                overlaps += 1
            else:
                long.append((i, length, off, window))
    meta.update(short=len(short), long=len(long), overlap=overlaps)
    return [long[i] for i in rng.permutation(len(long))], [short[i] for i in rng.permutation(len(short))]


def reserve(long, short, n, extra):
    selectors, queries, sources, seen, qseen = [], set(), set(), set(), set()
    skipped = []
    for group, count in ((long, n), (short, extra)):
        accepted, rejects = 0, 0
        for item in group:
            candidate = item[-1]
            text, query = candidate[:64], candidate[64:96]
            s16 = ngrams(text, 16)
            q16 = ngrams(query, 16) if len(query) else set()
            if (text.tobytes() in seen or (len(query) and query.tobytes() in qseen)
                    or (q16 & sources) or (q16 & s16) or (s16 & queries)):
                rejects += 1
                continue
            sources.update(s16)
            queries.update(q16)
            seen.add(text.tobytes())
            if len(query):
                qseen.add(query.tobytes())
            selectors.append(item)
            accepted += 1
            if accepted == count:
                break
        assert accepted == count, 'Insufficient eligible stories'
        skipped.append(rejects)
    assert not sources.intersection(queries)
    return selectors, skipped


def arrange(chosen):
    assert len(chosen) == M and len({k[0] for k in chosen}) == M
    text = np.stack([r[-1] for r in chosen[:N]])
    src = np.stack([r[-1][:64] for r in chosen])
    metadata = np.array([r[:3] for r in chosen], 'i8')
    slots = np.empty(M, 'i8')
    age = np.empty(M, 'u1')
    rng = np.random.default_rng(4762)
    for j in range(4):
        qs = j*Q+np.arange(Q)
        extras = N+j*(B-Q)+np.arange(B-Q)
        key = np.concatenate((qs, extras))
        ordering = rng.permutation(B)
        slots[key] = j*B+ordering
        age[slots[qs]] = np.arange(Q) % 6
        age[np.sort(slots[extras])] = np.arange(B-Q) % 6
    eq(np.sort(slots), np.arange(M))
    assert len(np.unique(text[:, 64:96], axis=0)) == N and len(np.unique(src, axis=0)) == M
    loc = slots[:N].copy()
    order = np.argsort(slots)
    eq(src[order][loc], text[:, :64])
    eq(age[loc], np.arange(N) % 6)
    eq(loc//B, np.arange(N)//Q)
    return dict(text=text, source=src[order], loc=loc, age=age, story=metadata[order])


def prepare(cache, corpus):
    stories, meta = eligible(cache)
    tokenizer = Tokenizer.from_file(str(corpus/'tokenizer.json'))
    pieces = [bytes.fromhex(x) for x in load(corpus/'pieces.json')]
    long, short = candidates(stories, tokenizer, pieces, meta)
    records, meta['rejected'] = reserve(long, short, N, M-N)
    a = arrange(records)
    a['letters'] = np.array([any(65 <= c <= 90 or 97 <= c <= 122 for c in item) for item in pieces])
    print('Panel', meta)
    return a, meta
