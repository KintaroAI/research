"""F495. Put one complete original open story inside a fixed classroom frame."""
import re

import numpy as np
from tokenizers import Tokenizer

from audit257 import digest, load
from story_corpus import BASE, canonical

PAIRS = [('Lily', 'Lucy'), ('Sara', 'Rose'), ('Anna', 'Emma'), ('Mia', 'Amy'),
         ('Tom', 'Sam'), ('Ben', 'Max'), ('Tim', 'Bob'), ('Jack', 'John')]
N = 64
ANCHORS = ('Near', 'Short', 'Blind')
INTRO = ("It was story time at school. The children sat on a big rug and waited. "
         "Every day, one child got to read a story to the class. Today it was a little girl's turn. "
         "She had picked a book with a red cover and lots of pretty pictures. "
         "She felt a little shy, but all her friends were eager to hear the story. "
         "She sat in the big chair next to the teacher. She took a deep breath. "
         "She looked at all her friends and remembered what her mother had told her. "
         "She could do it! The room grew quiet. The teacher smiled at")
BEFORE = ' and said, "You can start now." The little girl opened the book and began to read.\n\n'
AFTER = ('\n\nWhen the story was over, the little girl closed the book. The children clapped. '
         'Even the child who was usually noisy had listened all the way through. '
         'Everyone wanted to hear it again. The teacher smiled at')
ASK = ' and said, "Thank you,'
eq = np.testing.assert_array_equal


def recover(cache):
    meta = load(cache/'manifest.json')
    raw = (cache/'report.bin').read_bytes()
    assert digest(cache/'report.bin') == meta['report']['sha']
    path = BASE/'data49.json'
    assert digest(path) == meta['shards'][path.name]
    records, seen = [], set()
    for j, row in enumerate(load(path)):
        body = row['story'].strip()
        code = canonical(body)
        if body and code not in seen:
            seen.add(code)
            records.append((j, body))
        if len(records) == meta['report']['used']:
            break
    assert len(records) == 10831
    assert b'\n\n'.join(s.encode() for _, s in records)[:len(raw)] == raw
    return records[:-1]


def sources(tok, cache, f228, f242, f258):
    old = {row['report_row'] for f in (f228, f242) for row in load(f/'setup.json')['rows']}
    docs = {row['doc'] for row in load(f258/'rows.json')}
    assert len(old) == len(docs) == 512
    records = recover(cache)
    by_id = {tok.encode(' '+w).ids[0] for pair in PAIRS for w in pair}
    assert len(by_id) == 16
    size, candidates = [], []
    previous, longest = 0, 0
    for (index, s), z in zip(records, tok.encode_batch([s for _, s in records]), strict=True):
        ids = z.ids
        size.append(len(ids))
        times = {}
        for j, token in enumerate(ids):
            if token in by_id:
                where = times.setdefault(token, [])
                where.append(j)
                if len(where) == 2:
                    longest = max(longest, where[1]-where[0])
        left, right = previous, previous+len(s.encode())
        previous = right+2
        if left < 300000 or old.intersection(range(left//8192, (right-1)//8192+1)):
            continue
        if canonical(s).hex() in docs:
            continue
        words = set(re.findall('[a-z]+', s.casefold()))
        options = [j for j, p in enumerate(PAIRS) if not words.intersection(w.casefold() for w in p)]
        if options:
            candidates.append((index, s, left, len(ids), options))
    stats = dict(usable=len(candidates), first_gap=longest, complete=len(size),
                 at512=int((np.array(size) >= 512).sum()), at640=int((np.array(size) >= 640).sum()))
    assert stats == dict(usable=5408, first_gap=373, complete=10830, at512=92, at640=28)
    return stats, candidates


def assign(records):
    rng = np.random.default_rng(4951)
    used = set()
    for condition, lo, hi in [('Long', 450, 810), ('Short', 80, 108)]:
        order = rng.permutation(len(records))
        for i in range(N):
            j = next(int(z) for z in order if z not in used and i % 8 in records[z][4]
                     and lo <= records[z][3] <= hi)
            used.add(j)
            yield condition, i, records[j]
    assert len(used) == 2*N


def frame(j):
    if j < 4:
        return INTRO, BEFORE, AFTER, 'her'
    first = INTRO.replace('girl', 'boy').replace('She', 'He').replace(' her ', ' his ').replace(' her.', ' him.')
    return first, BEFORE.replace('girl', 'boy'), AFTER.replace('girl', 'boy'), 'him'


def example(tok, j, body, condition):
    first, second, third, pronoun = frame(j)
    a, b = PAIRS[j]
    ids = [tok.encode(' '+word).ids for word in (a, b)]
    assert all(len(seq) == 1 for seq in ids)
    labels = np.array(ids, dtype='i8').ravel()
    text = np.zeros((2, 1024), dtype='i8')
    early = len(tok.encode(first).ids)
    for i, name in enumerate((a, b)):
        before = name if condition in ('Long', 'Short') else pronoun
        after = name if condition == 'Near' else pronoun
        prefix = first+' '+before+second+body+third
        late = len(tok.encode(prefix).ids)
        x = prefix+' '+after+ASK
        q = len(tok.encode(x).ids)-1
        assert q < 1023 and q > late > early == 118
        for y, token in zip((a, b), labels):
            full = x+' '+y+'!"'
            raw = tok.encode(full).ids
            assert raw[:q+1] == tok.encode(x).ids and raw[q+1] == token
            assert tok.decode(raw) == full
        text[i, :q+1] = raw[:q+1]
        text[i, q+1] = labels[0]
    cue = dict(Long=early, Short=early, Near=late, Blind=-1)[condition]
    eq(np.where(text[0] != text[1])[0], [] if cue < 0 else [cue])
    copy = np.isin(text[:, :q+1], labels)
    eq(copy.sum(1), [0, 0] if cue < 0 else [1, 1])
    if cue >= 0:
        eq(text[np.arange(2), copy.argmax(1)], labels)
        assert np.all(text[:, cue] == labels)
        assert (q//128-cue//128 > 4) == (condition == 'Long')
    return dict(text=text, q=q, cue=cue, labels=labels)


def select(f257, cache, f228, f242, f258):
    tok = Tokenizer.from_file(str(f257/'tokenizer.json'))
    stats, available = sources(tok, cache, f228, f242, f258)
    results = {k: [] for k in ('Long', *ANCHORS)}
    for kind, i, (index, s, offset, size, _) in assign(available):
        for name in (('Near', 'Blind', 'Long') if kind == 'Long' else ('Short',)):
            row = example(tok, i % len(PAIRS), s, name)
            results[name].append(dict(row, record=index, offset=offset, size=size))
    data = {k: {field: np.stack([r[field] for r in rows]) for field in rows[0]}
            for k, rows in results.items()}
    eq(data['Long']['q'], data['Near']['q'])
    eq(data['Blind']['q'], data['Near']['q'])
    assert len(set(np.r_[data['Long']['record'], data['Short']['record']])) == 2*N
    return stats, data
