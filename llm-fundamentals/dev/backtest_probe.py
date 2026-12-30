"""F437. Keep the unused suffix of F430's story permutation and add short distractors."""
import numpy as np

from indirect_probe import ngrams, lexical, leaders, bits, unit, best
from trust_panel import blend

N = 1536
Q = 768
B = 1024
eq = np.testing.assert_array_equal


def choose_stories(ids, vocab, offsets, old):
    double = np.array([b'\n\n' in piece for piece in vocab])[ids]
    begin = np.array([x.startswith(b'\n') for x in vocab])[ids]
    end = np.array([x.endswith(b'\n') for x in vocab])[ids]
    double[1:] |= end[:-1] & begin[1:]
    double[:-1] |= end[:-1] & begin[1:]
    valid = np.r_[False, ~double, False]
    spans = np.flatnonzero(valid[1:] != valid[:-1]).reshape(-1, 2)
    previous = np.zeros(len(ids), bool)
    previous[768*np.arange(2048)[:, None]+np.arange(64)] = True
    previous[768*offsets[:, None]+np.arange(128)] = True
    rng = np.random.default_rng(4301)
    short, full = [], []
    for i, j in spans:
        if j-i < 64 or previous[i:j].any():
            continue
        if j-i < 128:
            short.append(i)
            continue
        k = i+rng.integers(j-i-127)
        if not ngrams(ids[k:k+64], 4) & ngrams(ids[k+64:k+96], 4):
            full.append(k)
    assert len(short) == 604 and len(full) == 5696
    avoid = set().union(*(ngrams(ids[i:i+64], 16) for i in full))
    selected = [i for i in full if not ngrams(ids[i+64:i+96], 16) & avoid]
    assert len(selected) == 5690
    perm = rng.permutation(selected)
    eq(perm[:4096], old)
    reserved = perm[4096:4096+N]
    queries = set().union(*(ngrams(ids[k+64:k+96], 16) for k in reserved))
    assert not queries & avoid
    duplicate = {ids[k:k+64].tobytes() for k in reserved}
    assert len(duplicate) == N
    available = []
    for k in short:
        record = ids[k:k+64]
        if record.tobytes() in duplicate or ngrams(record, 16) & queries:
            continue
        duplicate.add(record.tobytes())
        available.append(k)
    assert len(available) >= 512
    rng = np.random.default_rng(4371)
    extra = rng.choice(available, size=512, replace=False)
    starts, location = [], []
    for i in range(2):
        bank = np.r_[reserved[Q*i:Q*(i+1)], extra[256*i:256*(i+1)]]
        order = rng.permutation(B//2)
        slots = (order[:, None]*2 + np.arange(2)).ravel()
        starts.append(bank[slots])
        location.append(np.argsort(slots)[:Q]+i*B)
    starts, loc = np.concatenate(starts), np.concatenate(location)
    eq(starts[loc], reserved)
    eq(loc % 2, np.arange(N) % 2)
    eq(loc//B, np.arange(N)//Q)
    assert len(set(np.r_[starts, old])) == 6144
    text = ids[reserved[:, None]+np.arange(128)]
    records = ids[starts[:, None]+np.arange(64)]
    eq(records[loc], text[:, :64])
    assert np.unique(records, axis=0).shape == (2048, 64)
    assert np.unique(text[:, 64:96], axis=0).shape == (N, 32)
    novel = ~(text[:, 96:, None] == text[:, None, :64]).any(2)
    assert (novel.reshape(2, -1).sum(1) >= 12000).all()
    return dict(available=np.array(len(available)), loc=loc, starts=starts, text=text,
                source=records, absent=novel)


def rank(query, vectors, records, keys, letters, missing):
    parts = {k: [] for k in ('Lexical', 'Learned', 'Mixed')}
    for bank in range(2):
        idx = bank ^ int(missing)
        q, memory = slice(bank*Q, (bank+1)*Q), slice(idx*B, (idx+1)*B)
        v = unit(vectors[q].mean(1, dtype='f8'))
        k = unit(keys[memory].mean(1, dtype='f8'))
        lex = leaders(lexical(records[memory], query[q], letters))+idx*B
        learned = leaders(v @ k.T)+idx*B
        for name, rows in zip(parts, (lex, learned, blend(lex, learned))):
            assert rows.shape == (Q, 8) and (rows//B == idx).all()
            assert np.all(np.diff(np.sort(rows, axis=1), axis=1) > 0)
            parts[name].append(rows)
    return {k: np.vstack(v) for k, v in parts.items()}


def winner(slots, price):
    choice = best(slots, price)
    total = bits(price).sum(2)
    sorted_cost = np.sort(total, axis=1)
    return choice, sorted_cost[:, 1]-sorted_cost[:, 0]


def qualification(a):
    good = np.all(a['source'] == a['archive'], axis=1)
    checks = dict(archive=True, search=True, useful=True)
    report = []
    for bank in range(2):
        for date in range(2):
            slots = np.arange(bank*B+date, (bank+1)*B, 2)
            cases = np.arange(bank*Q+date, (bank+1)*Q, 2)
            loc = a['loc'][cases]
            assert len(loc) == 384 and len(slots) == 512 and np.isin(loc, slots).all()
            row = dict(bank=bank, date=date, full=int(good[slots].sum()),
                       eligible=int(good[loc].sum()), absent=int(a['absent'][cases].sum()))
            checks['archive'] &= row['full']/512 >= .85 and row['eligible']/384 >= .85
            for k, minimum in [('Lexical', .40), ('Learned', .10), ('Mixed', 0.)]:
                found = a['Present'+k+'List'][cases]
                row[k] = int(np.count_nonzero(found == loc[:, None]))
                damaged = found == ((loc+1) % B+bank*B)[:, None]
                row[k+'Damaged'] = int(damaged.sum())
                if minimum:
                    checks['search'] &= row[k]/384 >= minimum and row[k+'Damaged']/384 < .05
            for k in ('Located', 'Recent', 'Wrong'):
                row[k] = float(bits(a[k][cases]).mean())
            checks['useful'] &= row['Recent']-row['Located'] >= .10 and row['Wrong']-row['Located'] >= .20
            report.append(row)
    return report, checks
