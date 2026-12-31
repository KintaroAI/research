"""F471. Stable subword addresses with a fixed budget and a shared frequency table."""
import numpy as np

from reindex_panel import H, N, M, B, Q, parts, leaders, wrong, SCOPES

ARMS = ('Bookends', 'Latest')
SAVED = ('All', 'Rare8', 'Rare16', 'Rare32', 'First16', 'Random16')
MIGRATED = ('ReadAll', 'Read8', 'Read16', 'Read32')
METHODS = ('Bank',)+SAVED+MIGRATED
BUDGET = (('All', 64), ('8', 8), ('16', 16), ('32', 32))
VOCAB, PAD = 10000, 65535
eq = np.testing.assert_array_equal


def frequency(blocks):
    assert blocks.ndim == 2 and blocks.shape[1] == 64 and blocks.max() < VOCAB
    x = np.sort(blocks, axis=1)
    keep = np.ones_like(x, dtype=bool)
    keep[:, 1:] = x[:, 1:] != x[:, :-1]
    return np.bincount(x[keep], minlength=VOCAB).astype('<u4')


def count_again(blocks):
    # Independent per-row incidence matrices on small chunks.
    out = np.zeros(VOCAB, dtype='i8')
    for j in range(0, len(blocks), 256):
        batch = blocks[j:j+256]
        seen = np.zeros((len(batch), VOCAB), bool)
        seen[np.arange(len(batch))[:, None], batch] = True
        out += seen.sum(axis=0)
    return out


def weights(count):
    assert count.shape == (VOCAB,) and count.dtype == np.uint32 and count.max() <= 65536
    return np.log(65537/(1+count.astype('f8')))


def addresses(records, letter, df, controls):
    assert records.shape[1] == 64 and records.max() < VOCAB
    top = np.full(records.shape, PAD, dtype='<u2')
    out = {}
    if controls:
        first = out['First16'] = top[:, :16].copy()
        random = out['Random16'] = first.copy()
        rng = np.random.default_rng(4711)
    for j, row in enumerate(records):
        ids, position = np.unique(row[letter[row]], return_index=True)
        size = min(16, len(ids))
        # IDs were sorted before the stable frequency sort.
        top[j, :len(ids)] = ids[np.argsort(df[ids], kind='stable')]
        if controls:
            first[j, :size] = ids[np.argsort(position)[:size]]
            random[j, :size] = rng.permutation(ids)[:size]
    for suffix, limit in BUDGET:
        k = ('Rare' if suffix != 'All' else '')+suffix if controls else 'Read'+suffix
        out[k] = top[:, :limit].copy()
    return out


def construct(a):
    original = addresses(a['source'], a['letters'], a['df'], True)
    for k, x in original.items():
        a[k+'Tags'] = x
    counts = {}
    for arm in ARMS:
        counts[arm] = []
        built = [addresses(text, a['letters'], a['df'], False) for text in a[arm+'Read']]
        good = np.all(a[arm+'Read'] == a['source'], axis=-1)
        for k in MIGRATED:
            v = a[arm+k+'Tags'] = np.stack([row[k] for row in built])
            match = 'All' if k == 'ReadAll' else 'Rare'+k[4:]
            src = np.broadcast_to(original[match], v.shape)
            eq(v[good], src[good])
        counts[arm] = good.sum(axis=1).tolist()
    return counts


def rank(tags, observed, letter, df, missing):
    # A dense incidence matrix is temporary scratch, never retained as an address.
    assert tags.shape[0] == M and observed.shape == (N, 32)
    rarity = weights(df)
    lists = []
    for i in (0, 1):
        ask, read = parts(i, missing)
        bank = tags[read]
        used = np.zeros((VOCAB, B), bool)
        row, col = np.where(bank != PAD)
        ids = bank[row, col]
        assert np.all(letter[ids])
        used[ids, row] = True
        assert int(used.sum()) == len(row)
        scores = np.zeros((Q, B))
        for j, text in enumerate(observed[ask]):
            for t in np.unique(text[letter[text]]):
                scores[j, used[t]] += rarity[t]
        lists.append(leaders(scores)+read.start)
    return np.vstack(lists)


def baseline(a):
    # Hold out every compact claim until the full static index is qualified.
    for scope in SCOPES:
        a[scope+'Bank'] = a[scope+'Lexical']
        a[scope+'All'] = rank(a['AllTags'], a['text'][:, 64:96], a['letters'], a['df'], scope == 'Missing')
    checks = []
    for i in (0, 1):
        ask, read = parts(i, False)
        loc = a['loc'][ask]
        found = a['PresentAll'][ask]
        assert ((found >= read.start) & (found < read.stop)).all()
        checks.append(dict(hits=int((found == loc[:, None]).sum()),
                           shifted=int((found == wrong(loc)[:, None]).sum())))
    return checks


def remaining(a):
    def search(tags):
        return rank(tags, a['text'][:, 64:96], a['letters'], a['df'], scope == 'Missing')
    for scope in SCOPES:
        for key in SAVED[1:]:
            a[scope+key] = search(a[key+'Tags'])
        for arm in ARMS:
            for key in MIGRATED:
                versions = a[arm+key+'Tags']
                a[arm+scope+key] = np.stack([search(versions[dates, np.arange(M)]) for dates in a['age']])


def rows(methods=METHODS):
    for arm in ARMS:
        for scope in SCOPES:
            for method in methods:
                yield arm, scope, method


def candidates(a, arm, scope, kind):
    if kind in MIGRATED:
        return a[arm+scope+kind]
    return np.broadcast_to(a[scope+kind], (H, N, 8))


def controls():
    x = np.zeros((3, 64), 'u2')
    x[0, :7] = [4, 5, 4, 3, 4, 7, 1]
    x[1, :4] = [1, 3, 1, 4]
    x[2] = np.arange(64)
    allowed = np.arange(VOCAB) > 1
    counts = frequency(x)
    eq(counts, count_again(x))
    v = addresses(x, allowed, counts, True)
    eq(v['Rare8'][0], [5, 7, 3, 4]+[PAD]*4)
    eq(v['First16'][0, :4], [4, 5, 3, 7])
    eq(v['Rare16'][2], [2, 6]+list(range(8, 22)))
    eq(v['Random16'], addresses(x, allowed, counts, True)['Random16'])
    eq(np.sort(v['Random16'][0]), np.sort(v['Rare16'][0]))
    assert v['Rare16'].nbytes == 96
    changed = x.copy()
    changed[0, 1] = 99
    migrated = addresses(changed, allowed, counts, False)
    assert migrated['Read8'][0, 0] == 99
    eq(migrated['Read8'][1:], v['Rare8'][1:])
    eq(leaders(np.zeros((1, B))), [np.arange(8)])
