"""F457. Immutable mixed dates. No target addresses enter a ranking function."""
import numpy as np

from indirect_probe import leaders, lexical, unit


ARMS = ('Bookends', 'Rotate', 'First', 'Latest')
INDEX = ('Saved', 'Refresh', 'Fixed', 'Lexical', 'Current', 'Literal')
SCOPES = ('Present', 'Missing')
N, M, Q, B, H = 1536, 2048, 768, 1024, 6
eq = np.testing.assert_array_equal


def writer(arm, g):
    return (arm if g > 2 else '')+'G'+str(g)


def rotations(loc):
    assert len(loc) == len(np.unique(loc)) == N
    eq(loc//B, np.arange(N)//Q)
    base = np.full(M, -1, 'i2')
    base[loc] = np.arange(N) % H
    for j in range(2):
        bank = base[j*B:(j+1)*B]
        bank[bank < 0] = np.arange(B-Q) % H
    age = (base[None, :]+np.arange(H, dtype='i2')[:, None]) % H
    eq(np.sort(age, axis=0), np.repeat(np.arange(H)[:, None], M, axis=1))
    for row in age:
        for j in range(2):
            eq(np.bincount(row[loc[j*Q:(j+1)*Q]]), np.full(H, Q//H))
            eq(np.sort(np.bincount(row[j*B:(j+1)*B])), [170, 170, 171, 171, 171, 171])
    return age


def wrong(loc):
    return loc//B*B+(loc+1) % B


def by_date(x):
    # The assigned date of target i in rotation r is (r+i) mod 6.
    assert x.shape[:2] == (H, N)
    i = np.arange(N)
    return x[(np.arange(H)[:, None]-i) % H, i]


def posting(records, letters):
    """Packed lists in local bank addresses, one entry per distinct letter-bearing ID."""
    assert records.shape == (B, 64)
    used = np.zeros((len(letters), B), bool)
    used[records, np.arange(B)[:, None]] = True
    used[~letters] = False
    ptr = np.r_[0, used.sum(1).cumsum()].astype('<u4')
    ids = np.where(used)[1].astype('<u2')
    assert ptr[-1] == len(ids)
    return ptr, ids


def scan(ptr, ids, observed):
    width = np.diff(ptr.astype('i8'))
    idf = np.log((B+1)/(1+width))
    scores = np.zeros((len(observed), B))
    work = 0
    for i, x in enumerate(observed):
        for token in np.unique(x):
            slots = ids[ptr[token]:ptr[token+1]]
            scores[i, slots] += idf[token]
            work += len(slots)
    return scores, work


def parts(j, missing):
    bank = j ^ int(missing)
    return slice(j*Q, (j+1)*Q), slice(bank*B, (bank+1)*B)


def lexical_lists(a):
    out = {}
    for j in range(2):
        index = posting(a['source'][j*B:(j+1)*B], a['letters'])
        a['ptr'+str(j)], a['ids'+str(j)] = index
    for scope in SCOPES:
        work, lists = [], []
        for j in range(2):
            ask, read = parts(j, scope == 'Missing')
            bank = str(read.start//B)
            obs = a['text'][ask, 64:96]
            scores, count = scan(a['ptr'+bank], a['ids'+bank], obs)
            eq(scores, lexical(a['source'][read], obs, a['letters']))
            work.append(count)
            lists.append(leaders(scores)+read.start)
        a[scope+'Lexical'] = np.vstack(lists)
        out[scope] = work
    return out


def learned(query, keys, missing):
    assert query.shape == (N, 128) and keys.shape == (M, 128)
    lists = []
    for j in range(2):
        ask, read = parts(j, missing)
        scores = query[ask] @ keys[read].T
        assert np.isfinite(scores).all()
        lists.append(leaders(scores)+read.start)
    return np.vstack(lists)


def directions(x):
    return unit(x.mean(-2, dtype='f8'))


def rank(a):
    """Precompute every list before scoring a single observed or future passage."""
    for scope in SCOPES:
        missing = scope == 'Missing'
        a[scope+'Fixed'] = learned(directions(a['G2Query']), directions(a['G2Keys']), missing)
        for arm in ARMS:
            q = directions(a[arm+'G5Query'])
            a[arm+scope+'Current'] = learned(q, directions(a[arm+'G5Keys']), missing)
            saved = np.stack([directions(a[writer(arm, g)+'Keys']) for g in range(H)])
            fresh = directions(a[arm+'Refresh'])
            for name, versions in [('Saved', saved), ('Refresh', fresh)]:
                k = arm+scope+name
                a[k] = np.stack([learned(q, versions[row, np.arange(M)], missing) for row in a['age']])
                if not missing:
                    a[k+'Only'] = np.stack([learned(q, k_g, False) for k_g in versions])
                    if name == 'Saved':
                        eq(a[k+'Only'][-1], a[arm+scope+'Current'])


def routes():
    for arm in ARMS:
        for scope in SCOPES:
            for idx in INDEX:
                yield arm, scope, idx


def candidates(a, arm, scope, idx):
    if idx in ('Saved', 'Refresh'):
        return a[arm+scope+idx]
    k = scope+'Lexical' if idx == 'Literal' else scope+idx
    x = a[arm+k] if idx == 'Current' else a[k]
    return np.broadcast_to(x, (H, N, 8))


def calendar(a, idx, slots):
    if idx == 'Current':
        return np.full_like(slots, 5)
    return a['age'][np.arange(H).reshape((H,)+(1,)*(slots.ndim-1)), slots]


def controls():
    # Stable rank ties and bank wrap. Check rearranging by target date is invertible.
    eq(leaders(np.zeros((2, B))), np.tile(np.arange(8), (2, 1)))
    eq(wrong(np.array([1023, 2047, 0, 1024])), [0, 1024, 1, 1025])
    loc = np.r_[np.arange(Q), B+np.arange(Q)]
    age = rotations(loc)
    eq(by_date(age[:, loc]), np.repeat(np.arange(H)[:, None], N, axis=1))
    x = np.arange(H*N).reshape(H, N)
    eq(by_date(x)[age[:, loc], np.arange(N)], x)
