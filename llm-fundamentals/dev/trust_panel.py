"""F430. Independent story windows and two retrieval routes over one decoded archive."""
import numpy as np
from indirect_probe import ngrams, lexical, leaders, bits
from datecal_probe import unit

POLICIES = ('Lexical', 'Learned', 'Mixed', 'Shift')
N = 2048
BANK = 1024
eq = np.testing.assert_array_equal


def windows(stream, vocab, prior):
    boundary = np.array([b'\n\n' in v for v in vocab])[stream]
    starts = np.array([v.startswith(b'\n') for v in vocab])[stream]
    ends = np.array([v.endswith(b'\n') for v in vocab])[stream]
    boundary[1:] |= ends[:-1] & starts[1:]
    boundary[:-1] |= ends[:-1] & starts[1:]
    active = np.r_[False, ~boundary, False]
    intervals = np.flatnonzero(active[:-1] != active[1:]).reshape(-1, 2)
    blocked = np.zeros(len(stream), bool)
    blocked[np.arange(N)[:, None]*768+np.arange(64)] = True
    blocked[prior[:, None]*768+np.arange(128)] = True
    rng = np.random.default_rng(4301)
    eligible = []
    for i, end in intervals:
        if end-i < 128 or blocked[i:end].any():
            continue
        start = i+rng.integers(end-i-127)
        row = stream[start:start+128]
        if not ngrams(row[:64], 4) & ngrams(row[64:96], 4):
            eligible.append(start)
    assert len(eligible) == 5696
    source = set().union(*(ngrams(stream[j:j+64], 16) for j in eligible))
    filtered = np.array([j for j in eligible if not ngrams(stream[j+64:j+96], 16) & source])
    assert len(filtered) == 5690
    indices = rng.permutation(filtered)[:2*N]
    text = stream[indices[:, None]+np.arange(128)]
    assert (np.diff(np.sort(indices)) >= 128).all()
    for x in (text[:, :64], text[:, 64:96]):
        assert len(np.unique(x, axis=0)) == 2*N
    letters = np.array([any(65 <= c <= 90 or 97 <= c <= 122 for c in x) for x in vocab])
    absent = ~(text[:, 96:, None] == text[:, None, :64]).any(2)
    assert np.min(absent.reshape(4, -1).sum(1)) >= 16000
    return dict(starts=indices, text=text, letters=letters, absent=absent)


def blend(lex, learned):
    """Leave the first six lexical rows fixed. Drop duplicates before taking two more."""
    initial = lex[:, :6]
    unused = ~(learned[:, :, None] == initial[:, None, :]).any(2)
    keep = unused & (unused.cumsum(1) <= 2)
    assert (keep.sum(1) == 2).all()
    return np.concatenate((initial, learned[keep].reshape(len(lex), 2)), axis=1)


def lists(q, observed, eligible, archive, letters, adjacent):
    """Each integer output is a global memory row. No source address is used in a scan."""
    items = {k: [] for k in POLICIES}
    for i in range(4):
        j = i ^ int(adjacent)
        rows = slice(i*BANK, (i+1)*BANK)
        candidates = slice(j*BANK, (j+1)*BANK)
        features = lexical(archive[candidates], observed[rows], letters)
        lex = leaders(features)+j*BANK
        similarities = unit(q[rows].mean(1, dtype='f8')) @ unit(eligible[candidates].mean(1, dtype='f8')).T
        learned = leaders(similarities)+j*BANK
        result = dict(Lexical=lex, Learned=learned, Mixed=blend(lex, learned),
                      Shift=blend(lex, np.roll(learned, 1, axis=0)))
        for k, ids in result.items():
            assert (ids//BANK == j).all() and (np.diff(np.sort(ids), axis=1) > 0).all()
            items[k].append(ids)
    return {k: np.vstack(blocks) for k, blocks in items.items()}


def choose(slots, price):
    assert slots.shape == (N, 8) and price.shape == (N, 8, 32, 2)
    total = bits(price).sum(2)
    sorted_cost = np.sort(total, axis=1)
    margin = sorted_cost[:, 1]-sorted_cost[:, 0]
    selected = slots[np.arange(len(slots)), total.argmin(1)]
    return selected, margin


def calibrate(margin):
    assert margin.shape == (N,) and np.isfinite(margin).all()
    threshold = float(np.partition(margin, -103)[-103])
    assert (margin > threshold).sum() <= 102
    return threshold


def qualification(a, own):
    """Only eligibility, component baselines and known-address readouts are inspected."""
    ready = dict(read=True, search=True, useful=True)
    groups = []
    for bank in range(4):
        for date in range(2):
            group = np.arange(bank*BANK+date, (bank+1)*BANK, 2)
            assert len(group) == 512
            good = (a['archive'][group] == a['text'][group, :64]).all(1)
            row = dict(bank=bank, date=date, exact=int(good.sum()),
                       absent=int(a['absent'][group].sum()))
            ready['read'] &= good.mean() >= .85
            for k, target in [('Learned', .10), ('Lexical', .40)]:
                found = (own[k][group] == group[:, None]).any(1)
                shifted = ((own[k][group]+1) % BANK == (group % BANK)[:, None]).any(1)
                row[k], row[k+'Damaged'] = int(found.sum()), int(shifted.sum())
                ready['search'] &= found.mean() >= target and shifted.mean() < .05
            for k in ('Recent', 'Located', 'Wrong'):
                row[k] = float(bits(a[k][group]).mean())
            ready['useful'] &= row['Recent']-row['Located'] >= .10 and row['Wrong']-row['Located'] >= .20
            groups.append(row)
    return groups, {k: bool(v) for k, v in ready.items()}


def controls():
    lex = np.arange(8)[None, :]
    candidate = np.array([[3, 1, 2, 6, 8, 7, 5, 10]])
    eq(blend(lex, candidate), [[0, 1, 2, 3, 4, 5, 6, 8]])
    x = np.tile(np.roll(lex, 1), (N, 1))
    price = np.ones((N, 8, 32, 2))
    row, gap = choose(x, price)
    assert (row == 7).all() and (gap == 0).all()
    price[:, 2, 0, 1] += np.log(2.)
    winner, amount = choose(x, price)
    assert (winner == 1).all() and np.allclose(amount, 1.)
    assert calibrate(np.arange(N)) == N-103
    tie = np.arange(N).clip(max=N-105)
    assert not (tie > calibrate(tie)).any()
    rows = np.arange(2*N, dtype='<u2')
    ids = np.tile(rows[:, None] % 16, (1, 32))
    vec = np.random.default_rng(4303).normal(size=(len(ids), 1, 8))
    for paired in (False, True):
        result = lists(vec, ids, vec, ids, np.ones(16, bool), paired)
        expected = np.repeat((np.arange(4) ^ int(paired)), BANK)
        for arm in POLICIES:
            assert (result[arm]//BANK == expected[:, None]).all()
        shifted = np.roll(result['Learned'].reshape(4, BANK, 8), 1, 1).reshape(-1, 8)
        eq(result['Shift'], blend(result['Lexical'], shifted))
