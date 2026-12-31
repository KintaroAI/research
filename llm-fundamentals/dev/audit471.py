"""F471. Independent CPU reconstruction from frozen bank text, reader output and full logits stats."""
from pathlib import Path
import sys

import numpy as np
from audit257 import load, digest
from audit430 import first
from audit436 import near, costs
from audit457 import harm, lookup

eq = np.testing.assert_array_equal
PATHS = ('Bookends', 'Latest')
FIXED = ('All', 'First16', 'Random16', 'Rare8', 'Rare16', 'Rare32')
LIVE = ('ReadAll', 'Read8', 'Read16', 'Read32')
METHODS = ('Bank',)+FIXED+LIVE
N = 1536
Q = np.arange(N)


def inputs(a, s, root):
    ref = root/'exp_00457/001_reindex'
    assert digest(ref/'verified.json') == s['f457']
    f = load(ref/'verified.json')
    assert digest(ref/'records.npz') == f['raw']
    with np.load(ref/'records.npz') as z:
        for k in ('text', 'source', 'loc', 'age', 'vocab', 'records', 'letters', 'BookendsRead', 'LatestRead', 'Recent'):
            eq(z[k], a[k])
        for scope in ('Present', 'Missing'):
            eq(z[scope+'Lexical'], a[scope+'Bank'])
            for path in PATHS:
                for label in ['Slot', 'Gap', 'Keep', 'Gain']:
                    eq(a[path+scope+'Bank'+label], z[path+scope+'Lexical'+label])
    assert s['cutoff'] == load(root/'exp_00430/001_trust/verified.json')['cutoffs']['Lexical']['bits']
    train = np.memmap(root/'exp_00257/001_corpus/train.bin', mode='r', dtype='<u2')
    freq = np.zeros(10000, int)
    for block in train[:4194304].reshape(65536, 64):
        freq[list(set(block))] += 1
    eq(a['df'], freq)
    assert a['df'].nbytes == s['table_bytes'] == 40000
    return f, freq


def dictionaries(a, s, count):
    rng = np.random.default_rng(4711)
    def check(block, original, data):
        for j, row in enumerate(block):
            ids = list(dict.fromkeys(t for t in row.tolist() if a['letters'][t]))
            ranking = sorted(ids, key=lambda t: (count[t], t))
            expected = {}
            if original:
                expected['First16'] = ids[:16]
                expected['Random16'] = rng.permutation(sorted(ids))[:16].tolist()
            for k in (8, 16, 32, 64):
                if original:
                    name = 'All' if k == 64 else 'Rare'+str(k)
                else:
                    name = 'ReadAll' if k == 64 else 'Read'+str(k)
                expected[name] = ranking[:k]
            for k, valid in expected.items():
                width = data[k].shape[1]
                assert data[k][j].tolist() == valid+[65535]*(width-len(valid))

    check(a['source'], True, {k: a[k+'Tags'] for k in FIXED})
    for k in FIXED:
        x = a[k+'Tags']
        assert x.nbytes == s['tag_bytes'][k] and (x < 65535).sum() == s['counts'][k]
    for arm in PATHS:
        unchanged = np.all(a[arm+'Read'] == a['source'], axis=-1)
        eq(unchanged.sum(1), s['unchanged'][arm])
        for d in range(6):
            check(a[arm+'Read'][d], False, {k: a[arm+k+'Tags'][d] for k in LIVE})


def rebuilt(tags, queries, weight, missing):
    choices = []
    for bank in range(2):
        start = 1024*(bank ^ int(missing))
        posts = {}
        for j, ids in enumerate(tags[start:start+1024].tolist()):
            for t in ids:
                if t != 65535:
                    posts.setdefault(t, []).append(j)
        table = np.zeros((768, 1024))
        for i, row in enumerate(queries[768*bank:768*(bank+1)]):
            for t in row:
                if t in posts:
                    table[i, posts[t]] += weight[t]
        choices.append(start+first(table))
    return np.vstack(choices)


def rankings(a, freq):
    weight = np.log(65537/(freq+1))
    queries = [sorted(set(x)) for x in a['text'][:, 64:96].tolist()]
    for scope in ('Present', 'Missing'):
        missing = scope == 'Missing'
        for k in FIXED:
            eq(a[scope+k], rebuilt(a[k+'Tags'], queries, weight, missing))
        for path in PATHS:
            for k in LIVE:
                base = a[path+k+'Tags']
                selected = base[0].copy()
                for rot, dates in enumerate(a['age']):
                    for g in range(6):
                        selected[dates == g] = base[g, dates == g]
                    eq(a[path+scope+k][rot], rebuilt(selected, queries, weight, missing))


def score(a, r, s, visited, arm, scope, name):
    loc, recent = a['loc'], costs(a['Recent'])
    base = 1 if arm == 'Bookends' else 19
    k = arm+scope+name
    for d in range(6):
        rot = (d-Q) % 6
        slots = a[k][rot, Q] if name in LIVE else a[scope+name]
        eq(slots//1024, np.broadcast_to((Q[:, None]//768) ^ int(scope == 'Missing'), slots.shape))
        ages = a['age'][rot[:, None], slots]
        ptr = a['records'][base+ages, slots]
        log = lookup(a, 'Observed', ptr, visited)
        cost = costs(log).sum(-1)
        order = np.argsort(cost, kind='stable')
        win, next_best = order[:, 0], order[:, 1]
        gap = cost[Q, next_best]-cost[Q, win]
        high = gap > s['cutoff']
        slot = slots[Q, win]
        near(gap, a[k+'Gap'][rot, Q])
        eq(high, a[k+'Keep'][rot, Q])
        eq(slot, a[k+'Slot'][rot, Q])
        record = ptr[Q, win]
        future = costs(lookup(a, 'Future', record, visited))
        context = np.where(high, .75, .0625)
        gain = np.log2((1-context)+context*np.exp2((recent-future).sum(1)))/32
        near(gain, a[k+'Gain'][d])
        assert np.all((-32*gain) <= -np.log2(1-context)+1e-10)
        present = np.any(slots == loc[:, None], axis=1)
        eq(present, a[k+'Offer'][d])
        chosen = loc == slot
        correct = chosen & np.all(a['vocab'][record] == a['text'][:, :64], axis=1)
        row = r['rows'][k][d]
        harm(row, gain)
        assert row['accepted'] == high.sum() and row['wrong_high'] == (high & ~chosen).sum()
        assert row['offered'] == present.sum() and row['selected'] == chosen.sum()
        assert row['exact'] == correct.sum() and row['positions'] == 950*N
        off = (loc+1) % 1024+1024*(loc//1024)
        assert row['shifted'] == (slots == off[:, None]).sum()


def intervals(a, r):
    tests = {}
    for tag, ref in [('Rare16', 'Bank'), ('Read16', 'Rare16')]:
        for g in range(6):
            k = tag+'G'+str(g)
            actual, base = ['BookendsPresent'+x for x in (tag, ref)]
            tests[k+'Cover'] = a[actual+'Offer'][g]-.9*a[base+'Offer'][g]
            tests[k+'Use'] = a[actual+'Gain'][g]
            tests[k+'Retention'] = tests[k+'Use']-.9*a[base+'Gain'][g]
            tests[k+'Missing'] = a['BookendsMissing'+tag+'Gain'][g]
    for tag in ('First16', 'Random16'):
        tests[tag] = a['BookendsPresentRare16Offer'][0].astype(int)-a['BookendsPresent'+tag+'Offer'][0]
    generator = np.random.default_rng(4712)
    x = np.column_stack(list(tests.values()))
    means = []
    for _ in range(200):
        draws = generator.integers(768, size=(25, 2, 768), dtype='i4')
        means.append((x[draws[:, 0]].sum(axis=1)+x[768+draws[:, 1]].sum(axis=1))/N)
    bounds = np.quantile(np.vstack(means), [.025, .975], axis=0)
    assert r['seed'] == 4712 and set(tests) == set(r['intervals'])
    for j, name in enumerate(tests):
        entry = r['intervals'][name]
        near(tests[name].mean(), entry['mean'])
        near(bounds[:, j], entry['bounds'])
    outcome = dict(compact='success', migration='success')
    for values, status in [(bounds[0], 'inconclusive'), (x.mean(0), 'negative')]:
        for k, v in zip(tests, values, strict=True):
            item = 'migration' if k.startswith('Read') else 'compact'
            if k.endswith('Missing'):
                miss = v < -.005
            elif k.endswith('Use') or k in ('First16', 'Random16'):
                miss = v <= 0
            else:
                miss = v < 0
            if miss:
                outcome[item] = status
    if any(tests['Rare16G'+str(d)+'Use'].mean() <= .10 for d in range(6)):
        outcome['migration'] = 'negative'
    assert outcome == r['decision']


def main(out, root):
    r, s = load(out/'verified.json'), load(out/'setup.json')
    assert all(row['value'] == 0 for row in s['observations'])
    assert r == load(out/'scores.json') and digest(out/'setup.json') == r['setup']
    assert digest(out/'records.npz') == r['raw']
    with np.load(out/'records.npz') as z:
        a = {k: z[k] for k in z.files}
    f457, freq = inputs(a, s, root)
    dictionaries(a, s, freq)
    print('Checked frequency counts, subsets and migrated lists')
    rankings(a, freq)
    print('Rankings rebuilt')
    visited = {}
    for phase, count in [('Observed', 44*6*N*8), ('Future', 44*6*N)]:
        codes = a[phase+'Code']
        assert np.all(np.diff(codes) > 0)
        assert r['work'][phase.lower()] == dict(logical=count, priced=len(codes))
        visited[phase] = np.zeros(len(codes), bool)
    for arm in PATHS:
        for scope in ('Present', 'Missing'):
            for name in METHODS:
                score(a, r, s, visited, arm, scope, name)
            ref = f457['rows'][arm+scope+'Lexical']
            for d, row in enumerate(r['rows'][arm+scope+'Bank']):
                assert all(ref[d][k] == v for k, v in row.items())
    assert all(x.all() for x in visited.values())
    intervals(a, r)
    print('Verified selection, prices, exact reads, gains, paired bounds and decisions')


if __name__ == '__main__':
    assert __debug__
    main(*map(Path, sys.argv[1:]))
