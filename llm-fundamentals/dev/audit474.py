"""F474 CPU audit. Check orthogonal optimality, composition and ranking independently."""
from pathlib import Path
import sys

import numpy as np
from audit257 import load, digest
from audit430 import first
from audit436 import near, costs
from audit457 import harm, lookup

eq = np.testing.assert_array_equal
N, H = 1536, 6
Q = np.arange(N)
REFERENCES = ('Saved', 'Refresh', 'Fixed')
LIVE = ('ChainOrth', 'ChainRidge', 'Shift', 'WrongOrth', 'WrongRidge', 'DirectOrth', 'DirectRidge')


def unit(x):
    y = x.astype('f8')
    return y/np.sqrt((y*y).sum(axis=-1, keepdims=True))


def apply(vectors, affine):
    return vectors.astype('f8')@affine[:128]+affine[128]


def check_fit(older, newer, layer, method):
    x, y = newer.astype('f8'), older.astype('f8')
    near(apply(x.mean(0), layer), y.mean(0))
    x -= x.mean(0)
    y -= y.mean(0)
    w = layer[:128]
    if method == 'Shift':
        eq(w, np.eye(128))
    elif method.endswith('Orth'):
        # The polar rotation maximizes trace against the cross moment.
        near(w.T@w, np.eye(128))
        moment = (x.T@y)/len(x)
        aligned = w.T@moment
        near(aligned, aligned.T)
        assert np.linalg.eigvalsh(aligned).min() > -1e-10
    else:
        scale = .01*np.sum(x*x)/128
        near((x.T@(y-x@w)-scale*w)/len(x), 0)


def audit_maps(a, r):
    train, val = np.split(a['anchors'], 2, axis=1)
    for method in LIVE:
        composed = np.vstack((np.eye(128), np.zeros((1, 128))))
        for g in range(5, 0, -1):
            src = train[5 if method.startswith('Direct') else g]
            target = train[g-1]
            if method.startswith('Wrong'):
                target = target[(np.arange(len(target))-g*1003) % len(target)]
            move = a[method+'Steps'][g-1]
            check_fit(target, src, move, method)
            if method.startswith('Direct'):
                composed = move.copy()
            else:
                # Probe the zero vector and basis, extracting the bias separately.
                points = np.vstack((np.eye(128), np.zeros((1, 128))))
                new = apply(apply(points, composed), move)
                new[:-1] -= new[-1]
                composed = new
            near(composed, a[method+'Total'][g-1])
        eq(a[method+'Total'][5], np.vstack((np.eye(128), np.zeros((1, 128)))))
    for method in ('Saved',)+LIVE:
        for g in range(H):
            q = unit(val[5] if method == 'Saved' else apply(val[5], a[method+'Total'][g]))
            k = unit(val[g])
            best = np.stack([(x@y.T).argmax(1) for x, y in zip(np.split(q, 8), np.split(k, 8))])
            row = r['anchors'][method][g]
            near((q*k).sum()/len(q), row['cosine'])
            assert row['self'] == (best == np.arange(1024)).sum()
            assert row['shift'] == (best == (np.arange(1024)+1) % 1024).sum()


def rebuild(a, arm, scope):
    key = scope+arm
    name = 'G2' if arm == 'Fixed' else 'BookendsG5'
    query = a[name+'Query'].astype('f8').sum(1)/2
    for b in (0, 1):
        start = 1024*(b ^ int(scope == 'Missing'))
        subset, bank = slice(768*b, 768*b+768), slice(start, start+1024)
        groups = np.empty((6, 768, 1024))
        for g in range(6):
            q = apply(query, a[arm+'Total'][g]) if arm in LIVE else query
            prefix = ('G' if g < 3 else 'BookendsG')+str(g)
            if arm == 'Fixed':
                prefix = 'G2'
            shards = a['BookendsRefresh'][g] if arm == 'Refresh' else a[prefix+'Keys']
            score = unit(q[subset])@unit(shards[bank].astype('f8').sum(1)).T
            eq(a[key+'Only'][g, subset], first(score)+start)
            groups[g] = score
        mixed = np.empty((768, 1024))
        for rot, dates in enumerate(a['age'][:, bank]):
            for g in range(6):
                mask = dates == g
                mixed[:, mask] = groups[g][:, mask]
            eq(a[key+'Slots'][rot, subset], first(mixed)+start)


def check_choices(a, r, cutoff, seen, key):
    loc, ref = a['loc'], costs(a['Recent'])
    for g in range(6):
        rot = (g-Q) % 6
        slots = a[key+'Slots'][rot, Q]
        ages = a['age'][rot[:, None], slots]
        ptr = a['records'][1+ages, slots]
        prices = costs(lookup(a, 'Observed', ptr, seen)).sum(2)
        order = np.argsort(prices, kind='stable')
        rank = order[:, 0]
        margin = prices[Q, order[:, 1]]-prices[Q, rank]
        winner = slots[Q, rank]
        high = margin > cutoff
        eq(winner, a[key+'Slot'][rot, Q])
        near(margin, a[key+'Gap'][rot, Q])
        eq(high, a[key+'Keep'][rot, Q])
        ids = ptr[Q, rank]
        price = costs(lookup(a, 'Future', ids, seen))
        w = np.where(high, .75, .0625)
        gain = np.log2(1-w+w*np.exp2((ref-price).sum(1)))/32
        near(gain, a[key+'Gain'][g])
        row = r['rows'][key][g]
        harm(row, gain)
        eq(row['wins'], np.bincount(ages[Q, rank], minlength=6))
        hit = (slots == loc[:, None]).any(1)
        chosen = winner == loc
        exact = chosen & (a['vocab'][ids] == a['text'][:, :64]).all(1)
        eq(hit, a[key+'Offer'][g])
        assert row['offered'] == hit.sum() and row['selected'] == chosen.sum()
        assert row['exact'] == exact.sum() and row['accepted'] == high.sum()
        assert row['wrong_high'] == (high & ~chosen).sum() and row['positions'] == 950*N
        offset = loc//1024*1024+(loc+1) % 1024
        assert row['shifted'] == (slots == offset[:, None]).sum()
        assert row['same'] == (a[key+'Only'][g] == loc[:, None]).sum()


def audit_intervals(a, r):
    tests = {}
    for name in ('ChainOrth', 'ChainRidge'):
        coverage = a['Present'+name+'Offer'].astype(int)
        gains = a['Present'+name+'Gain']
        tests[name+'Old'] = gains[0]
        tests[name+'Half'] = coverage[0]-.5*a['PresentSavedOffer'][0]-.5*a['PresentRefreshOffer'][0]
        tests[name+'Shift'] = coverage[0]-a['PresentShiftOffer'][0]
        tests[name+'Wrong'] = coverage[0]-a['PresentWrong'+name[5:]+'Offer'][0]
        for g in range(6):
            k = name+'G'+str(g)
            tests[k+'Coverage'] = coverage[g]-.8*a['PresentRefreshOffer'][g]
            tests[k+'Gain'] = gains[g]-.8*a['PresentRefreshGain'][g]
            tests[k+'Absent'] = a['Missing'+name+'Gain'][g]
    assert r['seed'] == 4741 and set(tests) == set(r['intervals'])
    generator = np.random.default_rng(4741)
    x = np.column_stack(list(tests.values()))
    means = []
    for _ in range(200):
        draws = generator.integers(768, size=(25, 2, 768), dtype='i4')
        means.append((x[draws[:, 0]].sum(1)+x[768+draws[:, 1]].sum(1))/N)
    bounds = np.quantile(np.vstack(means), [.025, .975], axis=0)
    for j, name in enumerate(tests):
        near(x[:, j].mean(), r['intervals'][name]['mean'])
        near(bounds[:, j], r['intervals'][name]['bounds'])
    outcome = {name+test: 'success' for name in ('ChainOrth', 'ChainRidge') for test in ('Repair', 'Balance')}
    for values, status in [(bounds[0], 'inconclusive'), (x.mean(0), 'negative')]:
        for name, v in zip(tests, values, strict=True):
            prefix = 'ChainOrth' if name.startswith('ChainOrth') else 'ChainRidge'
            if name.endswith(('Coverage', 'Gain', 'Absent')):
                if v < (-.005 if name.endswith('Absent') else 0.):
                    outcome[prefix+'Balance'] = status
            elif v < 0 or (v == 0 and not name.endswith('Half')):
                outcome[prefix+'Repair'] = status
    assert outcome == r['decision']


def main(out, root):
    r, s = load(out/'verified.json'), load(out/'setup.json')
    assert r == load(out/'scores.json') and digest(out/'setup.json') == r['setup']
    assert digest(out/'records.npz') == r['raw']
    with np.load(out/'records.npz') as z:
        a = {k: z[k] for k in z.files}
    ref = root/'exp_00457/001_reindex'
    assert digest(ref/'verified.json') == s['f457']
    assert digest(ref/'records.npz') == load(ref/'verified.json')['raw']
    with np.load(ref/'records.npz') as z:
        for k in set(a) & set(z):
            if k not in ('ObservedCode', 'ObservedPrice', 'FutureCode', 'FuturePrice'):
                eq(a[k], z[k])
        eq(a['miss'], ~(a['loc'][:, None] == z['PresentLexical']).any(1))
    corpus = root/'exp_00257/001_corpus'
    train = np.memmap(corpus/'train.bin', mode='r', dtype='<u2')
    eq(train[:16384*16], a['fragments'].ravel())
    fit = {tuple(x) for x in a['fragments'][0]}
    eq(a['unseen'], [tuple(t[64:80]) not in fit and tuple(t[80:96]) not in fit for t in a['text']])
    audit_maps(a, r)
    print('Verified transforms, held-out matches and composition')
    visited = {}
    for phase, count in [('Observed', 20*6*N*8), ('Future', 20*6*N)]:
        codes = a[phase+'Code']
        assert (np.diff(codes) > 0).all()
        visited[phase] = np.zeros(len(codes), bool)
        assert r['work'][phase.lower()] == dict(logical=count, priced=len(codes))
    for arm in REFERENCES+LIVE:
        for scope in ('Present', 'Missing'):
            rebuild(a, arm, scope)
            check_choices(a, r, s['cutoff'], visited, scope+arm)
        for group in ('unseen', 'miss'):
            row = r['sensitivity'][arm][group]
            mask = a[group]
            assert row['count'] == mask.sum()
            eq(a['Present'+arm+'Offer'][:, mask].sum(1), row['offered'])
            near(a['Present'+arm+'Gain'][:, mask].mean(1), row['saved'])
    assert all(x.all() for x in visited.values())
    audit_intervals(a, r)
    print('Verified all rankings, readouts, subgroups, intervals and decisions')


if __name__ == '__main__':
    assert __debug__
    main(*map(Path, sys.argv[1:]))
