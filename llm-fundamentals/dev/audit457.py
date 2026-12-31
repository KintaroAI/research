"""F457 CPU self-review. Rebuild rankings and choices and use the sequence likelihood formula."""
from pathlib import Path
import sys

import numpy as np

from audit257 import digest, load
from audit430 import unit, first, lexical
from audit436 import near, costs

ARMS = ['Bookends', 'Rotate', 'First', 'Latest']
METHODS = ['Saved', 'Refresh', 'Fixed', 'Lexical', 'Literal', 'Current']
N, H, B, M = 1536, 6, 1024, 2048
eq = np.testing.assert_array_equal
Q = np.arange(N)


def inputs(a, s, root):
    old = root/'exp_00437/001_backtest'
    previous = load(old/'verified.json')
    assert digest(old/'verified.json') == s['f437'] and digest(old/'records.npz') == previous['raw']
    life = root/'exp_00442/001_lifespan'
    assert digest(life/'verified.json') == s['f442']
    with np.load(old/'records.npz') as z:
        for k in ('loc', 'starts', 'source', 'text', 'letters', 'Recent'):
            eq(a[k], z[k])
        eq(a['G0Wire'][::2], z['wire'][::2])
        eq(a['G1Wire'][1::2], z['wire'][1::2])
        eq(a['G2Query'], z['query'])
    eq(a['source'][a['loc']], a['text'][:, :64])
    eq(a['loc']//B, Q//768)
    expected = np.empty(M, int)
    expected[a['loc']] = Q % H
    for bank in (0, 1):
        other = sorted(set(range(bank*B, bank*B+B))-set(a['loc']))
        assert len(other) == 256
        expected[other] = np.arange(256) % H
    for i in range(H):
        eq(a['age'][i], expected)
        expected = (expected+1) % H
    assert a['records'].shape == (25, M)
    eq(a['vocab'][a['records'][0]], a['source'])
    for i, arm in enumerate(ARMS):
        eq(a['vocab'][a['records'][1+i*H:1+(i+1)*H]], a[arm+'Read'])
        for d in range(H):
            ok = np.all(a[arm+'Read'][d] == a['source'], axis=1)
            eq(a[arm+'Refresh'][d, ok], a[arm+'G5Keys'][ok])
        eq(a[arm+'Read'][-1], a[arm+'CurrentRead'])
    assert len(np.unique(a['vocab'], axis=0)) == len(a['vocab'])
    f430 = load(root/'exp_00430/001_trust/verified.json')['cutoffs']
    for name in ('Learned', 'Lexical'):
        assert s['cuts'][name] == f430[name]['bits']
    # Check the physical postings against the distinct ID sets in the original records.
    used = 0
    for bank in range(2):
        ptr, ids = a['ptr'+str(bank)], a['ids'+str(bank)]
        used += ptr.nbytes+ids.nbytes
        expected = [[] for _ in range(10000)]
        for j, x in enumerate(a['source'][bank*B:bank*B+B]):
            for token in set(x):
                if a['letters'][token]:
                    expected[token].append(j)
        eq(ptr, np.cumsum([0]+list(map(len, expected))))
        eq(ids, [x for row in expected for x in row])
    assert used == s['posting_bytes']


def view(query, keys, missing):
    out = []
    for i in range(2):
        j = int(missing) ^ i
        x, y = query[i*768:i*768+768], keys[j*B:j*B+B]
        sim = x @ y.T
        out.append(first(sim)+j*B)
    return np.vstack(out)


def retrieval(a, s):
    for scope in ('Present', 'Missing'):
        missing = scope == 'Missing'
        refs = []
        for i in range(2):
            j = int(missing) ^ i
            observed = a['text'][i*768:i*768+768, 64:96]
            rows = a['source'][j*B:j*B+B]
            scores = lexical(observed, rows, a['letters'])[:768]
            refs.append(first(scores)+j*B)
            freq = np.diff(a['ptr'+str(j)].astype(int))
            touches = sum(freq[t] for row in observed for t in set(row))
            assert touches == s['posting_work'][scope][i]
        eq(a[scope+'Lexical'], np.vstack(refs))
        eq(a[scope+'Fixed'], view(unit(a['G2Query']), unit(a['G2Keys']), missing))
        for arm in ARMS:
            q = unit(a[arm+'G5Query'])
            eq(a[arm+scope+'Current'], view(q, unit(a[arm+'G5Keys']), missing))
            old = [a[('' if g < 3 else arm)+'G'+str(g)+'Keys'] for g in range(H)]
            for name, versions in [('Saved', old), ('Refresh', a[arm+'Refresh'])]:
                k = arm+scope+name
                vectors = [unit(x) for x in versions]
                keys = np.empty_like(vectors[0])
                for r in range(H):
                    for d in range(H):
                        use = a['age'][r] == d
                        keys[use] = vectors[d][use]
                    eq(a[k][r], view(q, keys, missing))
                    if not missing:
                        eq(a[k+'Only'][r], view(q, vectors[r], False))


def lookup(a, phase, record, touched):
    shape = (N,)+(1,)*(record.ndim-1)
    code = Q.reshape(shape)*65536+record
    keys = a[phase+'Code']
    i = np.searchsorted(keys, code)
    eq(keys[i], code)
    touched[phase][i] = True
    return a[phase+'Price'][i]


def harm(row, gain):
    near(row['gain'], gain.mean())
    near(row['gross'], np.maximum(-gain, 0).mean())
    near(row['worst'], -32*gain.min())
    assert row['hurt'] == np.count_nonzero(-32*gain > 1e-10)


def direct(a, r, touched, arm, base, recent):
    loc = a['loc']
    for k, chosen in [('Direct', loc), ('Wrong', loc//B*B+(loc+1) % B)]:
        for g in range(H):
            ptr = a['records'][base+g, chosen]
            value = costs(lookup(a, 'Future', ptr, touched))
            gain = (recent-value).mean(1)
            row = r['rows'][arm+k][g]
            hole = a[arm+'Read'][g] != a['source']
            missing = a[arm+'Read'][g, chosen] != a['text'][:, :64]
            assert row['archive'] == M-np.any(hole, axis=1).sum()
            assert row['exact'] == N-np.any(missing, axis=1).sum()
            assert row['positions'] == 127*N
            near(gain, a[arm+k+'Gain'][g])
            harm(row, gain)


def rebuild(a, s, r, touched, recent, arm, base, scope, name):
    k = arm+scope+name
    loc = a['loc']
    data = {field: np.empty((H, N), dtype='f8') for field in ('gain', 'offered', 'exact')}
    vocab = name in ('Literal', 'Lexical')
    limit = s['cuts']['Lexical' if vocab else 'Learned']
    for d in range(H):
        # Access each question by its nominal age. Missing uses the excluded address's age.
        rot = (d-Q) % H
        if name in ('Saved', 'Refresh'):
            slots = a[k][rot, Q]
        elif name == 'Current':
            slots = a[k]
        else:
            slots = a[scope+('Lexical' if vocab else 'Fixed')]
        eq(slots//B, np.broadcast_to(((Q//768) ^ int(scope == 'Missing'))[:, None], slots.shape))
        assert (np.diff(np.sort(slots.astype(int), axis=1), axis=1) > 0).all()
        age = a['age'][rot[:, None], slots] if name != 'Current' else np.full_like(slots, 5)
        layer = 0 if name == 'Literal' else base+age
        ptr = a['records'][layer, slots]
        prices = costs(lookup(a, 'Observed', ptr, touched)).sum(2)
        low = prices.argmin(1)
        winner = slots[Q, low]
        eq(winner, a[k+'Slot'][rot, Q])
        first_price = prices[Q, low]
        prices[Q, low] = np.inf
        gap = prices.min(1)-first_price
        near(gap, a[k+'Gap'][rot, Q])
        high = gap > limit
        eq(high, a[k+'Keep'][rot, Q])
        body = ptr[Q, low]
        c = costs(lookup(a, 'Future', body, touched))
        initial = np.where(high, .75, .0625)
        # Closed form for causal log loss across the 32 true outcomes.
        ratio = np.exp2((recent-c).sum(1))
        gain = np.log2((1-initial)+initial*ratio)/32
        near(gain, a[k+'Gain'][d])
        assert (-32*gain <= -np.log2(1-initial)+1e-10).all()
        row = r['rows'][k][d]
        harm(row, gain)
        chosen = loc == winner
        exact = chosen & np.all(a['vocab'][body] == a['text'][:, :64], axis=1)
        offered = (slots == loc[:, None]).any(1)
        assert row['offered'] == offered.sum() and row['selected'] == chosen.sum()
        assert row['exact'] == exact.sum() and row['accepted'] == high.sum()
        assert row['wrong_high'] == (high & ~chosen).sum() and row['positions'] == N*950
        alternative = loc//B*B+(loc+1) % B
        assert row['shifted'] == (slots == alternative[:, None]).sum()
        eq(row['wins'], np.bincount(age[Q, low], minlength=H))
        single = a[k+'Only'][d] if k+'Only' in a else slots
        assert row['same'] == (single == loc[:, None]).sum()
        data['gain'][d], data['offered'][d], data['exact'][d] = gain, offered, exact
    return data


def intervals(r, samples):
    ci = r['intervals']
    recovered = samples['PresentRefresh']['exact'][0]-samples['PresentSaved']['exact'][0]
    coverage = samples['PresentRefresh']['offered'][0]-samples['PresentCurrent']['offered'][0]
    literal = samples['PresentLiteral']['gain']
    eq(literal, np.repeat(literal[:1], H, axis=0))
    x = dict(recover=recovered, cover=coverage, literal=literal[0])
    for i in range(H):
        g = str(i)
        x['use'+g] = samples['PresentLexical']['gain'][i]
        x['missing'+g] = samples['MissingLexical']['gain'][i]
        x['retain'+g] = x['use'+g]-.90*literal[i]
        for name in ['Refresh', 'Fixed', 'Lexical', 'Saved']:
            x[name+'Gain'+g] = samples['Present'+name]['gain'][i]
            x[name+'Exact'+g] = samples['Present'+name]['exact'][i]
            if name in ('Fixed', 'Lexical'):
                x[name+'Extra'+g] = x[name+'Gain'+g]-x['RefreshGain'+g]
    assert set(x) == set(ci) and r['seed'] == 4571
    rng = np.random.default_rng(4571)
    data = np.array(list(x.values())).T.copy()
    means = []
    for _ in range(200):
        draw = rng.integers(768, size=(25, 2, 768), dtype='i4')
        means.append((data[draw[:, 0]].sum(1)+data[768+draw[:, 1]].sum(1))/N)
    bounds = np.quantile(np.vstack(means), [.025, .975], axis=0)
    lows = {}
    for j, name in enumerate(x):
        near(bounds[:, j], ci[name]['bounds'])
        near(x[name].mean(), ci[name]['mean'])
        lows[name] = bounds[0, j]
    search, use = 'success', 'success'
    if lows['recover'] <= 0 or lows['cover'] < -.02:
        search = 'inconclusive'
    if recovered.mean() < .10 or coverage.mean() < -.02:
        search = 'negative'
    for material, status in [(lows, 'inconclusive'), ({k: row.mean() for k, row in x.items()}, 'negative')]:
        for i in map(str, range(H)):
            if material['use'+i] <= 0 or material['missing'+i] < -.005 or material['retain'+i] < 0:
                use = status
    if literal[0].mean() <= .10:
        use = 'negative'
    assert r['decision'] == dict(search=search, use=use)


def audit(a, s, r):
    recent = costs(a['Recent'])
    near(recent.mean(), r['recent'])
    assert r['recent_positions'] == N*63
    retrieval(a, s)
    touched = {}
    for phase, count in [('Observed', 48*H*N*8), ('Future', 56*H*N)]:
        codes = a[phase+'Code']
        assert np.all(np.diff(codes) > 0)
        touched[phase] = np.zeros(len(codes), bool)
        assert r['work'][phase.lower()] == dict(logical=count, priced=len(codes))
    assert r['work']['recent'] == N
    samples = {}
    for i, arm in enumerate(ARMS):
        base = 1+i*H
        direct(a, r, touched, arm, base, recent)
        for scope in ('Present', 'Missing'):
            for method in METHODS:
                v = rebuild(a, s, r, touched, recent, arm, base, scope, method)
                if arm == 'Bookends':
                    samples[scope+method] = v
        print(arm, 'retrieval and readback verified')
    assert all(x.all() for x in touched.values())
    intervals(r, samples)


def main(out, root):
    r = load(out/'verified.json')
    assert r == load(out/'scores.json')
    assert digest(out/'setup.json') == r['setup'] and digest(out/'records.npz') == r['raw']
    s = load(out/'setup.json')
    assert all(row['value'] == 0 for row in s['observations'])
    with np.load(out/'records.npz') as z:
        a = {k: z[k] for k in z.files}
    inputs(a, s, root)
    audit(a, s, r)
    print('Verified frozen panel, assignments, all rankings, exact reads, prices, intervals and decisions.')


if __name__ == '__main__':
    assert __debug__
    main(*map(Path, sys.argv[1:]))
