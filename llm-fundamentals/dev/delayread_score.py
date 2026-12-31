"""F486. Hold the bank fixed, then reveal one of three later observations."""
import numpy as np

from indirect_probe import bits
from reindex_panel import wrong
from reindex_score import deltas
from delayread_data import N, Q, B, M, GAPS, windows
import tagtest_score as ranking
import reindex_read as cache
import silence_rule as policy

SEARCH = ('Present', 'Missing', 'Inject')
DIRECT = ('Direct', 'Displaced', 'Literal')
POLICIES = ('Soft', 'Selective')
eq = np.testing.assert_array_equal


def inject(slots, correct):
    shows = slots == correct[:, None]
    assert (shows.sum(1) <= 1).all() and slots.shape[1] == 8
    result = slots.copy()
    add = ~shows.any(1)
    result[add, -1] = correct[add]
    eq(result[~add], slots[~add])
    assert ((result == correct[:, None]).sum(1) == 1).all()
    return result


def prepare(a):
    a['Rare8Tags'] = ranking.tags.addresses(a['source'], a['letters'], a['df'], True)['Rare8']
    merged = np.vstack((a['archive'], a['source']))
    vocab, labels = np.unique(merged, axis=0, return_inverse=True)
    a['vocab'], a['labels'] = vocab, labels.reshape(2, M).astype('<u2')
    eq(vocab[a['labels']].reshape(-1, 64), merged)


def query(a, g):
    b = {k: a[k] for k in ('letters', 'df', 'Rare8Tags', 'vocab')}
    b['text'] = windows(a['window'], g)
    eq(b['text'][:, :64], a['source'][a['loc']])
    for scope in ('Present', 'Missing'):
        ranking.rank(b, 'Rare8', scope)
        b[scope+'List'] = b.pop(scope+'Rare8List')
    b['InjectList'] = inject(b['PresentList'], a['loc'])
    return {k: v for k, v in b.items() if k not in a or k == 'vocab'}


def direct(a, b, price):
    x, loc = b['text'], a['loc']
    seen, future = x[:, 64:96], x[:, 96:]
    b['Recent'] = price(seen, future)
    for condition, records in [('Direct', a['archive'][loc]), ('Displaced', a['archive'][wrong(loc)]),
                               ('Literal', a['source'][loc])]:
        b[condition] = price(np.hstack((records, seen)), future)


def qualify(a, price):
    loc = a['loc']
    ok = (a['archive'] == a['source']).all(1)
    report = []
    for g in GAPS:
        b = query(a, g)
        # No outcome is scored on either gapped panel before admission.
        assert (b['InjectList'] == loc[:, None]).any(1).all()
        eq(b['MissingList']//B, np.broadcast_to((loc//B ^ 1)[:, None], (N, 8)))
        assert (wrong(loc)//B == loc//B).all() and (wrong(loc) != loc).all()
        if g:
            continue
        direct(a, b, price)
        for k, v in b.items():
            if k != 'vocab':
                a['Ref'+k] = v
        for j in range(4):
            group = np.flatnonzero(loc//B == j)
            targets = loc[group]
            full = int(ok[j*B:(j+1)*B].sum())
            valid = ok[targets]
            ages = [int(valid[d::6].sum()) for d in range(6)]
            slots = b['PresentList'][group]
            hit = int((slots == targets[:, None]).sum())
            shift = int((slots == wrong(targets)[:, None]).sum())
            recent, before, damaged = [float(bits(b[k][group]).mean())
                                       for k in ('Recent', 'Direct', 'Displaced')]
            report.append(dict(full=full, eligible=int(valid.sum()), dates=ages, offered=hit, shifted=shift,
                               recent=recent, direct=before, displaced=damaged))
            print('Setup bank', j, report[-1], flush=True)
            assert len(targets) == Q and full >= .85*B and valid.sum() >= .85*Q and min(ages) >= .80*128
            assert hit > .40*Q and shift < .05*Q and recent-before >= .10 and damaged-before >= .20
    return report


def describe(gain, positions):
    assert gain.shape == (N,)
    return dict(**deltas(gain), positions=int(positions), per_bank=gain.reshape(4, Q).mean(1).tolist())


def assess(a, b, price, cuts):
    loc = a['loc']
    labels = {}
    for k in SEARCH:
        idx = a['labels'][0, b[k+'List']]
        labels[k] = np.arange(N)[:, None]*cache.STRIDE+idx
    before = cache.cache(b, price, 'Observed', list(labels.values()))
    routes, winners = {}, {}
    for k, key in labels.items():
        seen = cache.find(b['ObservedCode'], b['ObservedPrice'], key)
        slots = b[k+'List']
        who, gap = cache.choose(slots, seen)
        b[k+'Slot'], b[k+'Gap'] = who, gap
        hit = b[k+'Offer'] = (slots == loc[:, None]).any(1)
        chosen = b[k+'Choose'] = who == loc
        assert (chosen <= hit).all()
        exact = chosen & (a['archive'][who] == a['source'][loc]).all(1)
        winners[k] = np.arange(N)*cache.STRIDE+a['labels'][0, who]
        routes[k] = dict(offered=int(hit.sum()), shifted=int((slots == wrong(loc)[:, None]).sum()),
                         chosen=int(chosen.sum()), exact=int(exact.sum()),
                         conditional=float(chosen[hit].mean()) if hit.any() else None)
    after = cache.cache(b, price, 'Future', list(winners.values()), b['text'][:, 96:])
    assert before['logical'] == after['logical']*8 == N*len(SEARCH)*8
    recent = bits(b['Recent'])
    rows = {}
    for k, idx in winners.items():
        prices = cache.continuation(b, idx)
        right = b[k+'Choose']
        eq(prices[right], bits(b['Direct'])[right])
        for mode in POLICIES:
            key = k+mode
            prior = policy.assignment(mode, b[k+'Gap'], *cuts)
            result = policy.read(recent, prices, prior)
            high = b[key+'High'] = result['High']
            gain = b[key+'Gain'] = result['Gain']
            assert (-32*gain).max() <= 2+1e-10 and (gain[prior == 0] == 0).all()
            rows[key] = dict(**describe(gain, result['Positions'].sum()), high=int(high.sum()),
                             wrong=int((high & ~right).sum()), hurt_high=int((high & (-32*gain > 1e-10)).sum()))
    for name in DIRECT:
        found = bits(b[name])
        raw = b[name+'Gain'] = (recent-found).mean(1)
        rows[name] = describe(raw, 127*N)
        if name != 'Literal':
            value = b[name+'BlendGain'] = policy.read(recent, found, np.full(N, .75))['Gain']
            assert (-32*value).max() <= 2+1e-10
            rows[name+'Blend'] = describe(value, 190*N)
    return dict(recent=float(recent.mean()), routes=routes, rows=rows, observed=before, future=after)
