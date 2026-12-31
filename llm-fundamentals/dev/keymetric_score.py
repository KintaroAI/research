"""F482. Route by visible likelihood. Keep ages attached to the right deployment."""
import numpy as np

from reindex_panel import N, H, SCOPES, wrong
from indirect_probe import bits
from backoff_probe import read
from reindex_score import deltas
import keymetric_rank as rank
import reindex_read as cache

eq = np.testing.assert_array_equal


def catalogue(a):
    # Extend F474's vocabulary only where the G0 decoder supplies a novel string.
    old = {row.tobytes(): i for i, row in enumerate(a['vocab'])}
    extra, ids = [], []
    for row in a['G0Read']:
        key = row.tobytes()
        if key not in old:
            old[key] = len(old)
            extra.append(row)
        ids.append(old[key])
    if extra:
        a['vocab'] = np.vstack((a['vocab'], extra))
    assert len(a['vocab']) == len(old) < cache.STRIDE
    a['Extra'] = np.asarray(ids, dtype='<u2')
    eq(a['vocab'][a['Extra']], a['G0Read'])
    eq(a['vocab'][a['records'][0]], a['source'])


def codes(a, key, slots):
    shape = (1, N)+(1,)*(slots.ndim-2)
    question = np.arange(N).reshape(shape)
    date = np.arange(len(slots)).reshape((len(slots),)+(1,)*(slots.ndim-1))
    if key.startswith('Mixed'):
        date = a['age'][(date-question) % H, slots]
    else:
        date = np.broadcast_to(date, slots.shape)
    if key.endswith('Literal'):
        ids = a['records'][0, slots]
    elif key.endswith('Unchanged'):
        ids = a['Extra'][slots]
    else:
        ids = a['records'][1+date, slots]
    return ids+cache.STRIDE*question, date


def measure(a, prices, threshold, reference=False):
    names = rank.REFERENCE if reference else rank.ALL
    options = [kind+scope+name for kind in (('Mixed',) if reference else ('Mixed', 'Single'))
               for scope in SCOPES for name in names]
    if not reference:
        for scope in SCOPES:
            for name in rank.SPECIAL:
                key = 'Single'+scope+name
                a[key+'List'] = a['Single'+scope+'NativeRawList'][:1]
                options.append(key)
    labels = [codes(a, k, a[k+'List'])[0] for k in options]
    obs = cache.cache(a, prices, 'Observed', labels)
    readers = []
    for k, cost in zip(options, labels, strict=True):
        seen = cache.find(a['ObservedCode'], a['ObservedPrice'], cost)
        chosen, gap = cache.choose(a[k+'List'], seen)
        a[k+'Slot'], a[k+'Gap'], a[k+'Keep'] = chosen, gap, gap > threshold
        readers.append(codes(a, k, chosen))
    nxt = cache.cache(a, prices, 'Future', [row[0] for row in readers], a['text'][:, 96:])
    trials = H*len(names)*len(SCOPES) if reference else (H*len(names)*2+len(rank.SPECIAL))*len(SCOPES)
    assert obs['logical'] == 8*nxt['logical'] == 8*N*trials
    recent, loc = bits(a['Recent']), a['loc']
    rows = {}
    for key, (ids, dates) in zip(options, readers, strict=True):
        depth = len(ids)
        prior = a[key+'Keep']
        mem = cache.continuation(a, ids)
        pred, _, work = read(np.tile(recent, (depth, 1)), mem.reshape(-1, 32), prior.ravel(), 'Soft')
        assert (work == 950).all()
        gain = a[key+'Gain'] = (recent-pred.reshape(depth, N, 32)).mean(2)
        slots = a[key+'List']
        offered = a[key+'Offer'] = (slots == loc[:, None]).any(-1)
        displaced = (slots == wrong(loc)[:, None]).any(-1)
        chosen = a[key+'Slot'] == loc
        exact = chosen & (a['vocab'][ids % cache.STRIDE] == a['source'][loc]).all(-1)
        assert (chosen <= offered).all()
        rows[key] = [dict(**deltas(gain[g]), chosen=int(chosen[g].sum()),
                          offered=int(offered[g].sum()), shifted=int(displaced[g].sum()),
                          exact=int(exact[g].sum()), wins=np.bincount(dates[g], minlength=H).tolist(),
                          high=int(prior[g].sum()), wrong_high=int((prior[g] & ~chosen[g]).sum()))
                     for g in range(depth)]
    return rows, dict(observed=obs, future=nxt, positions=trials*N*950)
