"""F360. Evaluate each active story under both support conditions."""
import numpy as np

import storybank_index as index
import storybank_probe as previous

METHODS = ('Grouped', 'Rare', 'Mixed')
REQUIRED = ('coverage', 'saved', 'over_grouped', 'harm')
eq = np.testing.assert_array_equal


def visibility(plan):
    labels = []
    n = plan['query'].shape[1]
    assert len(plan['bank']) == len(plan['query']) == 2
    for bank,q in zip(plan['bank'],plan['query'],strict=True):
        eq(np.sort(q), np.arange(n))
        assert len(set(bank)) == len(bank) and bank.min() >= 0
        lookup = np.full(n+len(bank), -1, dtype='i4')
        lookup[bank] = np.arange(len(bank))
        labels.append(lookup[q])
    y = np.concatenate(labels)
    q = plan['query'].ravel()
    present, missing = [np.flatnonzero(x) for x in (y >= 0, y < 0)]
    for ix in present, missing:
        eq(np.sort(q[ix]),np.arange(n))
    return y, present[np.argsort(q[present])], missing[np.argsort(q[missing])]


def interval(delta):
    assert delta.shape == (1536,) and np.isfinite(delta).all()
    rng = np.random.default_rng(3606)
    resampled = np.empty(5000)
    for start in range(0,len(resampled),100):
        draw = rng.integers(len(delta),size=(100,len(delta)))
        resampled[start:start+100] = delta[draw].mean(1)
    return dict(estimate=float(delta.mean()), ci95=np.quantile(resampled,[.025,.975]).tolist())


def decision(stats):
    c,s,g,h = [stats[k] for k in REQUIRED]
    if c['estimate'] <= 0 or s['estimate'] < .005 or g['estimate'] <= 0 or h['estimate'] >= .005:
        return 'negative'
    if any(x['ci95'][0] <= 0 for x in (c,s,g)) or h['ci95'][1] >= .005:
        return 'inconclusive'
    return 'success'


def checks():
    positive = {k:dict(estimate=v, ci95=[v,v]) for k,v in zip(REQUIRED,(.02,.005,.003,0.),strict=True)}
    assert decision(positive) == 'success'
    for k in REQUIRED:
        bad = dict(positive)
        bad[k] = dict(estimate=.005 if k == 'harm' else 0.)
        assert decision(bad) == 'negative'
        bad[k] = dict(positive[k],ci95=[0.,.005])
        assert decision(bad) == 'inconclusive'
    return 8


def describe(data):
    return {k:(int(v.sum()) if v.dtype == bool else float(v.mean())) for k,v in data.items()}


def evaluate(n, plan, selections, costs, refs, trace):
    y, yes, no = visibility(plan)
    suffix = refs['suffix'].mean(1)
    query = plan['query'].ravel()
    methods, table = {}, {}
    for tag in METHODS:
        choices = selections[tag]
        x = previous.outcomes(y, choices['final'].reshape(-1,4), choices,
                              costs[tag]['first'], costs[tag]['priced'], refs['suffix'][query])
        eq(x['Guard'],costs[tag]['guard'].mean(-1))
        assert not x['found'][no].any() and not x['correct'][no].any()
        methods[tag] = {state:describe({k:v[j] for k,v in x.items()})
                        for state,j in [('present',yes),('absent',no)]}
        table[tag] = x
    a,b,c = [table[k] for k in METHODS]
    vectors = dict(coverage=c['found'][yes].astype('f8')-a['found'][yes],
                   saved=suffix-c['Guard'][yes], over_grouped=a['Guard'][yes]-c['Guard'][yes],
                   harm=c['Guard'][no]-suffix, over_rare=b['Guard'][yes]-c['Guard'][yes],
                   grouped_saved=suffix-a['Guard'][yes], rare_saved=suffix-b['Guard'][yes],
                   grouped_harm=a['Guard'][no]-suffix, rare_harm=b['Guard'][no]-suffix)
    effects = {k:interval(v) for k,v in vectors.items()}
    used = trace['used'].reshape(-1,5)
    work = dict(internal=index.tree.cost(n,16)[0], leaves=48,
                info=trace['info'].tolist(), mean=used.mean(0).tolist(), high=used.max(0).tolist(),
                scored=float(used[:,3:].sum(1).mean()), peak=int(used[:,3:].sum(1).max()),
                fill=int((used[:,4] > 0).sum()))
    return dict(references={k:float(v.mean()) for k,v in refs.items()},
                effects=effects, methods=methods, work=work, decision=decision(effects))
