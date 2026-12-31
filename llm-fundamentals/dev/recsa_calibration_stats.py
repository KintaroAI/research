"""F542. Causal admission and paired inference over complete, isolated streams."""
import numpy as np

SCORES = ('After','Address','Cosine')
SELECTORS = ('Even','RareKeys')
BLOCK = 128
WINDOW = 64
COLD = 8
SPAN = {'overall':slice(0,128),'early':slice(0,32),'late':slice(96,128),'cold':slice(0,8)}


def route(values, fixed, anchor):
    """One bank, one selector. History holds raw scores even for declined queries."""
    assert values.shape == (len(values),3) and len(values)%BLOCK == 0
    assert np.isfinite(values).all() and np.isfinite([fixed,anchor]).all()
    rolling = np.empty_like(values)
    history = []
    for i,row in enumerate(values):
        if i % BLOCK == 0:
            history.clear()
        rolling[i] = fixed if len(history) < COLD else np.median(history,axis=0)
        history.append(row)
        if len(history) > WINDOW:
            del history[0]
    return dict(scores=values, past=rolling, Fixed=values>fixed,
                Anchor=values>anchor, Past=values>rolling)


def sample(n):
    assert n%(2*BLOCK) == 0
    streams = n//(2*BLOCK)
    rng = np.random.default_rng(5421)
    return np.hstack([rng.integers(start,start+streams,size=(5000,streams))
                      for start in (0,streams)])


def interval(values, draw):
    assert values.ndim == 1
    estimates = values[draw].mean(1)
    return [float(values.mean()),*np.percentile(estimates,[2.5,97.5]).tolist()]


def average(a):
    return a.mean((0,2))


def random_value(call, gain, present):
    """Expected balanced saving after reassigning permissions inside each cell."""
    expected = np.zeros(call.shape[1])
    for mask in (present,~present):
        n = mask.sum(2)
        m = (mask & call).sum(2)
        p = m/np.maximum(n,1)
        expected += (p*(gain*mask).sum(2)).sum(0)
    return expected/(2*call.shape[2])


def summarize(call, benefit, present, chosen, draw):
    assert np.all(present.sum(0) == 1)
    actual = call*benefit
    gain = average(actual)
    harm = (actual < 0) & ~present
    negative = np.where(harm,-32*actual,0.)
    matched = random_value(call,benefit,present)
    series = dict(present=2*average(actual*present), missing=2*average(actual*~present),
                  balanced=gain, over_random=gain-matched, rate=average(call), harm=2*average(harm))
    table = {k:interval(a,draw) for k,a in series.items()}
    calls = int(call.sum())
    table.update(calls=calls,trials=call.size,positions=127*call.size+985*calls,
                 chosen=int((call & chosen).sum()), missing_calls=int((call & ~present).sum()),
                 random=float(matched.mean()),harmed=int(harm.sum()),lost=float(negative.sum()),
                 worst=float(negative.max()))
    return table, series


def masks(paths):
    n = paths[0]['scores'].shape[0]
    yield 'Recent',np.zeros((2,n),bool)
    yield 'Always',np.ones((2,n),bool)
    for policy in ('Fixed','Anchor','Past'):
        for j,name in enumerate(SCORES):
            yield policy+name,np.stack([path[policy][:,j] for path in paths])


def panel(paths, benefit, present, chosen, draw):
    info,primary = {},{}
    for span,span_slice in SPAN.items():
        def segment(x):
            return x.reshape(2,-1,BLOCK)[:,:,span_slice]
        results = info[span] = {}
        x,y,z = map(segment,(benefit,present,chosen))
        series = {}
        for name,call in masks(paths):
            table,values = summarize(segment(call),x,y,z,draw)
            results[name] = table
            series[name] = values
        if span == 'overall':
            a,base = series['PastAfter'],series['Always']
            primary = dict(present75=a['present']-.75*base['present'],
                           balanced70=a['balanced']-.70*base['balanced'],
                           prevented=base['harm']-a['harm'],
                           recovery=series['FixedAfter']['rate']-a['rate'],
                           fixed=series['FixedAfter']['rate'],
                           vs_address=a['balanced']-series['PastAddress']['balanced'],
                           vs_cosine=a['balanced']-series['PastCosine']['balanced'],
                           vs_anchor=a['balanced']-series['AnchorAfter']['balanced'])
    return info,primary


def grade(points, clear):
    return 'negative' if not points else 'success' if clear else 'inconclusive'


def decision(results, effects):
    row = results['overall']
    a, y = row['PastAfter'],row['Always']
    rates = [a['rate'][0], results['late']['PastAfter']['rate'][0]]
    budget = grade(all(.45 <= v <= .55 for v in rates),True)
    quality = grade(
        min(y['present'][0],y['balanced'][0]) > 0 and
        a['present'][0] >= .85*y['present'][0] and a['balanced'][0] >= .8*y['balanced'][0]
        and a['over_random'][0] > 0,
        min(effects['present75'][1],effects['balanced70'][1],a['over_random'][1]) > 0)
    protect = grade(y['harmed'] > 0 and 2*a['harmed'] <= y['harmed'] and a['missing'][0] > -.005,
                    effects['prevented'][1] > 0 and a['missing'][1] > -.005)
    parts = budget,quality,protect
    return dict(budget=budget,quality=quality,protect=protect,
                decision=grade('negative' not in parts, 'inconclusive' not in parts),
                shift=grade(effects['shift'][0] >= .2, effects['shift'][1] > 0))


def evaluate(packet, order, paths, reads):
    present = np.stack([np.isin(order,bank) for bank in packet['bank']])
    draw = sample(len(order))
    result, series = {},{}
    baseline = reads[0,'Even']['read'][:,0]
    for selector in SELECTORS:
        gain,chosen = [],[]
        for b in (0,1):
            a = reads[b,selector]
            np.testing.assert_array_equal(baseline,a['read'][:,0])
            gain.append((baseline-a['cost']).mean(1))
            which = a['w'][:,1:].argmax(1)
            loc = paths[b,selector]['ids'][np.arange(len(order)),which]
            chosen.append(packet['bank'][b,loc] == order)
        pair = [paths[b,selector] for b in (0,1)]
        result[selector],series[selector] = panel(pair,np.stack(gain),present,np.stack(chosen),draw)
    terms = series['RareKeys']
    terms['shift'] = terms['fixed']-series['Even']['fixed']
    effects = {k:interval(values,draw) for k,values in terms.items()}
    return dict(results=result, baseline=float(baseline.mean()),effects=effects,
                **decision(result['RareKeys'],effects))
