"""F389. Join only finished wave outcomes by question and bootstrap paired stories."""
import numpy as np

import confirm_probe as previous
import streambank_plan as panel

eq = np.testing.assert_array_equal
TAGS = previous.ALL
PAIRS = [('Two','Four'),('Two','Rare2'),('Four','Rare4'),('Joint4','Four'),('Joint4','Initial4')]


def outcomes(meta,frame,trace,choices,reads,refs,rotation,wave):
    labels,yes,no = panel.visibility(frame,len(meta))
    q = frame['query'].ravel()[yes]
    eq(meta[q,0]+meta[q,2],np.full(len(q),wave))
    recent = refs['suffix']
    for x in refs.values():
        eq(x[yes],x[no])
        assert x.shape==(len(labels),32) and np.isfinite(x).all()
    s = frame['bank'].shape[1]
    rows = dict(id=q,gap=panel.gaps(meta,rotation)[q],delay=meta[q,2],age=s-1-labels[yes])
    rows.update({k:x[yes].mean(1) for k,x in refs.items()})
    count = {}
    i = np.arange(len(labels))
    for tag,k in TAGS.items():
        route = tag if tag in previous.MAIN else 'Four'
        candidate = trace['rare' if tag.startswith('Rare') else 'tree'].reshape(len(i),4)
        enter = choices[tag]['accepted']
        win = choices[tag]['rank']
        assert enter.dtype==bool and win.min()>=0 and win.max()<k
        hit = (candidate[:,:k]==labels[:,None]).any(1)
        right = candidate[i,win]==labels
        assert not hit[no].any() and not (right&~hit).any()
        forced = reads[route]['forced']
        predicted = np.where(enter[:,None],forced,recent)
        if tag in previous.MAIN:
            eq(predicted,reads[tag]['direct'])
        saved = (recent-predicted).mean(1)
        assert np.isfinite(saved).all()
        values = dict(covered=hit[yes],winner=right[yes],correct=(enter&right)[yes],
                      false=(enter&~right)[yes],missing=enter[no],saved=saved[yes],harm=-saved[no],
                      forced=(recent-forced).mean(1)[yes])
        rows.update({tag+'-'+key:x for key,x in values.items()})
        count[tag] = previous.prior.logical(k,len(i),int(enter.sum()))
    return rows,count


def table(batches,n):
    assert len(batches)==18
    keys = set(batches[0])
    assert all(set(x)==keys for x in batches)
    full = {k:np.concatenate([v[k] for v in batches]) for k in sorted(keys)}
    order = np.lexsort((full['id'],full['gap']))
    table = {k:v[order].reshape(3,n) for k,v in full.items()}
    eq(table['id'],np.tile(np.arange(n),(3,1)))
    eq(table['gap'],np.repeat(panel.GAPS,n).reshape(3,n))
    for tag in ('suffix','full','delay','age'):
        eq(table[tag][1:],np.tile(table[tag][0],(2,1)))
    return table


def primary(saved,harm):
    if saved['estimate']<.010 or harm['estimate']>=.005:
        return 'negative'
    if saved['ci95'][0]<=0 or harm['ci95'][1]>=.005:
        return 'inconclusive'
    return 'success'


def tests():
    s = dict(estimate=.010,ci95=[.001,.021])
    h = dict(estimate=.004,ci95=[.003,.00499])
    assert primary(s,h)=='success'
    assert primary(dict(s,estimate=.009999),h)=='negative'
    assert primary(s,dict(h,estimate=.005))=='negative'
    assert primary(dict(s,ci95=[0.,.011]),h)=='inconclusive'
    assert primary(s,dict(h,ci95=[.0,.005]))=='inconclusive'
    return 5


def draws(n):
    rng = np.random.default_rng(3893)
    return np.stack([np.bincount(rng.integers(n,size=n),minlength=n) for _ in range(5000)]).astype('f8')


def interval(x,weights):
    assert x.shape==(3840,) and np.isfinite(x).all()
    means = weights@x/len(x)
    return dict(estimate=float(x.mean()),ci95=np.quantile(means,[.025,.975]).tolist())


def methods(x):
    result = {}
    for k,n in TAGS.items():
        v = lambda name:x[k+'-'+name]
        row = {f:int(v(f).sum()) for f in ('covered','winner','correct','false','missing')}
        opened = row['correct']+row['false']+row['missing']
        row.update(positions=previous.prior.logical(n,2*len(x['age']),opened)['logical'],
            saved=float(v('saved').mean()),harm=float(v('harm').mean()),forced=float(v('forced').mean()))
        result[k] = row
    return result


def summarize(outcomes,costs,budgets):
    result,gates = {},[]
    weights = draws(3840)
    for j,g in enumerate(panel.GAPS):
        x = {k:v[j] for k,v in outcomes.items()}
        refs = {k:float(x[k].mean()) for k in ('full','located','suffix')}
        effects = {}
        for tag in TAGS:
            effects[tag] = {k:interval(x[tag+'-'+k],weights) for k in ['saved','harm']}
        effects['floor'] = interval(x['Two-saved']-.85*x['Four-saved'],weights)
        for a,b in PAIRS:
            effects[a+'-'+b] = {k:interval(x[a+'-'+k].astype('f8')-x[b+'-'+k],weights)
                                for k in ('covered','saved','harm')}
        gates.append(primary(**effects['Two']))
        result[str(g)] = dict(status=gates[-1],refs=refs,methods=methods(x),effects=effects,delay={
            str(d):methods({k:v[x['delay']==d] for k,v in x.items()}) for d in (0,2)})
    assert len(costs)==len(budgets)==18
    count = {}
    for tag in TAGS:
        count[tag] = {k:sum(c[tag][k] for c in costs) for k in costs[0][tag]}
        assert count[tag]['logical']==sum(v['methods'][tag]['positions'] for v in result.values())
    # Writes are unchanged across rotations. Never count these as three independent cases.
    age,delay = outcomes['age'][0],outcomes['delay'][0]
    stats = {str(d):dict(minimum=int(age[delay==d].min()),maximum=int(age[delay==d].max()),
                mean=float(age[delay==d].mean()),last2=int((age[delay==d]<2).sum()),
                last4=int((age[delay==d]<4).sum())) for d in (0,2)}
    decision = 'negative' if 'negative' in gates else ('inconclusive' if 'inconclusive' in gates else 'success')
    return dict(decision=decision,gaps=result,positions=count,budgets=budgets,age=stats)
