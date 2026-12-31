"""F469. Separate two-child practice from zero-shot four-leaf reuse."""
import numpy as np

from chain_score import paired,decision
from courier_score import both
from listener_score import bootstrap

TREES = ('Tree','Fixed','Latest','Broken')
ARMS = (*TREES,'Direct')
TESTED = ('Tree','Fixed','Direct')
PRIMARY = dict(raw=.02,original=.01,latest=.01,broken=.01,displaced=.01,old_latest=.10,old_swap=.10)
TRANSFER = dict(previous=.01,displaced=.01,old_previous=.10,old_swap=.10)


def groups(rows,letters,freq,k):
    assert rows.shape[1]==214 and k in ('2','4')
    width = 48 if k=='2' else 96
    older = rows[:,192-2*width:192-width]
    newer = rows[:,192-width:206]
    target = rows[:,206:]
    has = lambda a:(target[:,:,None]==a[:,None,:]).any(2)
    donor = np.roll(older,len(older)//2,axis=0)
    repeat = np.tril(target[:,:,None]==target[:,None,:],-1).any(2)
    eligible = ~has(donor)&~has(newer)&~repeat
    return dict(old=eligible&has(older)&letters[target]&(freq[target]<=400000),
                new=eligible&~has(older))


def qualify(x,masks):
    out = {}
    for depth,short,long,margin in [('2','Raw62','Raw110',.02),('4','Raw110','Raw206',.005)]:
        old = masks[depth]['old']
        delta = x[short]-x[long]
        estimates = dict(full=paired(delta),old=paired(delta,old),
                         swap=paired(x['RawSwap'+depth]-x[long],old))
        result = bootstrap(estimates,4693)
        assert old.sum()>=200 and decision(result,dict(full=margin,old=.2,swap=.2))=='success',result
        out[depth] = dict(stats=result,old=int(old.sum()),new=int(masks[depth]['new'].sum()))
    return out


def penalty(effect):
    if effect['mean']<-.02:
        return 'negative'
    return 'success' if effect['ci95'][0]>-.02 else 'inconclusive'


def assess(x,masks):
    summary = {k:dict(bits=float(cost.mean()),first=float(cost[:,0].mean()),
                      **{part+d:float(cost[v].mean()) for d,m in masks.items()
                         for part,v in m.items()}) for k,cost in x.items()}
    tests = {}
    for d in ('2','4'):
        old,new = masks[d]['old'],masks[d]['new']
        for arm in (ARMS if d=='2' else TREES):
            k = arm+d
            baseline = 'Latest2' if d=='2' else arm+'2'
            sources = dict(raw='Raw16',original='Original',latest='Latest2',
                           broken='Broken2',displaced=k+'Swap',previous=baseline,
                           direct='Direct2',huffman='Huffman',reverse=k+'Reverse')
            if arm=='Direct':
                del sources['reverse']
            for label,ref in sources.items():
                tests[k,label] = paired(x[ref]-x[k])
            tests[k,'old_latest'] = paired(x['Latest2']-x[k],old)
            tests[k,'old_swap'] = paired(x[k+'Swap']-x[k],old)
            tests[k,'old_previous'] = paired(x[baseline]-x[k],old)
            tests[k,'new'] = paired(x[baseline]-x[k],new)
            if d=='2' and arm in TREES:
                tests[k,'single'] = paired(x['Original']-x[arm+'1'])
    effects = {}
    for (k,tag),v in bootstrap(tests,4694).items():
        effects.setdefault(k,{})[tag] = v
    return dict(summary=summary,effects=effects,
                two={k:decision(effects[k+'2'],PRIMARY) for k in TESTED},
                four={k:decision(effects[k+'4'],TRANSFER) for k in TREES},
                direct=penalty(effects['Tree2']['direct']))


def combine(reports):
    a,b = reports['base'],reports['other']
    def compare(d):
        return {k:both(v,b[d][k]) for k,v in a[d].items()}
    two,four = compare('two'),compare('four')
    return dict(decision=two['Tree'],two=two,four=four,direct=both(a['direct'],b['direct']))


def checks():
    r = {k:dict(mean=v,ci95=[.001,.20]) for k,v in PRIMARY.items()}
    assert decision(r,PRIMARY)=='success'
    r['displaced']['ci95'][0] = 0.
    assert decision(r,PRIMARY)=='inconclusive'
    r['old_swap']['mean'] = .09
    assert decision(r,PRIMARY)=='negative'
    assert penalty(dict(mean=0.,ci95=[-.02,.02]))=='inconclusive'
