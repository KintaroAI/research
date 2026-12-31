"""F487. Separate evidence in four leaves, utility, zero-shot depth and shallow retention."""
import numpy as np
from functools import reduce

from chain_score import paired,decision
from courier_score import both
from listener_score import bootstrap

ARMS = ('Direct','Tree')
PRIMARY = dict(short=.01,frozen=.01,latest=.01,broken=.01,pair=.01,old_short=.1,
               old_latest=.1,old_pair=.1,first_swap=.1)
TRANSFER = dict(own=.01,pair=.01,old_own=.1,old_pair=.1,first_swap=.1)
RAW = dict(pair=.005,leaf=.005,old=.2,old_swap=.2,first=.2,first_swap=.2)


def groups(rows,letters,freq):
    target = rows[:,206:]
    def has(a):
        return (target[:,:,None]==a[:,None,:]).any(2)
    donor = np.roll(rows[:,:96],len(rows)//2,axis=0)
    prior = np.tril(target[:,:,None]==target[:,None,:],-1).any(2)
    eligible = ~prior&letters[target]&(freq[target]<=400000)
    return dict(old=eligible&has(rows[:,:96])&~has(rows[:,96:206])&~has(donor),
                first=eligible&has(rows[:,:48])&~has(rows[:,48:206])&~has(donor[:,:48]),
                new=~prior&~has(rows[:,:206])&~has(donor))


def qualify(x,tags):
    old,first = tags['old'],tags['first']
    assert old.sum()>=200 and first.sum()>=100
    pair = x['Raw110']-x['Raw206']
    leaf = x['Raw158']-x['Raw206']
    terms = dict(pair=paired(pair),leaf=paired(leaf),old=paired(pair,old),first=paired(leaf,first),
                 old_swap=paired(x['RawPairSwap']-x['Raw206'],old),
                 first_swap=paired(x['RawFirstSwap']-x['Raw206'],first))
    evidence = bootstrap(terms,4872)
    assert decision(evidence,RAW)=='success',evidence
    return dict(evidence=evidence,**{k:int(v.sum()) for k,v in tags.items()})


def within(stats,*keys):
    if any(stats[k]['mean']<=-.01 for k in keys):
        return 'negative'
    return 'success' if min(stats[k]['ci95'][0] for k in keys)>-.01 else 'inconclusive'


def assess(x,tags):
    costs = {k:dict(bits=float(v.mean()),immediate=float(v[:,0].mean()),
                    **{key:float(v[m].mean()) for key,m in tags.items()}) for k,v in x.items()}
    terms = {}
    for k in ('Frozen',*ARMS):
        ref = dict(own=k+'Short',pair=k+'PairSwap',first_swap=k+'FirstSwap',reverse=k+'Reverse',
                   full='Raw206',direct='Direct',short='Short',frozen='FrozenShort')
        if k!='Frozen':
            ref.update(latest=k+'Latest',broken=k+'Broken',zero='Frozen')
        for name,d in ref.items():
            change = x[d]-x[k]
            if name!='first_swap':
                terms[k,name] = paired(change)
            else:
                terms[k,'first_all'] = paired(change)
                terms[k,'first_swap'] = paired(change,tags['first'])
            for key,m in tags.items():
                if name=='first_swap' and key=='first':
                    continue
                terms[k,key+'_'+name] = paired(change,m)
        if k!='Frozen':
            for name,d in [('retained','FrozenShort'),('practiced','Short')]:
                terms[k,name] = paired(x[d]-x[k+'Short'])
    effects = {}
    for (k,label),stats in bootstrap(terms,4872).items():
        effects.setdefault(k,{})[label] = stats
    return dict(costs=costs,effects=effects,
                use={k:decision(effects[k],PRIMARY) for k in ARMS},
                transfer={k:decision(effects[k],TRANSFER) for k in ('Frozen','Tree')},
                retained={k:within(effects[k],'retained','practiced') for k in ARMS},
                closeness=within(effects['Tree'],'direct'))


def combine(reports):
    assert set(reports)=={'base','other','novel'}
    def aggregate(g):
        return {k:reduce(both,(r[g][k] for r in reports.values())) for k in reports['base'][g]}
    use = aggregate('use')
    close = reduce(both,(r['closeness'] for r in reports.values()))
    return dict(decision=use['Tree'],use=use,retained=aggregate('retained'),transfer=aggregate('transfer'),
                direct=close if use['Direct']=='success' else 'unqualified')


def checks():
    test = {k:dict(mean=v,ci95=[.001,.2]) for k,v in PRIMARY.items()}
    assert decision(test,PRIMARY)=='success'
    test['pair']['ci95'][0] = 0
    assert decision(test,PRIMARY)=='inconclusive'
    test['first_swap']['mean'] = .09
    assert decision(test,PRIMARY)=='negative'
    p = dict(cost=dict(mean=.01,ci95=[-.01,.05]))
    assert within(p,'cost')=='inconclusive'
    p['cost']['mean'] = -.01
    assert within(p,'cost')=='negative'
