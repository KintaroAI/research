"""F491. Separate practical retention, improvement and transfer to new shapes."""
from functools import reduce

import numpy as np

from chain_score import paired,decision
from courier_score import both
from edgelevel_score import PRIMARY
from edgemix_fit import RATIOS
from listener_score import bootstrap

BOTH = ('Left','Right')
GATE = dict(own=.005,short=.005,swap=.005,
            earlier_own=.10,earlier_short=.10,earlier_swap=.10)
TEMP = ('Frozen','Short','Tree',*(k+'Tree' for k in (*RATIOS,'Omit')))


def earlier(rows,letters,freq):
    target = rows[:,206:]
    b = rows[:,48:96]
    def uses(v):
        return (target[:,:,None]==v[:,None,:]).any(2)
    repeated = np.tril(target[:,:,None]==target[:,None,:],-1).any(2)
    return (uses(b)&~uses(rows[:,96:206])&~uses(np.roll(b,len(rows)//2,axis=0))&
            ~repeated&letters[target]&(freq[target]<=400000))


def qualify(x,eligible):
    assert eligible.sum()>=100
    gain = x['Raw110']-x['Raw158']
    results = bootstrap(dict(broad=paired(gain),repeat=paired(gain,eligible),
                             swapped=paired(x['RawBSwap']-x['Raw158'],eligible)),4872)
    assert decision(results,dict(broad=.005,repeat=.20,swapped=.20))=='success',results
    return dict(earlier=int(eligible.sum()),effects=results)


def penalty(e,limits):
    if any(e[k]['mean']<=-v for k,v in limits.items()):
        return 'negative'
    if any(e[k]['ci95'][0]<=-v for k,v in limits.items()):
        return 'inconclusive'
    return 'success'


def mixed(e):
    utility = decision(e,PRIMARY)
    hold = penalty(e,dict(retained=.01,practiced=.01))
    deep = penalty(e,dict(deep=.005,direct=.01))
    improve = all(e[k]['ci95'][0]>0 for k in ('shallow','omitted'))
    return dict(utility=utility,hold=hold,deep=deep,improve=improve,
                joint=both(utility,both(hold,deep)))


def assess(x,tags):
    costs = {k:dict(bits=float(v.mean()),initial=float(v[:,0].mean()),
                    **{j:float(v[mask].mean()) for j,mask in tags.items()}) for k,v in x.items()}
    terms = {}
    for name in RATIOS:
        arm = name+'Tree'
        refs = dict(short='Short',frozen='FrozenShort',latest=arm+'Latest',broken=arm+'Broken',
                    pair=arm+'PairSwap',direct='Direct',deep='Tree',omit='OmitTree',own=arm+'Short')
        for k,ref in refs.items():
            delta = x[ref]-x[arm]
            terms[name,k] = paired(delta)
            if k in ('short','latest','pair','deep','own'):
                terms[name,'old_'+k] = paired(delta,tags['old'])
                terms[name,'new_'+k] = paired(delta,tags['new'])
        terms[name,'first_swap'] = paired(x[arm+'FirstSwap']-x[arm],tags['first'])
        for k,ref in [('retained','FrozenShort'),('practiced','Short'),('shallow','TreeShort'),
                      ('omitted','OmitTreeShort')]:
            diff = x[ref]-x[arm+'Short']
            terms[name,k] = paired(diff)
            if k=='shallow':
                terms[name,'old_shallow'] = paired(diff,tags['old'])
                terms[name,'new_shallow'] = paired(diff,tags['new'])
    for model in TEMP:
        own = 'Short' if model=='Short' else model+'Short'
        for side in BOTH:
            key = model+side
            for k,ref in [('swap',key+'Swap'),('own',own),('short','Short')]:
                diff = x[ref]-x[key]
                terms[key,k] = paired(diff)
                terms[key,'earlier_'+k] = paired(diff,tags['earlier'])
        terms['shapes',model] = paired(x[model+'Right']-x[model+'Left'])
    effects = {}
    for (arm,tag),item in bootstrap(terms,4872).items():
        effects.setdefault(arm,{})[tag] = item
    transfer = {k+side:decision(effects[k+side],GATE) for k in TEMP for side in BOTH}
    return dict(costs=costs,effects=effects,transfer=transfer,
                mixed={name:mixed(effects[name]) for name in RATIOS})


def combine(reports):
    assert set(reports)=={'base','other','novel'}
    results = {}
    for name in RATIOS:
        groups = [r['mixed'][name] for r in reports.values()]
        results[name] = {key:reduce(both,(g[key] for g in groups)) for key in ('joint','utility','hold','deep')}
        results[name]['improve'] = all(g['improve'] for g in groups)
    transfer = {k:reduce(both,(r['transfer'][k] for r in reports.values()))
                for k in reports['base']['transfer']}
    return dict(decision=results['Quarter']['joint'],mixed=results,transfer=transfer)


def checks():
    data = {k:dict(mean=v,ci95=[.001,.2]) for k,v in PRIMARY.items()}
    data.update({k:dict(mean=.003,ci95=[-.002,.006]) for k in (
        'retained','practiced','deep','direct','shallow','omitted')})
    assert mixed(data)['joint']=='success' and not mixed(data)['improve']
    data['practiced']['ci95'][0] = -.01
    assert mixed(data)['joint']=='inconclusive'
    data['deep']['mean'] = -.005
    assert mixed(data)['joint']=='negative'
