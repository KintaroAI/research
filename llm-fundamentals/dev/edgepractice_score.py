"""F501. Predeclared scores for seen and unpracticed shapes and original retention."""
from functools import reduce

from chain_score import decision,paired
from courier_score import both
from edgelevel_score import PRIMARY
from edgemix_score import GATE,penalty
from listener_score import bootstrap

ORDER = ('Right','Left')
COMPARED = {k:v for k,v in GATE.items()}
COMPARED.update(latest=.005,broken=.005,earlier_latest=.10,earlier_broken=.10)


def triple(terms,x,tags,arm,shape):
    key = arm+shape
    refs = dict(own=arm+'Short',short='Short',swap=key+'Swap',latest=arm+'Latest'+shape,
                broken=arm+'Broken'+shape,quarter='QuarterTree'+shape)
    for k,r in refs.items():
        delta = x[r]-x[key]
        terms[key,k] = paired(delta)
        terms[key,'earlier_'+k] = paired(delta,tags['earlier'])
        if k in ('short','quarter'):
            for part in ('middle','latest','new'):
                terms[key,part+'_'+k] = paired(delta,tags[part])


def depth(terms,x,tags,arm):
    for k,r in dict(short='Short',latest=arm+'Latest',broken=arm+'Broken',
                    frozen='FrozenShort',pair=arm+'PairSwap',deep='Tree',direct='Direct').items():
        delta = x[r]-x[arm]
        terms[arm,k] = paired(delta)
        if k in ('short','pair','latest'):
            terms[arm,'old_'+k] = paired(delta,tags['old'])
    terms[arm,'first_swap'] = paired(x[arm+'FirstSwap']-x[arm],tags['first'])
    for k,r in dict(retained='FrozenShort',practiced='Short').items():
        terms[arm,k] = paired(x[r]-x[arm+'Short'])


def retention(e):
    use = decision(e,PRIMARY)
    short = penalty(e,dict(retained=.01,practiced=.01))
    deep = penalty(e,dict(deep=.005,direct=.01))
    return dict(utility=use,shallow=short,deep=deep,retained=both(use,both(short,deep)))


def assess(x,tags,original):
    costs = {k:dict(bits=float(v.mean()),**{p:float(v[m].mean()) for p,m in tags.items()})
             for k,v in x.items()}
    terms = {}
    for schedule in ORDER:
        arm = schedule+'Tree'
        for shape in ORDER:
            triple(terms,x,tags,arm,shape)
        if original is not None:
            depth(terms,x,original,arm)
    effects = {}
    for (arm,k),e in bootstrap(terms,4872).items():
        effects.setdefault(arm,{})[k] = e
    outcomes,old = {},{}
    for arm,e in effects.items():
        if arm.endswith('Tree'):
            old[arm] = retention(e)
        else:
            outcomes[arm] = dict(utility=decision(e,GATE),matched=decision(e,COMPARED),
                                 better=e['quarter']['ci95'][0]>0,
                                 earlier=e['earlier_quarter']['ci95'][0]>0)
    return dict(costs=costs,effects=effects,tests=outcomes,retention=old)


def aggregate(records):
    return {k:(all(v[k] for v in records) if k in ('better','earlier')
               else reduce(both,(v[k] for v in records))) for k in records[0]}


def combine(reports):
    assert set(reports)=={'base','other','novel','fresh'}
    assert not reports['fresh']['retention']
    results = {}
    for own,opposite in (ORDER,ORDER[::-1]):
        arm = own+'Tree'
        called = lambda shape: aggregate([v['tests'][arm+shape] for v in reports.values()])
        seen,held = called(own),called(opposite)
        old = aggregate([v['retention'][arm] for k,v in reports.items() if k!='fresh'])
        results[own] = dict(seen=seen,held=held,old=old,all_practiced=both(seen['utility'],old['retained']))
    return dict(decision=results['Right']['seen']['utility'],schedules=results)


def checks():
    e = {k:dict(mean=v,ci95=[.001,.3]) for k,v in COMPARED.items()}
    assert decision(e,COMPARED)=='success'
    e['earlier_broken']['ci95'][0] = 0
    assert decision(e,COMPARED)=='inconclusive' and decision(e,GATE)=='success'
    e['short']['mean'] -= .00001
    assert decision(e,GATE)=='negative'
