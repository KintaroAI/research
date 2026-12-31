"""F497. Preregistered transfer and separate diagnostics by leaf of occurrence."""
from functools import reduce

import numpy as np

from chain_score import decision,paired
from courier_score import both
from edgemix_score import earlier,GATE
from listener_score import bootstrap

SHAPES = ('Left','Right','DoubleB','DoubleC','DoubleD')
TREES = ('QuarterTree','RepeatTree')
PRIMARY = 'QuarterTreeDoubleB'


def groups(rows,letters,freq):
    target = rows[:,206:]
    def present(source):
        return (target[:,:,None]==source[:,None,:]).any(2)
    repeated = np.tril(target[:,:,None]==target[:,None,:],-1).any(2)
    recent = present(rows[:,192:206])
    segments = [rows[:,i:i+48] for i in (48,96,144)]
    seen = np.stack([present(block) for block in segments])
    donor = [present(np.roll(block,len(rows)//2,axis=0)) for block in segments]
    unique = (seen.sum(0)==1)&~recent&~repeated&letters[target]&(freq[target]<=400000)
    tags = {k:unique&found&~other for k,found,other in
            zip(('earlier','middle','latest'),seen,donor,strict=True)}
    tags['new'] = ~seen.any(0)&~recent&~repeated&~donor[0]
    np.testing.assert_array_equal(tags['earlier'],earlier(rows,letters,freq))
    assert (np.stack(list(tags.values())).sum(0)<=1).all()
    return tags


def qualify(tags):
    counts = {k:int(v.sum()) for k,v in tags.items()}
    assert min(counts.values())>=100,counts
    return counts


def assess(cost,tags):
    raw = {k:dict(bits=float(v.mean()),initial=float(v[:,0].mean()),
                  **{name:float(v[mask].mean()) for name,mask in tags.items()})
           for k,v in cost.items()}
    estimates = {}
    for name in TREES:
        for arm in SHAPES:
            k = name+arm
            refs = dict(own=name+'Short',short='Short',swap=k+'Swap')
            if arm=='DoubleB':
                refs.update({key:name+key for key in SHAPES if key!=arm})
            for rule,ref in refs.items():
                gain = cost[ref]-cost[k]
                estimates[k,rule] = paired(gain)
                for label,mask in tags.items():
                    estimates[k,label+'_'+rule] = paired(gain,mask)
    effects = {}
    for (name,label),entry in bootstrap(estimates,4872).items():
        effects.setdefault(name,{})[label] = entry
    tests = {k:decision(e,GATE) for k,e in effects.items()}
    return dict(costs=raw,effects=effects,tests=tests)


def combine(reports):
    assert set(reports)=={'base','other','novel','fresh'}
    panels = list(reports.values())
    tests = {k:reduce(both,(p['tests'][k] for p in panels)) for k in panels[0]['tests']}
    success = tests[PRIMARY]=='success'
    def reliable(rule):
        return min(p['effects'][PRIMARY][rule]['ci95'][0] for p in panels)>0
    solved = success and reliable('Left') and reliable('earlier_Right')
    return dict(decision=tests[PRIMARY],tests=tests,resolved=solved,
                better_overall=solved and reliable('Right'),
                better_earlier=solved and reliable('earlier_Left'))


def checks():
    e = {k:dict(mean=v,ci95=[.001,.4]) for k,v in GATE.items()}
    assert decision(e,GATE)=='success'
    e['earlier_short']['ci95'][0] = 0
    assert decision(e,GATE)=='inconclusive'
    e['short']['mean'] -= .000001
    assert decision(e,GATE)=='negative'
