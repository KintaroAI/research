"""F434. Separate lexical identification and transfer of next-token prediction."""
import numpy as np

from listener_score import bootstrap


def verdict(r):
    gate = r['effects']
    if (r['one']<.1 or gate['excess']['mean']<0 or gate['excluded']['mean']<=0
            or min(gate[k]['mean'] for k in ('Constant','Wrong','Shift'))<.02):
        return 'negative'
    required = ('excess','excluded','Constant','Wrong','Shift')
    return 'success' if min(gate[k]['ci95'][0] for k in required)>0 else 'inconclusive'


def both(left,right):
    if 'negative' in (left,right):
        return 'negative'
    return 'success' if left==right=='success' else 'inconclusive'


def bounds():
    gates = {k:dict(mean=.02,ci95=[.01,.03]) for k in
             ('excess','excluded','Constant','Wrong','Shift')}
    s = dict(one=.1,effects=gates)
    assert verdict(s)=='success'
    gates['excess']['ci95'][0] = 0
    assert verdict(s)=='inconclusive'
    gates['Wrong']['mean'] = .019
    assert verdict(s)=='negative' and both('negative','success')=='negative'


def assess(cost,lex,excluded):
    records, effects = {}, {}
    clean = {k:z[:,:8].mean(1) for k,z in cost.items()}
    swap,own = clean['Swap'],clean['Own']
    denom = (swap-own).mean()
    assert denom>.1
    for k,v in clean.items():
        a = records[k] = dict(bits=float(v.mean()), excluded=float(v[excluded].mean()),
                               recovered=float((swap-v).mean()/denom))
        if k in lex:
            a.update(one=float((lex[k]==1).mean()),ten=float((lex[k]<=10).mean()))
        if k in ('Swap','Own','Adapted'):
            continue
        for name in ('Constant','Wrong','Shift','Own','Adapted','Swap'):
            effects[k,name] = (clean[name]-v,np.ones(len(v)))
        effects[k,'excess'] = (.2*swap+.8*own-v,np.ones(len(v)))
        effects[k,'excluded'] = ((swap-v)*excluded,excluded.astype(float))
        a['effects'] = {}
    for (k,name),stats in bootstrap(effects,4182).items():
        records[k]['effects'][name] = stats
    for k,a in records.items():
        if 'effects' in a and k not in ('Constant','Wrong','Shift') and not k.endswith('10000'):
            a['decision'] = verdict(a)
    return records
