"""F288. Complete-panel word edit diagnostics and paired crossed resampling."""
from functools import lru_cache
import numpy as np

from edit_panel import DIMS,IX,N,OTHER,POSITIONS,REVERSE,TRACE,unpack

ROWS = np.arange(N)


def average(x):
    return float(np.mean(x))


def structured(x):
    v = x.reshape(DIMS)
    def by(axis):
        return v.mean(axis=tuple(i for i in range(6) if i!=axis)).tolist()
    return dict(estimate=average(v),group=by(0),orientation=by(2),position=by(3),
                names=by(4),pair_by_position=v.mean(axis=(4,5)).tolist())


def baseline(rows,read):
    same = rows==read
    return dict(exact=structured(same.all(1)),noun=structured(same[ROWS,POSITIONS]),
                tokens=average(same))


def qualify(reference,evaluation):
    return all(min(x[k]['position'])>=v for k,v in [('exact',.90),('noun',.95)]
               for x in [reference,evaluation])


def word_change(ref,source,pred,plain,method):
    goal = source[REVERSE]
    same = goal==pred
    inside = np.arange(8)==POSITIONS[:,None]
    noun = pred[ROWS,POSITIONS]
    hit = noun==goal[ROWS,POSITIONS]
    retained = noun==source[ROWS,POSITIONS]
    untouched = (inside|same).all(1)
    assert np.array_equal(hit&untouched,same.all(1))
    dest = REVERSE
    if method in ('Plain','Inverse'):
        dest = ROWS
    elif method=='Analogy':
        dest = REVERSE[OTHER]
    elif method=='Anti':
        dest = OTHER
    elif method=='Unrelated':
        g,p,s,j,a,b = IX.T
        dest = np.ravel_multi_index(((g+2-s)%5,p,np.zeros_like(s),j,a,b),DIMS)
    other_pos = 7-POSITIONS
    intended = source[dest,POSITIONS]
    return dict(exact=structured(hit&untouched),noun=structured(hit),surround=structured(untouched),
                source=structured(retained),changed=structured(~retained),
                direction_dest=structured(noun==intended),per_token=same.mean(0).tolist(),
                other_position=average(same[ROWS,other_pos]),
                new_damage=average(((plain==source)&(pred!=source)&~inside).any(1)),
                copied_name=average(np.isin(pred[:,0],ref[:,0])),
                copied_verb=average(pred[:,1]==ref[0,1]),
                changed_from_read=average(noun!=plain[ROWS,POSITIONS]))


@lru_cache(maxsize=1)
def weights():
    rng = np.random.default_rng(2881)
    def draws(k):
        return np.eye(k)[rng.integers(k,size=(5000,k))].sum(axis=1)
    a,b,c = [draws(k) for k in [5,8,8]]
    return (a[:,:,None,None]*b[:,None,:,None]*c[:,None,None,:]).reshape(5000,-1)/(5*8*8)


def interval(x):
    v = x.reshape(DIMS).mean(axis=(1,2,3))
    sample = weights()@v.ravel()
    return dict(estimate=average(v),ci95=np.quantile(sample,[.025,.975]).tolist())


def report(ref,source,prior,reads,wires):
    training = baseline(ref,prior)
    evaluation = baseline(source,reads['Plain'])
    eligible = qualify(training,evaluation)
    scores,exact = {},{}
    for k,pred in reads.items():
        scores[k] = word_change(ref,source,pred,reads['Plain'],k)
        exact[k] = (pred==source[REVERSE]).all(1).astype(float)
        scores[k]['interval'] = interval(exact[k])
        if wires[k].shape[1]==12:
            flips = unpack(wires[k])!=unpack(wires['Plain'])
            scores[k]['turnover'] = dict(changed_fraction=average(flips),
                fields=flips.mean(axis=0).tolist(),no_change=average(~flips.any(axis=(1,2))))
    diff = {k:interval(exact['Direct']-exact[k]) for k in ('Plain','Inverse','Unrelated','Position','Swap')}
    analogy = interval(exact['Analogy']-exact['Anti'])
    direct = (eligible and average(exact['Direct'])>=.75 and
              all(diff[k]['estimate']>=.25 and diff[k]['ci95'][0]>0 for k in ('Plain','Inverse','Unrelated')))
    transfer = (direct and average(exact['Analogy'])>=.25 and analogy['estimate']>=.15 and
                analogy['ci95'][0]>0)
    record = dict(reference=training,evaluation=evaluation,qualified=eligible,
                  scores=scores,direct_minus=diff,analogy_minus_anti=analogy,
                  direct_pass=direct,analogy_pass=transfer)
    if 't1' in reads:
        record['trace'] = {field:[scores[k][field]['estimate'] for k in TRACE]
                           for field in ('exact','noun','surround','source')}
    return record


def controls(ref,source):
    actual = source[REVERSE]
    def test(pred,a,b,c):
        scores = word_change(ref,source,pred,source,'Direct')
        assert [scores[k]['estimate'] for k in ['exact','noun','surround']]==[a,b,c]
    test(source,0,0,1)
    test(actual,1,1,1)
    test(source[OTHER],0,0,1)
    damaged = actual.copy()
    damaged[:,0] = ref[:,0]
    test(damaged,0,1,0)
