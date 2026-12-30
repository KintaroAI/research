"""F376. Compare paired retrieval changes with what the reader actually uses."""
import numpy as np

import longrecall_probe as shared
import storybank_probe as previous

WIDTHS = dict(W16=16,W64=64,W128=128)
METHODS = (*WIDTHS,'Scan','Rare')
eq = np.testing.assert_array_equal


def counts(n,b):
    levels = (n//3).bit_length()-1
    assert n==3*(1<<levels) and 0<b<=(1<<levels)
    return sum(min(1<<i,2*b) for i in range(1,levels+1)),3*b


def paths(size,trace):
    trials = trace['used'].shape[:2]
    visits = trace['used'].reshape(-1,5)
    assert visits[:,2].max()<=16*(size-1).bit_length()
    assert (visits[:,3:].sum(1)>=4).all()
    costs = {}
    for k,b in WIDTHS.items():
        path,leaf = trace[k+'-path'],trace[k+'-leaf']
        v,h = counts(size,b)
        assert path.shape==(*trials,v) and leaf.shape==(*trials,h)
        assert np.diff(np.sort(path,axis=-1),axis=-1).min()>0
        assert np.diff(np.sort(leaf,axis=-1),axis=-1).min()>0
        assert path.min()>=2 and path.max()<2*size//3 and leaf.min()>=0 and leaf.max()<size
        costs[k] = [v,h]
    costs['Scan'] = [0,size]
    scored = visits[:,3:].sum(1)
    return dict(index=costs,lexical=trace['info'].tolist(),visits=float(visits[:,2].mean()),
                maximum=int(visits[:,2].max()),scored=float(scored.mean()),high=int(scored.max()),
                fills=int((visits[:,4]>0).sum()))


def interval(x):
    assert x.shape==(3840,) and np.isfinite(x).all()
    rng = np.random.default_rng(3766)
    means = np.empty(5000)
    for i in range(0,len(means),100):
        indices = rng.integers(len(x),size=(100,len(x)))
        means[i:i+100] = x[indices].mean(1)
    return dict(estimate=float(x.mean()),ci95=np.quantile(means,[.025,.975]).tolist())


def contrast(new,old,yes):
    return dict(coverage=interval(new['found'][yes].astype('f8')-old['found'][yes]),
                guarded=interval(old['Guard'][yes]-new['Guard'][yes]))


def transitions(new,old,yes):
    a,b = new['found'][yes],old['found'][yes]
    delta = old['Guard'][yes]-new['Guard'][yes]
    parts = {}
    for tag,ix in [('added',a&~b),('lost',~a&b),('kept',a&b),('neither',~a&~b)]:
        v = yes[ix]
        parts[tag] = dict(n=int(ix.sum()),new=int(new['correct'][v].sum()),
                          old=int(old['correct'][v].sum()),saved=float(delta[ix].sum()/len(yes)))
    assert sum(v['n'] for v in parts.values())==len(yes)
    assert np.isclose(sum(v['saved'] for v in parts.values()),delta.mean(),atol=1.e-12,rtol=0)
    return parts


def evaluate(plan,trace,choices,reads,refs):
    labels,yes,no = shared.visibility(plan)
    q = plan['query'].ravel()
    suffix = refs['suffix']
    methods,all_rows = {},{}
    for k in METHODS:
        choice,read = choices[k],reads[k]
        ids = choice['final'].reshape(-1,4)
        result = previous.outcomes(labels,ids,choice,read['first'],read['priced'],suffix[q])
        eq(read['guard'].mean(1),result['Guard'])
        assert not result['found'][no].any() and not result['correct'][no].any()
        all_rows[k] = result
        methods[k] = {name:shared.describe({a:b[ix] for a,b in result.items()})
                      for name,ix in [('present',yes),('absent',no)]}
    effects,change = {},{}
    rare,scan,key = (all_rows[k] for k in ('Rare','Scan','W64'))
    for k,row in all_rows.items():
        effects[k] = dict(saved=interval(suffix.mean(1)-row['Guard'][yes]),
                          harm=interval(row['Guard'][no]-suffix.mean(1)))
        if k!='Rare':
            effects[k].update(contrast(row,rare,yes))
            change[k+'-Rare'] = transitions(row,rare,yes)
        if k in WIDTHS:
            leaf = trace[k+'-leaf'].reshape(len(q),-1)
            hit = (leaf[yes]==labels[yes,None]).any(1)
            assert not (scan['found'][yes]&hit&~row['found'][yes]).any()
            assert not (row['found'][yes]&~hit).any()
            methods[k]['leaves'] = int(hit.sum())
            change[k+'-Scan'] = transitions(row,scan,yes)
    effects['W64-W16'] = contrast(key,all_rows['W16'],yes)
    effects['Scan-W64'] = contrast(scan,key,yes)
    change['W64-W16'] = transitions(key,all_rows['W16'],yes)
    primary = effects['W64']
    status = shared.decision(dict(**primary,over_grouped=primary['guarded']))
    return dict(decision=status,methods=methods,effects=effects,change=change,
                costs=paths(plan['bank'].shape[1],trace),refs={k:float(v.mean()) for k,v in refs.items()})
