"""F386. Apply immutable candidate policies and test registered claims on fresh stories."""
import numpy as np

import finalist_policy as prior
import longrecall_probe as old

MAIN = dict(Two=2,Four=4,Rare2=2,Rare4=4)
ALL = dict(**MAIN,Joint4=4,Initial4=4)
eq = np.testing.assert_array_equal


def fit_rare(plan,choices,reference):
    train,cal = prior.split(plan,3801)
    rules,counts = {},{}
    for name,n in [('Rare2',2),('Rare4',4)]:
        rank,z = prior.signals(choices['observed'][:,:n],reference)
        truth,_,_ = prior.old.correct(plan,choices['final'],rank)
        counts[name] = int(truth[train].sum())
        rules[name] = prior.fit_rule(name,np.asfortranarray(z),truth,train,cal)
    return rules,counts


def select(tag,features,rules):
    # Match F383's feature order and use the existing intercept and calibration threshold.
    x = np.asfortranarray(features)
    score,accepted = prior.apply(tag,x,rules[tag])
    return dict(score=score,accepted=accepted)


def paths(plan,trace):
    n = plan['bank'].shape[1]
    count = {24576:1022,384:254}[n]
    assert trace['W64-path'].shape==(*plan['query'].shape,count)
    assert trace['W64-leaf'].shape==(*plan['query'].shape,192)
    for k in ('W64-path','W64-leaf'):
        assert np.diff(np.sort(trace[k],axis=-1),axis=-1).min()>0
    for k in ('tree','rare'):
        assert trace[k].shape==(*plan['query'].shape,4)
        assert trace[k].min()>=0 and trace[k].max()<n
        assert np.diff(np.sort(trace[k],axis=2),axis=2).min()>0
    used = trace['used'].reshape(-1,5)
    scored = used[:,3:].sum(1)
    assert scored.min()>=4 and used[:,2].max()<=16*(n-1).bit_length()
    return dict(nodes=count,leaves=192,lexical=trace['info'].tolist(),visits=float(used[:,2].mean()),
        maximum=int(used[:,2].max()),scored=float(scored.mean()),high=int(scored.max()),
        fills=int((used[:,4]>0).sum()))


def interval(x):
    assert x.shape==(3840,) and np.isfinite(x).all()
    rng = np.random.default_rng(3866)
    means = np.empty(5000)
    for i in range(0,len(means),100):
        indices = rng.integers(len(x),size=(100,len(x)))
        means[i:i+100] = x[indices].mean(1)
    return dict(estimate=float(x.mean()),ci95=np.quantile(means,[.025,.975]).tolist())


def claim(coverage,saving,harm):
    if coverage['estimate']<=0 or saving['estimate']<=0 or harm['estimate']>=.005:
        return 'negative'
    if min(coverage['ci95'][0],saving['ci95'][0])<=0 or harm['ci95'][1]>=.005:
        return 'inconclusive'
    return 'success'


def checks():
    values = [dict(estimate=v,ci95=[v,v]) for v in (.05,.005,.001)]
    assert claim(*values)=='success'
    for i in range(3):
        fail = 0 if i<2 else .005
        trial = values.copy()
        trial[i] = dict(estimate=fail,ci95=[fail,fail])
        assert claim(*trial)=='negative'
        trial[i] = dict(estimate=values[i]['estimate'],ci95=[0,.005])
        assert claim(*trial)=='inconclusive'
    return prior.boundaries()+7


def evaluate(plan,trace,choices,reads,refs):
    labels,yes,no = old.visibility(plan)
    order = plan['query'].ravel()
    base = refs['suffix'][order]
    results,effects,delta,hit = {},{},{},{}
    for k,n in ALL.items():
        route = 'Four' if k not in MAIN else k
        final = trace['rare' if k.startswith('Rare') else 'tree'].reshape(-1,4)
        addr,use = choices[k]['rank'],choices[k]['accepted']
        assert addr.max()<n and addr.min()>=0
        chosen = final[np.arange(len(addr)),addr]
        correct = chosen==labels
        hit[k] = (final[:,:n]==labels[:,None]).sum(1)
        assert not hit[k][no].any()
        forced = reads[route]['forced']
        actual = np.where(use[:,None],forced,base)
        if k in MAIN:
            eq(actual,reads[k]['direct'])
        delta[k] = base.mean(1)-actual.mean(1)
        row = dict(coverage=int(hit[k].sum()),winner=int(correct.sum()),
                   positions=prior.logical(n,len(order),int(use.sum())))
        for purpose,ix in [('present',yes),('missing',no)]:
            row[purpose] = dict(opened=int(use[ix].sum()),right=int((use[ix]&correct[ix]).sum()),
               cost=float(actual[ix].mean()),forced=float(forced[ix].mean()),
               right_saved=float((delta[k][ix]*correct[ix]).mean()),
               wrong_saved=float((delta[k][ix]*~correct[ix]).mean()))
        results[k] = row
        effects[k] = dict(saved=interval(delta[k][yes]),harm=interval(-delta[k][no]))
    for a,b in [('Two','Four'),('Two','Rare2'),('Four','Rare4'),('Joint4','Four'),('Joint4','Initial4')]:
        extra = effects[a+'-'+b] = dict(saved=interval(delta[a][yes]-delta[b][yes]),
                                      harm=interval(delta[b][no]-delta[a][no]))
        if b.startswith('Rare'):
            extra['coverage'] = interval(hit[a][yes]-hit[b][yes])
            extra['status'] = claim(extra['coverage'],extra['saved'],effects[a]['harm'])
    floor = effects['floor'] = interval(delta['Two'][yes]-.85*delta['Four'][yes])
    state = prior.status(effects['Two']['saved'],floor,effects['Two']['harm'],
                         results['Two']['positions']['logical'],results['Four']['positions']['logical'])
    return dict(decision=state,methods=results,effects=effects,budget=paths(plan,trace),
                refs={k:float(v.mean()) for k,v in refs.items()})
