"""F380. Calibrated refusal rules acting on a fixed winner and three rivals."""
import time

import numpy as np

import longrecall_probe as shared

COLUMNS = {'Price2':(0,1),'Price4':(0,1,2,3),'Initial4':(0,1,4,5),'Joint4':(0,1,6,7)}
RULES = ('Guard','Gain',*COLUMNS)
PRIMARY = ('Guard','Price4','Initial4')
eq = np.testing.assert_array_equal


def similarity(x,q,addr):
    """FP64 cosine of already retrieved FP16 keys. Never sort unvisited records."""
    assert x.dtype==q.dtype==np.float16 and q.shape==(len(addr),128)
    assert addr.shape==(len(q),4) and 0<=addr.min() and addr.max()<len(x)
    a,b = x[addr].astype('f8'),q.astype('f8')
    aa,bb = np.linalg.norm(a,axis=2),np.linalg.norm(b,axis=1)
    assert min(aa.min(),bb.min())>0
    return np.einsum('ijk,ik->ij',a,b)/(aa*bb[:,None])


def selected(values,rank):
    assert values.shape==(len(rank),4) and np.isfinite(values).all()
    ix = np.arange(len(rank)),rank
    winner = values[ix]
    other = values.copy()
    other[ix] = -np.inf
    return winner,winner-other.max(1)


def features(cost,reference,initial,learned):
    assert cost.shape==(len(initial),4,96) and reference.shape==(len(cost),64)
    assert np.isfinite(cost).all() and np.isfinite(reference).all()
    rank = cost.sum(2).argmin(1)
    _,price = selected(-cost.sum(2),rank)
    tail,margin = selected(-cost[:,:,32:].sum(2),rank)
    g = reference.sum(1)+tail
    g32 = reference[:,32:].sum(1)-cost[np.arange(len(rank)),rank,64:].sum(1)
    out = np.column_stack([g,price,g32,margin,*selected(initial,rank),*selected(learned,rank)])
    assert out.shape==(len(rank),8) and np.isfinite(out).all() and (price>=0).all()
    return rank,out


def correct(plan,final,rank):
    labels,yes,no = shared.visibility(plan)
    ids = final.reshape(len(labels),4)
    assert rank.shape==(len(ids),) and np.diff(np.sort(ids,axis=-1),axis=-1).min()>0
    right = ids[np.arange(len(ids)),rank]==labels
    assert not right[no].any()
    return right,yes,no


def split(plan):
    _,yes,no = shared.visibility(plan)
    assert len(yes)==len(no)==1536
    shuffled = np.random.default_rng(3801).permutation(1536)
    a,b = shuffled[:1024],shuffled[1024:]
    parts = dict(fit=np.r_[yes[a],no[a]],calibrate=no[b],reserve=yes[b])
    eq(np.sort(np.concatenate(list(parts.values()))),np.arange(3072))
    assert set(plan['query'].ravel()[parts['fit']]).isdisjoint(plan['query'].ravel()[parts['calibrate']])
    return parts


def stats(design,y,w):
    """Summed binary logistic objective. Parameter zero is the intercept."""
    z = design @ w
    p = np.exp(-np.logaddexp(0.,-z))
    penalty = w.copy()
    penalty[0] = 0.
    value = np.logaddexp(0.,(1.-2.*y)*z).sum()+.5*(penalty@penalty)
    grad = design.T @ (p-y)+penalty
    hess = (design.T*(p*(1.-p))) @ design
    hess[1:,1:] += np.eye(len(w)-1)
    return value,grad,hess


def fit(x,y):
    assert x.ndim==2 and x.dtype==np.float64 and len(y)==len(x) and np.isfinite(x).all()
    assert y.dtype==bool and 0<y.sum()<len(x)
    mean,sd = x.mean(0),x.std(0)
    assert sd.min()>0
    z = np.column_stack((np.ones(len(x)),(x-mean)/sd))
    beta = np.zeros(z.shape[1])
    for step in range(80):
        loss,g,h = stats(z,y,beta)
        assert np.isfinite(loss) and np.isfinite(g).all() and np.isfinite(h).all()
        if np.abs(g).max()<1.e-7:
            return dict(mean=mean,sd=sd,beta=beta,residual=np.abs(g).max(),steps=step)
        change = np.linalg.solve(h,g)
        for i in range(32):
            new = beta-change*(.5**i)
            objective = stats(z,y,new)[0]
            if objective<=loss-1.e-4*(g@change)*(.5**i)+1.e-12:
                beta = new
                break
        else:
            raise RuntimeError('No finite descent step')
    raise RuntimeError('Logistic fit failed to converge')


def apply(x,policy):
    b = policy['beta']
    result = ((x-policy['mean'])/policy['sd']) @ b[1:]+b[0]
    assert np.isfinite(result).all()
    return result


def cutoff(scores):
    assert scores.shape==(512,) and np.isfinite(scores).all()
    threshold = np.partition(scores,-26)[-26]
    assert (scores>threshold).sum()<=25
    return float(threshold)


def learn(features,truth,parts):
    train,cal = parts['fit'],parts['calibrate']
    policies = {}
    for tag in RULES:
        rule = {}
        if tag in COLUMNS:
            x = features[:,COLUMNS[tag]]
            rule = fit(x[train],truth[train])
            score = apply(x[cal],rule)
        else:
            score = features[cal,0]
        threshold = np.log2(24576.) if tag=='Guard' else cutoff(score)
        rule.update(threshold=float(threshold),open=int((score>threshold).sum()))
        policies[tag] = {k:(v.tolist() if hasattr(v,'tolist') else v) for k,v in rule.items()}
    return policies


def decide(x,policies,timing):
    assert x.ndim==2 and x.shape[1]==8 and np.isfinite(x).all()
    out = {}
    for k in RULES:
        started = time.perf_counter()
        rule = policies[k]
        score = apply(x[:,COLUMNS[k]],rule) if k in COLUMNS else x[:,0]
        out[k] = score
        out['accepted-'+k] = score>rule['threshold']
        timing[k] = time.perf_counter()-started
    return out


def gate(effects):
    checks = [effects['Joint4-'+tag] for tag in PRIMARY]
    saved,harm = effects['saved-Joint4'],effects['harm-Joint4']
    if any(x['estimate']<=0 for x in checks) or saved['estimate']<.005 or harm['estimate']>=.005:
        return 'negative'
    if any(x['ci95'][0]<=0 for x in checks+[saved]) or harm['ci95'][1]>=.005:
        return 'inconclusive'
    return 'success'


def checks():
    required = [*('Joint4-'+k for k in PRIMARY),'saved-Joint4','harm-Joint4']
    good = {k:dict(estimate=v,ci95=[v,v]) for k,v in zip(required,[.001,.001,.001,.005,.001],strict=True)}
    assert gate(good)=='success'
    for k in required:
        v = .005 if k=='harm-Joint4' else 0.
        test = {**good,k:dict(estimate=v,ci95=[v,v])}
        assert gate(test)=='negative'
        test[k] = dict(estimate=good[k]['estimate'],ci95=[0.,.005])
        assert gate(test)=='inconclusive'
    return 11


def auc(scores,y):
    """Probability of outranking a wrong choice, with half credit for ties."""
    assert 0<y.sum()<len(y)
    bad = np.sort(scores[~y])
    a = np.searchsorted(bad,scores[y],side='left')
    b = np.searchsorted(bad,scores[y],side='right')
    return float((a+b).mean()/(2*len(bad)))


def interval(x):
    assert np.isfinite(x).all() and x.shape==(3840,)
    rng = np.random.default_rng(3802)
    estimates = np.empty(5000)
    for i in range(0,len(estimates),100):
        estimates[i:i+100] = x[rng.integers(len(x),size=(100,len(x)))].mean(1)
    return dict(estimate=float(x.mean()),ci95=np.quantile(estimates,[.025,.975]).tolist())


def evaluate(plan,choice,decisions,read,suffix):
    y,yes,no = correct(plan,choice['final'],choice['rank'])
    order = plan['query'].ravel()
    base = suffix[order].mean(1)
    forced = read['priced'].mean(1)
    old = decisions['accepted-Guard']
    eq(old,choice['accepted'])
    eq(np.where(old,forced,base),read['guard'].mean(1))
    details,effects,savings = {},{},{}
    for k in RULES:
        score,use = decisions[k],decisions['accepted-'+k]
        costs = np.where(use,forced,base)
        delta = base-costs
        savings[k] = delta
        row = dict(auc=auc(score,y),present_auc=auc(score[yes],y[yes]))
        row['quantiles'] = {key:np.quantile(score[mask],[.1,.5,.9]).tolist()
                            for key,mask in [('right',y),('wrong',~y)]}
        for key,ix in [('present',yes),('missing',no)]:
            right = y[ix]
            gain = delta[ix]
            opened = use[ix]
            row[key] = dict(opened=int(opened.sum()),correct=int((right&opened).sum()),
                    added=int((right&opened&~old[ix]).sum()),lost=int((right&~opened&old[ix]).sum()),
                    right=float(gain[right].sum()/len(ix)),wrong=float(gain[~right].sum()/len(ix)),
                    cost=float(costs[ix].mean()))
        effects['saved-'+k] = interval(delta[yes])
        effects['harm-'+k] = interval(-delta[no])
        if k!='Guard':
            effects['extra-'+k] = interval(savings['Guard'][no]-delta[no])
        details[k] = row
    for tag,v in savings.items():
        if tag!='Joint4':
            effects['Joint4-'+tag] = interval(savings['Joint4'][yes]-v[yes])
    return dict(decision=gate(effects),effects=effects,methods=details,priced=int(y.sum()),
                suffix=float(suffix.mean()))
