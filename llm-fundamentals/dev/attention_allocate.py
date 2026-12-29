"""F183. Allocate an equal total number of exact leaves among four concurrent heads."""
from itertools import product
from pathlib import Path
import sys
import numpy as np
import attention_benchmark as b
import attention_budget as tree

SPEC = b.HERE.parent/'tasks/00171-attention-allocate.json'
SIZES = np.array([8,16,32])
OPTIONS = np.array([x for x in product(range(3),repeat=4) if SIZES[list(x)].sum()==64])
NAMES = ('Uniform','Fixed','Random','Mass','Ridge','Oracle')


def gain(x):
    """Squared output error saved relative to stopping every head at 8 leaves."""
    return x[..., :1, 0] - x[..., :, 0]


def fit(x):
    """Independent fits per head. Input [positions, heads, budgets, fields]."""
    a = x[:,:,0,7:]
    mu, scale = a.mean(0), a.std(0)
    scale[scale<1e-12] = 1.
    z = (a-mu)/scale
    target = gain(x)
    intercept = target.mean(0)
    weights = []
    for h in range(4):
        X = z[:,h]
        y = target[:,h]-intercept[h]
        weights.append(np.linalg.solve(X.T @ X + 16*np.eye(6),X.T @ y))
    return mu,scale,intercept,np.array(weights)


def choose(values):
    """Score all 13 feasible allocations with deterministic tie handling."""
    values = np.asarray(values)
    if values.shape[-2:]!=(4,3) or not np.isfinite(values).all():
        raise ValueError('expected four sets of finite gains')
    return values[...,np.arange(4),OPTIONS].sum(-1).argmax(-1)


def predict(model,visible):
    """Takes only the six diagnostics from the first eight leaves."""
    mu,scale,intercept,weights = model
    if visible.shape[-2:]!=(4,6):
        raise ValueError('expected six early signals for each head')
    return intercept+np.einsum('...hk,hkj->...hj',(visible-mu)/scale,weights)


def decisions(model,x):
    return choose(predict(model,x[:,:,0,7:]))


def reference(values):
    candidates=[(sum(values[h,b] for h,b in enumerate(opt)), -i)
                for i,opt in enumerate(OPTIONS)]
    return -max(candidates)[1]


def fixture():
    # Head 2 has a large late gain, head 1 a smaller early one.
    v = np.array([[0,0,0],[0,2,2],[0,1,8],[0,0,0]])
    good,bad = OPTIONS[choose(v)],OPTIONS[choose(-v)]
    assert np.array_equal(good,[0,1,2,0])
    return int(sum(v[i,good[i]]-v[i,bad[i]] for i in range(4)))


def bind(old):
    assert 'torch' not in sys.modules and len(OPTIONS)==13
    assert b.digest(SPEC.with_suffix('.md'))==b.load(SPEC)['plan_sha256']
    meta=b.load(old/'verified.json')
    assert meta['setup']==b.digest(old/'setup.json')
    assert meta['fields']==tree.FIELDS and meta['methods']==tree.NAMES
    assert meta['budgets']==tree.BUDGETS and meta['budgets'][4:7]==SIZES.tolist()
    for n,sha in b.load(old/'setup.json')['code'].items():
        assert sha==b.digest(b.HERE/(n+'.py'))
    data={}
    worst=0.
    for case in b.CASES:
        f=old/f'{case}.npy'
        assert b.digest(f)==meta['results'][case]['sha']
        x=np.load(f,allow_pickle=False)[:,:,:,0]
        assert x.shape==(4,4,128,10,13) and np.isfinite(x).all()
        # Starting with five nodes, each split adds one frontier node and two probes.
        np.testing.assert_array_equal(x[...,6],2*(x[...,5]+tree.BUDGETS)-5)
        worst=max(worst,np.sqrt(x[:,:,:,-1,0].max()),x[:,:,:,-1,2].max())
        data[case]=x.transpose(0,2,1,3,4)[:,:,:,4:7].copy()
    return data,dict(spec_sha256=b.digest(SPEC),prior=b.digest(old/'verified.json'),
                     code=b.digest(Path(__file__)),numpy=np.__version__),worst


def controls(train,test):
    model=fit(train)
    available=test[:,:,0,7:].copy()
    predictions=predict(model,available)
    ref=decisions(model,test)
    for t in range(len(test)):
        hidden=np.full_like(test,np.nan)
        hidden[t,:,0,7:]=available[t]
        assert decisions(model,hidden[t:t+1])[0]==ref[t]==reference(predictions[t])
    # Every reported position's decision also survives corrupting the other examples.
    edited=test.copy()
    edited[::2]=1234
    assert np.array_equal(decisions(model,edited)[1::2],ref[1::2])
    return len(test)


def preflight(data,worst):
    n=sum(controls(data[f'validation-{s}'][l],data[f'report-{s}'][l])
          for s in (1461,1462) for l in range(4))
    delta=fixture()
    assert delta>.1 and worst<=1e-10
    vals=[(0,4),(0,8192),(delta,1),(0,1),(worst,8192),(0,n),(0,n)]
    spec=b.load(SPEC)
    return [dict(metric=g['metric'],group=g['group'],value=float(v),count=m)
        for g,(v,m) in zip(spec['input']+spec['control']+spec['measurement'],vals,strict=True)]


def layer_choices(train,test,rng):
    model=fit(train)
    n=len(test)
    uniform=np.full(n,np.where((OPTIONS==1).all(1))[0][0])
    fixed=np.full(n,choose(model[2]))
    random=rng.integers(0,len(OPTIONS),n)
    # Allocate the two upgrades to the largest and second largest summary mass.
    mass=choose(test[:,:,0,7:8]*np.array([0,1,2]))
    ridge=decisions(model,test)
    oracle=choose(gain(test))
    return np.stack([uniform,fixed,random,mass,ridge,oracle]),[a.tolist() for a in model]


def evaluate(x,indices):
    assert x.shape==(4,128,4,3,13) and indices.shape==(4,128)
    choice=OPTIONS[indices]
    spent=SIZES[choice]
    assert np.all(spent.sum(-1)==64)
    selected=x[np.arange(4)[:,None,None],np.arange(128)[:,None],np.arange(4),choice]
    error=selected[...,0]
    probes=selected[...,6].sum(-1)
    rr=np.sqrt(error.sum()/selected[...,1].sum())
    return dict(rrmse=float(rr),tv=float(selected[...,2].mean()),
                probes=float(probes.mean()),remote=float(2048+probes.mean()),
                layer_rrmse=np.sqrt(error.sum((1,2))/selected[...,1].sum((1,2))).tolist(),
                switches=int(np.count_nonzero(np.diff(indices,axis=1))),groups=512,
                per_head=spent.mean(1).tolist(),assignments=indices.tolist())


def report(train,test,start):
    rng=np.random.default_rng(183+start)
    selected,params=zip(*(layer_choices(u,v,rng) for u,v in zip(train,test,strict=True)))
    indexes=np.stack(selected,axis=1)
    records={name:evaluate(test,i) for name,i in zip(NAMES,indexes,strict=True)}
    r=records['Ridge']
    checks=[r['rrmse']<=.95*records['Uniform']['rrmse'],r['rrmse']<=.98*records['Fixed']['rrmse'],
            r['remote']<=1.02*records['Uniform']['remote']]
    for name,row in records.items():
        assert records['Oracle']['rrmse']<=row['rrmse']+1e-14
        print(start,name,*[round(row[k],6) for k in ('rrmse','tv','remote','switches')])
    return dict(models=list(params),methods=records,checks=checks,passed=all(checks))


def main(mode,out,old):
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    data,meta,worst=bind(old)
    out.mkdir(exist_ok=True,parents=True)
    f=out/'setup.json'
    if mode=='preflight':
        b.write(f,dict(meta,observations=preflight(data,worst)))
        return
    assert mode in ('run','verify') and all(b.load(f)[k]==v for k,v in meta.items())
    records={str(s):report(data[f'validation-{s}'],data[f'report-{s}'],s) for s in (1461,1462)}
    passes=sum(v['passed'] for v in records.values())
    result=dict(setup=b.digest(f),seeds=records,allocations=SIZES[OPTIONS].tolist(),
                decision=('negative','inconclusive','success')[passes])
    if mode=='verify':
        assert b.load(out/'scores.json')==result
    b.write(out/('verified.json' if mode=='verify' else 'scores.json'),result)
    print(mode,result['decision'])


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
