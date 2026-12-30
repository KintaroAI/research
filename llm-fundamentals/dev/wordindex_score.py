"""F333. Exposure accounting and paired intervals on all natural queries, including skips."""
import numpy as np

from wordindex_probe import SIZES,budget


def mean(x,mask):
    return float(x[mask].mean()) if mask.any() else None


def decision(table):
    limits={'all':0.,'opportunity':0.,'unrelated':-.01}
    assert set(table)==set(limits)
    if any(table[k]['estimate']<=v for k,v in limits.items()):
        return 'negative'
    if any(table[k]['ci95'][0]<=v for k,v in limits.items()):
        return 'inconclusive'
    return 'success'


def boundaries():
    def check(expected,allq=(.01,.001),opp=(.03,.02),other=(0.,-.001)):
        table={k:dict(estimate=a,ci95=[b,.2]) for k,(a,b) in
               zip(['all','opportunity','unrelated'],[allq,opp,other],strict=True)}
        assert decision(table)==expected
    check('success')
    check('negative',allq=(0,-.1))
    check('negative',opp=(0,0))
    check('negative',other=(-.01,-.011))
    check('inconclusive',opp=(.01,0))
    check('inconclusive',other=(0,-.01))
    return 6


def conditions(diag,j):
    hit=diag['hit'][:,j]
    return dict(Recent=np.zeros_like(hit),Index=hit,Margin=diag['strong'][:,j],
                Boundary=diag['within'][:,j],Guard=diag['strong'][:,j]&diag['within'][:,j],
                Swap=diag['swap_hit'][:,j],Peak=diag['scan'][:,j]>=0)


def interval(diffs,pairs,mask):
    """Each exchange contributes two entire eight-query bundles to each draw."""
    assert len(diffs)==len(pairs)*16
    num=(diffs*mask).reshape(-1,8).sum(1)[pairs].sum(1)
    den=mask.reshape(-1,8).sum(1)[pairs].sum(1)
    rng=np.random.default_rng(3333)
    sampled=[]
    assert den.sum()>0
    for _ in range(50):
        chosen=rng.integers(len(num),size=(100,len(num)))
        count=den[chosen].sum(1)
        assert count.min()>0
        sampled.extend(num[chosen].sum(1)/count)
    return dict(count=int(den.sum()),estimate=float(diffs[mask].mean()),
                ci95=np.quantile(sampled,[.025,.975]).tolist())


def natural(costs,choices,diag,y,origin,where,age):
    fixed=costs['fixed']
    m=len(y)
    row=np.arange(m)
    allq=np.ones(m,dtype=bool)
    unrelated=origin>=2048
    output={}
    assert fixed.shape==(m,32)
    for j,n in enumerate(SIZES):
        used=conditions(diag,j)
        valid=(age<n)&(age>0)
        assert not (valid&unrelated).any()
        loc=np.where(valid,age,0)
        hit=used['Index']
        exact=hit&(diag['word'][:,j]==y)
        metrics={}
        for method,series in choices.items():
            idx=series[:,j]
            assert (idx<n).all()
            values=fixed[row,idx]
            rec=dict(nonrecent=int((idx>0).sum()),bits=float(values.mean()),
                     opportunity_bits=mean(values,valid),unrelated_bits=mean(values,unrelated),
                     correct_address=int(((idx==age)&valid).sum()),on_miss_bits=mean(values,~hit))
            if method in used:
                accepted=used[method]
                rec.update(accepted=int(accepted.sum()),fallback=int((~accepted).sum()),
                           correct_skipped=int(((idx==age)&valid&~accepted).sum()))
            metrics[method]=rec
        metrics['Located']=dict(bits=float(fixed[row,loc].mean()),opportunity_bits=mean(fixed[row,loc],valid))
        output[str(n)]=dict(exposures=m,opportunities=int(valid.sum()),unrelated=int(unrelated.sum()),
                            budget=budget(n),probes=m*budget(n),first_hit_or_limit=int(diag['first'][:,j].sum()),
                            hits=int(hit.sum()),misses=int((~hit).sum()),word_hits=int(exact.sum()),
                            opportunity_word_hits=int((exact&valid).sum()),eligible_hits=int(used['Peak'].sum()),
                            arms=metrics)
    assert np.array_equal(age>0,(where>=0)&(where<1984))
    change=fixed[:,0]-fixed[row,choices['Guard'][:,-1]]
    groups=dict(all=allq,opportunity=age>0,unrelated=unrelated)
    table={k:interval(change,diag['pairs'],ix) for k,ix in groups.items()}
    return dict(sweep=output,vs_recent=table,decision=decision(table),
                references={k:{g:mean(costs[k],ix) for g,ix in groups.items()} for k in ('suffix','full288')})


def conditional(choices,diag,truth,cost,y):
    n=len(truth)
    used=conditions(diag,0)
    hit=used['Index']
    results={}
    for k,v in choices.items():
        age=v[:,0]
        right=age==truth
        value=cost[np.arange(n),age]
        item=dict(nonrecent=int((age>0).sum()),correct=int(right.sum()),bits=float(value.mean()),
                  correct_on_miss=int((~hit&right).sum()))
        if k in used:
            item.update(accepted=int(used[k].sum()),correct_skipped=int((right&~used[k]).sum()))
        results[k]=item
    return dict(exposures=n,hits=int(hit.sum()),misses=int((~hit).sum()),
                word_hits=int((hit&(diag['word'][:,0]==y)).sum()),arms=results)


def paired(choices,diag,truth,bank):
    n=len(truth)*2
    active=conditions(diag,0)
    found=active['Index'].reshape(-1,2)
    results={}
    for k,v in choices.items():
        a=v[:,0]
        selected=a.reshape(-1,2)
        z=bank[np.arange(n),a].reshape(-1,2,2)
        wins=(z[:,0,0]>z[:,0,1])&(z[:,1,1]>z[:,1,0])
        stable=selected[:,0]==selected[:,1]
        right=(selected==truth[:,None]).all(1)
        assert not (wins&stable&~right).any()
        item=dict(wins=int(wins.sum()),located=int(right.sum()),changed=int((~stable).sum()),
                  stable_wins=int((stable&wins).sum()),nonrecent=int((a>0).sum()),
                  wins_on_miss=int((wins&~found.any(1)).sum()))
        if k in active:
            used=active[k].reshape(-1,2)
            both=used.all(1)
            neither=~used.any(1)
            item.update(accepted=int(used.sum()),both=int(both.sum()),neither=int(neither.sum()),
                        wins_on_both=int((wins&both).sum()),wins_on_neither=int((wins&neither).sum()))
        results[k]=item
    return dict(exposures=n,pairs=len(truth),hits=int(found.sum()),misses=int((~found).sum()),
                both=int(found.all(1).sum()),neither=int((~found.any(1)).sum()),arms=results)
