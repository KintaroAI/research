"""F364. Ask whether coordinate drift or failed copying explains the search loss."""
import numpy as np
from shortcut_probe import unit,estimate


def details(ids,read):
    ok=ids==read
    return dict(token=float(ok.mean()),piece=float(ok.reshape(-1,16).all(1).mean()),
                intact=int(ok.all(1).sum()),records=len(ok))


def similarity(sets,read,ids):
    ok=(ids==read).reshape(-1,16).all(1)
    a=unit(sets['Original'])
    def score(b):
        v=(a*unit(b)).sum(1)
        def part(mask):
            return float(v[mask].mean()) if mask.any() else None
        return dict(mean=float(v.mean()),intact=part(ok),damaged=part(~ok))
    return {k:score(b) for k,b in sets.items() if k!='Original'}


def subsets(wins,intact):
    def sub(mask):return dict(n=int(mask.sum()),hits=int(np.rint(4*wins[mask].sum())))
    return dict(intact=sub(intact),damaged=sub(~intact))


def rule(captured,opportunity,threshold,margin,lower,n,match):
    if opportunity<=0 or captured<threshold*opportunity or margin<=0:return 'negative'
    if n<1024 or not match:return 'negative'
    return 'success' if lower>0 else 'inconclusive'


def judge(top,correct,match):
    gap=top['Original']-top['Reopen']
    def compare(k,threshold,controls,n,check):
        improvement=estimate(top[k]-top['Reopen'])
        differences={j:estimate(top[k]-top[j]) for j in controls}
        answer=rule(improvement['mean'],gap.mean(),threshold,min(d['mean'] for d in differences.values()),
            min(d['ci95'][0] for d in differences.values()),n,check)
        return dict(decision=answer,improvement=improvement,differences=differences)
    primary=compare('Reencode',.8,['Reopen'],int(correct.sum()),match)
    training=compare('Source',.5,['Wrong','Shortcut'],len(correct),True)
    return dict(gap=estimate(gap),primary=primary,secondary=training,decision=primary['decision'])


def controls():
    args=[.4,.5,.8,.01,.01,1024,True]
    assert rule(*args)=='success'
    for i in range(7):
        bad=args.copy()
        bad[i]+=.05 if i in (1,2) else -1
        assert rule(*bad)==('inconclusive' if i==4 else 'negative')
    ids=np.arange(256).reshape(4,64)
    read=ids.copy()
    read[1,8]+=1
    read[2,24]+=1
    assert details(ids,read)==dict(token=254/256,piece=14/16,intact=2,records=4)
    x=np.ones((16,8))
    z=similarity(dict(Original=x,Donor=-x),read,ids)
    assert abs(z['Donor']['damaged']+1)<1.e-10
    assert similarity(dict(Original=x,Reopen=x),ids,ids)['Reopen']['damaged'] is None
    t=subsets(np.array([1,.25,.5,.75]),(ids==read).all(1))
    assert t['intact']['hits']==7 and t['damaged']['hits']==3
