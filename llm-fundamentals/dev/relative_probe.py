"""F354. Joint two-choice assignment, target-only controls and preserved skills."""
import numpy as np
import twoside_probe as prior
from direction_probe import choose,interval
from breadth_probe import delta
from sibling_probe import estimate


def margins(pred,flip,bank):
    p,f,y=[q.astype('f8').reshape(-1,4,512) for q in (pred,flip,bank)]
    return (p-f)[:,1:3],y[:,[0,3]]-y[:,[2,1]]


def assign(diff,candidates,keep):
    pos=np.flatnonzero(keep)
    assert len(pos)>1
    def form(x):
        return choose((x*candidates).sum(-1))
    displaced=np.zeros_like(diff)
    displaced[pos]=diff[np.roll(pos,-1)]
    omit=(diff[pos].sum(0)-diff)/(len(pos)-1)
    return dict(relative=form(diff),displaced=form(displaced),mean=form(omit))


def rule(mean,smallest,lead,lower):
    if mean<.6 or smallest<.55 or lead<=0:return 'negative'
    return 'success' if lower>0 else 'inconclusive'


def report(d,keep):
    rows={}
    for k,a in d.items():
        h=a['relative']
        same=(~a['flips'])&(a['ties']==0)&keep[:,None]
        rows[k]=dict(scores={j:interval(x,keep) for j,x in a.items()},
            position=[interval(h[:,j:j+1],keep) for j in (0,1)],
            held=dict(n=int(same.sum()),correct=float(h[same].sum())))
    decisions={}
    for k,random in [('Ordered','Coin'),('Split','Noise')]:
        a=d[k]
        gaps={name:interval(a['relative']-x,keep) for name,x in
            [(j,a[j]) for j in ('balanced','displaced','mean')]+[(random,d[random]['relative'])]}
        t=rows[k]
        decisions[k]=dict(gaps=gaps,decision=rule(t['scores']['relative']['estimate'],
            min(v['estimate'] for v in t['position']),min(v['estimate'] for v in gaps.values()),
            min(v['ci95'][0] for v in gaps.values())))
    return dict(assignment=rows,tests=decisions,decision=decisions['Ordered']['decision'])


def judge(views,keep,d,hits,exact):
    result=report(d,keep)
    gaps={k:interval(d['Split']['balanced']-a['balanced'],keep)
          for k,a in d.items() if k not in ('Split','Coin')}
    v=result['assignment']['Split']['scores']
    smallest=min(v[j]['estimate'] for j in ('original','reversed','left','right'))
    change={j:delta(views['Split'][j]['intact'],views['Ordered'][j]['intact']) for j in ('f313','f328')}
    for j,t in [('exact',exact),('forecast',hits)]:change[j]=estimate(t['Split']-t['Ordered'])
    result['independent']=dict(gaps=gaps,change=change,**prior.verdict(v['balanced']['estimate'],
        v['both']['estimate'],smallest,min(g['estimate'] for g in gaps.values()),
        min(g['ci95'][0] for g in gaps.values()),float(exact['Split'].mean()),
        min(q['estimate'] for q in change.values())))
    return result


def controls():
    d=np.tile(np.eye(4)[None,:2],(8,1,1))
    keep=np.array([True,False]*4)
    z=assign(d,d,keep)
    assert all((a[keep]==1).all() for a in z.values())
    d[::4]*=-1
    y=assign(d,d,keep)
    assert y['relative'][keep].min()==1 and not y['displaced'][keep].any()
    assert not y['mean'][keep].any()
    assert assign(d-d,d,keep)['relative'].min()==.5
    x=np.eye(512)[:32].reshape(8,4,512)
    p,f=x[:,[1,0,3,2]],x[:,[1,2,1,2]]
    q=10*x[:,[1,2,3,2]]
    for v in (0,q):
        a,b=margins(p+v,f+v,x)
        assert assign(a,b,keep)['relative'].min()==1
        assert assign(-a,b,keep)['relative'].max()==0
    good=[.6,.55,.01,.01]
    assert rule(*good)=='success'
    for i in range(4):
        u=good.copy()
        u[i]-=.01
        assert rule(*u)==('negative' if i<3 else 'inconclusive')
