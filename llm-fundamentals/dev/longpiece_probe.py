"""F371. A transition crosses the right child of A and the left child of B."""
import numpy as np
import ordering_probe as task

METHODS=('Original','Direct','Reopen','Reencode','Displaced')


def prepare(windows,perm,gap):
    pos=32+(32+gap)*perm.astype(int)
    ids=windows[np.arange(len(perm))[:,None,None],pos[:,:,None]+np.arange(32)]
    return dict(perm=perm,ids=ids)


def crossing(f,b,y,children,displace=False):
    # Inputs have shape [story, piece, number of children, 512].
    num=2 if children else 1
    assert f.shape==b.shape==y.shape and f.shape[1:3]==(4,num)
    if displace:f,b=np.roll(f,1,0),np.roll(b,1,0)
    def sim(x,z):return np.einsum('nid,njd->nij',x,z,dtype=np.float64)
    return sim(f[:,:,-1],y[:,:,0])+sim(y[:,:,-1],b[:,:,0])


def rule(original,lead,whole,margin,delta,low,lower):
    if original<.4 or lead<.20-1e-12 or whole<.9:return 'inconclusive'
    if margin<-.05-1e-12 or delta<.1-1e-12:return 'negative'
    return 'success' if low>-.05 and lower>0 else 'inconclusive'


def measure(a):
    equal=a['ids']==a['read']
    intact=equal.all((1,2))
    assert intact.any()
    recovery=dict(token=float(equal.mean()),pieces=float(equal.all(2).mean()),intact=int(intact.sum()))
    methods,results={},{}
    for k in METHODS:
        methods[k],results[k]=task.score(a[k],a['perm'])
        methods[k]['intact']=int(results[k][intact].sum())
    tests={}
    for k in ('Reopen','Reencode'):
        one,two=[task.interval(results[k].astype(float)-results[name]) for name in ('Original','Direct')]
        original=results['Original'].mean()
        verdict=rule(original,original-results['Displaced'].mean(),recovery['pieces'],
                     one['mean'],two['mean'],one['ci95'][0],two['ci95'][0])
        tests[k]=dict(decision=verdict,original=one,direct=two)
    return dict(recovery=recovery,methods=methods,tests=tests)


def controls():
    task.controls()
    d=np.random.default_rng(371)
    f,b,y=[d.normal(size=(3,4,2,11)) for _ in range(3)]
    for paired in (True,False):
        x,z,v=[u if paired else u[:,:,:1] for u in (f,b,y)]
        for shift in (False,True):
            scores=crossing(x,z,v,paired,shift)
            for k,i,j in np.ndindex(3,4,4):
                exp=x[k-int(shift),i,-1]@v[k,j,0]+z[k-int(shift),j,0]@v[k,i,-1]
                assert abs(exp-scores[k,i,j])<1e-10
    args=[.4,.2,.9,-.05,.1,-.049,.01]
    assert rule(*args)=='success'
    for i in range(len(args)):
        a=args.copy()
        a[i]-=.02
        assert rule(*a)==('negative' if i in (3,4) else 'inconclusive')
