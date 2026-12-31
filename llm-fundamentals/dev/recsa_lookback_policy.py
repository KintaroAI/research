"""F563. Only local prices available before a block can influence a call."""
import numpy as np
from recsa_nested_mix import mix

TAGS=('Interrupted','Removed','Intact')
ARMS=('Always','History','Blind','Latest','Equal','Rotated','RotatedBlind')
LIMITS=dict(retain=0.,specific=0.,intactskips=.5,allskips=.2,rotation=.003,intact=-.005,removed=-.005)


def policy(visible,previous):
    earlier=np.concatenate((visible[:,:,None],previous[:,:,:-1]),axis=2)
    history=earlier.cumsum(2)
    h=history<4
    b=np.ones_like(h)
    b[:,:,1:]=previous[:,:,:-1].cumsum(2)<4
    def shift(x):
        return np.roll(x.reshape(-1,4),x.shape[1]//2,axis=0).reshape(x.shape)
    return dict(Always=np.ones_like(h),History=h,Blind=b,Latest=earlier<4,Equal=history<0,
                Rotated=shift(h),RotatedBlind=shift(b))


def local(f):
    short=mix(f['Local96'],f['Local32'],.5,32)[0]
    return mix(f['Local512'],short,.25,128)[0]


def issue(recent,short,tree,admit):
    y=recent.copy()
    where=admit.ravel()
    def restricted(x):
        return x.reshape(-1,32)[where]
    if where.any():
        y.reshape(-1,32)[where]=mix(restricted(short),restricted(tree),.5,32)[0]
    return mix(recent,y,.125,128)[0]


def decide(ci):
    if any(ci[k][0]<v for k,v in LIMITS.items()):
        return 'negative'
    if any(ci[k][1]<(0. if k=='rotation' else v) for k,v in LIMITS.items()) or ci['rotation'][1]==0:
        return 'inconclusive'
    return 'success'


def score(raw):
    calls={}
    costs={}
    table={}
    for k in TAGS:
        r=raw[k]
        calls[k]={a:r[a+'_calls'].mean(1) for a in ARMS}
        costs[k]={a:r[a].mean(1) for a in ('Local','Local512',*ARMS)}
        table[k]={}
        for a in ARMS:
            saved=r['Local']-r[a]
            assert saved.sum(1).min()>=np.log2(.875)-1.e-9
            assert (r[a]-r['Local512']).mean(1).max()<.005
            table[k][a]=dict(mean=float(costs[k][a].mean()),saving=float(saved.mean()),
                            count=int(r[a+'_calls'].sum()),harmed=int((saved.sum(1)<-1.e-9).sum()),
                            by_block=r[a+'_calls'].sum(0).tolist())
    x,y,z=(costs[k] for k in TAGS)
    idx=np.random.default_rng(5631).integers(1024,size=(5000,1024),dtype='i4')
    def estimate(x):
        pair=(x[:1024]+x[1024:])/2
        return [float(x.mean()),*np.percentile(pair[idx].mean(1),[2.5,97.5]).tolist()]
    def improvement(cost,a):
        return cost['Local']-cost[a]
    def margin(cost,a):
        return improvement(cost,a)-.85*improvement(cost,'Always')
    cases={}
    for a,rot in [('History','Rotated'),('Blind','RotatedBlind')]:
        allcalls=np.array([calls[k][a] for k in TAGS]).mean(0)
        change=dict(retain=margin(x,a),specific=margin(x,a)-margin(y,a),
                    intactskips=1-calls['Intact'][a],allskips=1-allcalls,rotation=x[rot]-x[a],
                    intact=z['Local512']-z[a],removed=y['Local512']-y[a])
        ci={k:estimate(v) for k,v in change.items()}
        cases[a]=dict(ci=ci,decision=decide(ci))
    return dict(cases=cases,table=table)
