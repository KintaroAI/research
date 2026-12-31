"""F483. Keep a second live forecast only above a calibrated evidence threshold."""
import numpy as np

N = 3072
Q = 768
POLICIES = ('Soft','Silent','Recalibrated','Selective','Hard','Reversed')
CONDITIONS = ('Present','Missing')


def calibrate(gap):
    assert gap.shape==(6,1536) and np.isfinite(gap).all()
    return float(np.sort(gap.max(0))[-16])


def assignment(kind,gap,old,new):
    assert kind in POLICIES and gap.shape==(N,)
    accepted = gap>(old if kind in ('Soft','Silent') else new)
    if kind=='Reversed':
        accepted = np.roll(accepted.reshape(-1,Q),Q//2,axis=1).ravel()
    return np.where(accepted,1. if kind=='Hard' else .75,.0625 if kind in ('Soft','Recalibrated') else 0.)


def read(a,b,prior):
    assert a.shape==b.shape and prior.shape==a.shape[:1]
    w = np.empty_like(a,dtype='f8')
    cost = np.empty_like(w)
    # Compute the posterior at each step from previous targets only.
    with np.errstate(divide='ignore'):
        x,y = np.log2(1-prior),np.log2(prior)
    for t in range(a.shape[1]):
        w[:,t] = np.exp2(y)
        x,y = x-a[:,t],y-b[:,t]
        z = np.logaddexp2(x,y)
        cost[:,t] = -z
        x,y = x-z,y-z
    assert np.isfinite(cost).all() and np.isfinite(w).all()
    high = prior>=.75
    work = 760+(prior<1)*63+(prior>0)*127
    return dict(Prior=prior,High=high,Positions=work,Cost=cost,Weight=w,Gain=(a-cost).mean(1))


def summarize(data,correct):
    gain,high = data['Gain'],data['High']
    wrong = high & ~correct
    def detail(d):
        if len(d)==0:
            return dict(n=0)
        return dict(n=len(d),gain=float(d.mean()),worst=float(-32*d.min()),
                    harmed=int((-32*d>1e-10).sum()))
    return dict(**detail(gain),high=int(high.sum()),wrong=detail(gain[wrong]),
                positions=int(data['Positions'].sum()),zero=int((data['Prior']==0).sum()))


def margins(d):
    both = d['PresentSelectiveGain']
    absent = d['MissingSelectiveGain']
    return dict(saved=both, retained=both-.9*d['PresentSoftGain'],
                assignments=both-d['PresentReversedGain'],missing=absent,
                permissions=d['MissingSelectiveHigh'].astype('f8'),
                harmed=(-32*absent>1e-10).astype('f8'))


def bootstrap(d):
    values = margins(d)
    x = np.column_stack(list(values.values()))
    rng = np.random.default_rng(4831)
    estimates = []
    for _ in range(100):
        ids = rng.integers(Q,size=(50,4,Q))+Q*np.arange(4)[None,:,None]
        estimates.append(x[ids].mean(axis=(1,2)))
    ci = np.percentile(np.vstack(estimates),[2.5,97.5],axis=0)
    return dict(zip(values,np.vstack([x.mean(0),ci]).T.tolist(),strict=True))


def judge(ci,bound):
    def decision(point,clear):
        return 'negative' if not point else 'success' if clear else 'inconclusive'
    ok = (bound<=2+1.e-10 and ci['retained'][0]>=0 and ci['permissions'][0]<=.03 and
          ci['harmed'][0]<=.03 and ci['missing'][0]>=-.002)
    secure = ci['retained'][1]>0 and ci['permissions'][2]<=.03 and ci['missing'][1]>=-.002
    return dict(transfer=decision(ok,secure),
                assignment=decision(ci['assignments'][0]>=.03,ci['assignments'][1]>0))
