"""F294. Commit a ranking before scoring. Expected metrics integrate over tied subsets."""
from functools import lru_cache
import numpy as np

MASK = (np.arange(16)[:,None] >> np.arange(4))%2
TOL = 1e-9
STARTS = {'Root':(256,4),'Halves':(128,2)}


def priorities(top,entropy):
    """Only the coarse decoder's two uncertainty fields are available here."""
    assert top.shape==entropy.shape==(len(top),256)
    a = (1-top).reshape(-1,4,64).sum(2)
    b = entropy.reshape(-1,4,64).sum(2)
    return np.stack((a,b))


def weights(priority,k):
    """Integrate uniformly over all k-subsets within tolerance of the last opening."""
    assert priority.shape==(len(priority),4) and np.isfinite(priority).all()
    ok = MASK.sum(1)==k
    if not k:
        return np.repeat(ok[None],len(priority),axis=0).astype('f8')
    cutoff = np.sort(priority,axis=1)[:,-k,None,None]
    x = priority[:,None,:]
    valid = np.where(MASK[None],x>=cutoff-TOL,x<=cutoff+TOL).all(2)&ok[None]
    assert valid.any(1).all()
    return valid/valid.sum(1,keepdims=True)


def counts(pred,ids):
    hit = (pred==ids).reshape(-1,4,64)
    return dict(token=hit.sum(2)/256,leaf=hit.reshape(-1,4,8,8).all(3).sum(2)/32,
                quarter=hit.all(2)/4)


def complete(pred,ids):
    values = {k:v.sum(1) for k,v in counts(pred,ids).items()}
    values['block'] = (values['token']==1).astype(float)
    return {k:float(v.mean()) for k,v in values.items()},values['token']


def outcomes(before,after,ids):
    base,opened = counts(before,ids),counts(after,ids)
    choices = {k:v@(1-MASK.T)+opened[k]@MASK.T for k,v in base.items()}
    choices['block'] = choices['token']==1
    for name,mask in [('gained',(before!=ids)&(after==ids)),('lost',(before==ids)&(after!=ids))]:
        choices[name] = mask.reshape(-1,4,64).sum(2)@MASK.T
    return choices


def frontiers(pred):
    a,b,c,d = [pred[str(k)].reshape(-1,4,64) for k in (256,128,64,32)]
    def mixed(keep):
        return np.where(np.asarray(keep)[None,:,None],b,c)
    return {1:{'Root':a},2:{'Halves':b},3:{'Left128':mixed([1,1,0,0]),'Right128':mixed([0,0,1,1])},
            4:{'Four64':c},5:{'Split'+str(i):np.where((np.arange(4)==i)[None,:,None],d,c)
                              for i in range(4)}}


@lru_cache(maxsize=2)
def draws(n):
    return np.random.default_rng(2791).integers(n,size=(5000,n))


def interval(x):
    return dict(estimate=float(x.mean()),ci95=np.quantile(x[draws(len(x))].mean(1),[.025,.975]).tolist())


def diagnostics(pred,after,ids,top,scores):
    error = (pred!=ids).reshape(-1,4,64).sum(2)
    net = error-(after!=ids).reshape(-1,4,64).sum(2)
    def corr(a,b):
        x,y = a-a.mean(),b-b.mean()
        denom = np.linalg.norm(x)*np.linalg.norm(y)
        return float(np.vdot(x,y)/denom) if denom else None
    bins = np.minimum((top*10).astype(int),9)
    calibration = []
    for j in range(10):
        mask = bins==j
        if mask.any():
            calibration.append(dict(bin=j,n=int(mask.sum()),prob=float(top[mask].mean()),
                                    observed=float((pred[mask]==ids[mask]).mean())))
    return dict(expected=scores[0].mean(0).tolist(),observed=error.mean(0).tolist(),
                entropy=scores[1].mean(0).tolist(),net=net.mean(0).tolist(),
                mistake_corr=corr(scores[0],error),gain_corr=corr(scores[0],net),
                entropy_corr=corr(scores[1],net),calibration=calibration)


def budget(base,after,ids,scores,k,cost,static):
    masks = np.flatnonzero(MASK.sum(1)==k)
    n = len(ids)
    values = outcomes(base,after,ids)
    damaged = outcomes(base,np.roll(after,n//2,axis=0),ids)
    gain = ((after==ids).astype(int)-(base==ids)).reshape(n,4,64).sum(2)
    ranked = dict(Probability=scores[0],Entropy=scores[1],Easy=-scores[0],Oracle=gain,
                  Uniform=np.zeros_like(gain),Shift=np.roll(scores[0],n//2,axis=0),Donor=scores[0])
    measures,per = {},{}
    def add(name,w,source):
        means = {z:(v*w).sum(1) for z,v in source.items()}
        per[name] = means['token']
        measures[name] = dict(**{z:float(v.mean()) for z,v in means.items()},
                              opened=(w@MASK).mean(0).tolist(),
                              tied=float(((w>0).sum(1)>1).mean()))
    for name,p in ranked.items():
        add(name,weights(p,k),damaged if name=='Donor' else values)
    for index in masks:
        add('Fixed'+str(index),np.broadcast_to(np.arange(16)==index,(n,16)),values)
    selected = per['Probability']
    compared = {j:interval(selected-v) for j,v in per.items() if j!='Probability'}
    compared['Stop'] = interval(selected-values['token'][:,0])
    equal = {j:interval(selected-v) for j,v in static.items()}
    denominator = (per['Oracle']-per['Uniform']).mean()
    share = float((selected-per['Uniform']).mean()/denominator) if denominator>1e-12 else None
    return dict(packets=cost,bytes=cost*1024,policies=measures,paired=compared,frontier=equal,
                oracle_fraction=share,beats_static=all(a['ci95'][0]>0 for a in equal.values()))


def summarize(trace,ids):
    static,per = {},{}
    for packets,plans in frontiers(trace).items():
        per[packets] = {}
        for key,pred in plans.items():
            row,per[packets][key] = complete(pred.reshape(-1,256),ids)
            static[key] = dict(**row,packets=packets,bytes=packets*1024)
    report = {}
    for name,(width,limit) in STARTS.items():
        base,after = trace[str(width)],trace['64']
        scores = trace[name+'Scores']
        info = diagnostics(base,after,ids,trace[name+'Top'],scores)
        budgets = {}
        for k in range(limit+1):
            size = 256//width+k
            budgets[str(k)] = budget(base,after,ids,scores,k,size,per[size])
        report[name] = dict(diagnostics=info,budgets=budgets)
    primary = report['Root']['budgets']['1']['paired']
    checks = {k:primary[k]['ci95'][0]>0 for k in ('Uniform','Fixed1','Fixed2','Fixed4','Fixed8','Shift','Stop')}
    checks['size'] = primary['Uniform']['estimate']>=.01
    storage = dict(raw14=448,raw16=512,adaptive=5120,halves=6144,comparison=15360)
    return dict(static=static,starts=report,storage=storage,checks=checks,
                decision='success' if all(checks.values()) else 'negative')
