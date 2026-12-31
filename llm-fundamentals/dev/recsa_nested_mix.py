"""F556. Every trust update follows its forecast. Operate in log2 space."""
import numpy as np


def mix(a,b,p,horizon):
    cost=np.stack([a,b],-1).reshape(-1,horizon,2)
    prior=np.array([1.-p,p])
    w=np.broadcast_to(np.log2(prior),cost[:,0].shape)
    weights=[]
    loss=[]
    for token in cost.transpose(1,0,2):
        weights.append(np.exp2(w[:,1]))
        likelihood=w-token
        scale=np.logaddexp2(*likelihood.T)
        loss.append(-scale)
        w=likelihood-scale[:,None]
    total=np.stack(loss,axis=1)
    margin=total.sum(1)[:,None]-cost.sum(1)
    assert (margin.max(0)<=-np.log2(prior)+1e-9).all()
    return total.reshape(a.shape),np.stack(weights,axis=1).reshape(a.shape)


def build(f):
    out={}
    def store(k,a,b,p,n):
        out[k],out[k+'_w']=mix(a,b,p,n)
        return out[k]
    local=store('Local',f['Local512'],f['Local96'],.25,128)
    read=store('Read',f['Local96'],f['Tree'],.50,32)
    store('Nested',local,read,.25,128)
    store('Smaller',local,read,.125,128)
    store('Flat',local,f['Tree'],.25,128)
    for name,base,n in [('Far','Far',32),('Adjacent','Adjacent',32),('Short','Local32',32),
                        ('Carry','Tree',128)]:
        x=store(name+'Inner',f['Local96'],f[base],.50,n)
        store(name,local,x,.25,128)
    return out


def decision(c):
    targets=dict(gain=.020,far=.010,adjacent=.010,specific=.010,removed=-.005,intact=-.005)
    if any(c[k][0]<v for k,v in targets.items()):
        return 'negative'
    for k,v in targets.items():
        if (v>0 and c[k][1]<=0) or (v<0 and c[k][1]<v):
            return 'inconclusive'
    return 'success'


def summary(panel,raw):
    loss={}
    rows={}
    for tag,r in raw.items():
        scores={k:x for k,x in r.items() if not k.endswith('_w')}
        loss[tag]={k:x.mean(1) for k,x in scores.items()}
        gains=r['Local']-r['Nested']
        rows[tag]=dict(cost={k:float(v.mean()) for k,v in scores.items()},
                       harmed=int((gains.sum(1)<0).sum()),peak=float(-gains.min()),
                       worst=float(-gains.sum(1).min()),
                       weight=[float(r['Nested_w'][:,i].mean()) for i in (0,31,32,64,96,127)])
    ii=loss['Interrupted']
    def vs(k):
        return ii[k]-ii['Nested']
    def delta(tag):
        return loss[tag]['Local']-loss[tag]['Nested']
    differences=dict(gain=vs('Local'),far=vs('Far'),adjacent=vs('Adjacent'),
                     specific=vs('Local')-delta('Removed'),intact=delta('Intact'),
                     removed=delta('Removed'),refresh=vs('Carry'),short=vs('Short'),
                     safety=panel['Intact']['Local512'].mean(1)-loss['Intact']['Nested'])
    idx=np.random.default_rng(5561).integers(2048,size=(5000,2048),dtype='i4')
    ci={k:[float(x.mean()),*np.percentile(x[idx].mean(1),[2.5,97.5]).tolist()]
        for k,x in differences.items()}
    s=ci['safety']
    f=ci['refresh']
    return dict(ci=ci,summary=rows,decision=decision(ci),inputs=4*(543+127+191),projections=384,
                safety='negative' if s[0]<-.005 else 'inconclusive' if s[1]<-.005 else 'success',
                refresh='negative' if f[0]<.005 else 'inconclusive' if f[1]<=0 else 'success')
