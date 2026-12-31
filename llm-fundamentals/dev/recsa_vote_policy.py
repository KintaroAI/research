"""F560. Four small ranked lists. No content, source boundary or outcome enters."""
import numpy as np
from recsa_nested_mix import mix

ARMS=('First','Cluster','Trail','Wrong','Carry')


def vote(hits,arm):
    assert arm in ARMS and hits.shape[1:]==(4,8)
    if arm=='First':
        return hits[:,:,0].copy(),0
    step=0
    choice=[]
    history=np.roll(hits,len(hits)//2,axis=0) if arm=='Wrong' else hits
    for t in range(4):
        addresses=[hits[:,t]]
        weights=[np.full(8,8)]
        if arm!='Cluster':
            width=1 if arm=='Carry' else 8
            for back in range(1,t+1):
                addresses.append(history[:,t-back,:width])
                weights.append(np.full(width,8>>back))
        rows=np.concatenate(addresses,axis=1).astype('i4')
        neighbors=np.abs(rows[:,:,None]-rows[:,None,:])<=96
        score=np.einsum('bxy,y->bx',neighbors,np.concatenate(weights))
        selected=rows[np.arange(len(hits)),score.argmax(1)]
        step+=rows.shape[1]**2
        choice.append(selected)
    return np.stack(choice,1),step


def issue(local,short,opened):
    read=mix(short,opened,.5,32)[0]
    return mix(local,read,.125,128)[0]


def limits(primary):
    d=dict(gain=.005,specific=.005,removed=-.005,intact=-.005)
    if primary:
        d.update(cluster=.002,wrong=.002)
    return d


def decide(c,primary):
    tests=limits(primary)
    if any(c[k][0]<f for k,f in tests.items()):
        return 'negative'
    if any(c[k][1]<=0 if f>0 else c[k][1]<f for k,f in tests.items()):
        return 'inconclusive'
    return 'success'


def score(raw,source):
    loss={}
    summary={}
    for tag,f in raw.items():
        loss[tag]={k:f[k].mean(1) for k in (*ARMS,'Local512')}
        summary[tag]={}
        for arm in ARMS:
            extra=f[arm]-f['Local512']
            assert extra.sum(1).max()<-np.log2(.75*.875)+1.e-9
            row=dict(cost=float(f[arm].mean()),pairs=int(f[arm+'_steps']),
                     changed=int((f[arm+'_address']!=f['First_address']).sum()),
                     harmed=int((extra.sum(1)>0).sum()),peak=float(extra.max()))
            if tag=='Interrupted':
                start=np.clip(f[arm+'_address']//8*8-60,0,15616)
                seen=(start<source[:,1,None])&(start+128>source[:,0,None])
                row.update(overlap=int(seen.sum()),first=seen.sum(0).tolist(),
                           stories=int(seen.any(1).sum()))
            summary[tag][arm]=row
    x,y,z=(loss[g] for g in ('Interrupted','Removed','Intact'))
    idx=np.random.default_rng(5601).integers(2048,size=(5000,2048),dtype='i4')
    ci={}
    status={}
    for k in ARMS[1:]:
        gain=x['First']-x[k]
        delta=dict(gain=gain,specific=gain-(y['First']-y[k]),intact=z['Local512']-z[k],
                   removed=y['Local512']-y[k],cluster=x['Cluster']-x[k],wrong=x['Wrong']-x[k])
        ci[k]={n:[float(v.mean()),*np.percentile(v[idx].mean(1),[2.5,97.5]).tolist()]
               for n,v in delta.items()}
        if k in ('Trail','Cluster'):
            status[k]=decide(ci[k],k=='Trail')
    return dict(summary=summary,ci=ci,decision=status)
