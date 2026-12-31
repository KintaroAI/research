"""F525. Recompute fixed reads and swap only the call decision."""
import numpy as np
import torch
from recsa_trigger_scores import verdict

ARMS=('Switch','Mass','Learned','Displaced')
PANELS=('ordinary','Lead','Gap')


def extract(raw,flag,target):
    dev=torch.device('cuda')
    sel=torch.as_tensor(flag,device=dev)
    t=torch.as_tensor(target,device=dev).reshape(-1,target.shape[-1])
    masses,probs,top=[],[],[]
    for start in range(0,len(t),128):
        s=slice(start,start+128)
        z=torch.as_tensor(raw.reshape(-1,2,10000)[s],device=dev).view(torch.bfloat16)
        p=z.double().softmax(-1)
        masses.append(p[:,0,sel].sum(1))
        probs.append(p.gather(2,t[s,None,:].expand(-1,2,-1)).log2())
        top.append(p.argmax(2))
    def result(x):
        return torch.cat(x).cpu().numpy().reshape(*target.shape[:-1],-1)
    return dict(mass=result(masses)[...,0],log=result(probs),first=result(top))


def hits(row,c,tgt,call):
    m=call.astype(int)
    log=np.take_along_axis(row[c+'_log'].reshape(384,2,2,2),m[:,:,None,None],2)[:,:,0]
    top=np.take_along_axis(row[c+'_first'],m[:,:,None],2)[:,:,0]
    strict=(log[:,0,0]>log[:,0,1])&(log[:,1,1]>log[:,1,0])
    return strict,top==tgt


def gates(mass,pred,a,b):
    return {'Switch':mass>=.1,'Mass':mass>a,'Learned':pred>b,
            'Displaced':np.roll(pred>b,len(pred)//2,axis=0)}


def summarize(r):
    a,b=(float(np.quantile(r['cal_'+s],.87)) for s in ['mass','learned'])
    tab={k:{} for k in ARMS}
    groups={}
    for c in ('Gap','Lead'):
        calls=gates(r[c+'_mass'],r[c+'_learned'],a,b)
        base,ref=hits(r,c,r['tgt'],np.full((384,2),c=='Gap'))
        assert (base.sum(),ref.all(1).sum())==((88,31) if c=='Gap' else (295,154))
        groups[c]={}
        for arm,call in calls.items():
            s,t=hits(r,c,r['tgt'],call)
            both=t.all(1)
            groups[c][arm]=s
            tab[arm][c]=dict(calls=int(call.sum()),pairs=int(s.sum()),both=int(both.sum()),
                      kept=int((s&base).sum()),kept_both=int((both&ref.all(1)).sum()),first=int(t.sum()))
    choices=gates(r['ordinary_mass'],r['ordinary_learned'],a,b)
    draws=np.random.default_rng(5211).integers(120,size=(5000,120))
    def interval(y,mask):
        v=(y*mask).sum(1)[draws].sum(1)/mask.sum(1)[draws].sum(1)
        return [float(y[mask].mean()),*np.quantile(v,[.025,.975]).tolist()]
    for arm,m in choices.items():
        log=r['ordinary_log']
        diff=(log[:,:,0]-log[:,:,1])*m
        top=np.where(m,r['ordinary_first'][:,:,1],r['ordinary_first'][:,:,0])
        pairs=[tab[arm][c] for c in ('Gap','Lead')]
        keep=all(s['kept']*10>=n*9 and s['kept_both']*10>=f*9
                 for s,n,f in zip(pairs,(88,295),(31,154)))
        full=interval(diff,np.ones_like(m))
        name=interval(diff,r['flag'][r['target']])
        tab[arm]['ordinary']=dict(calls=int(m.sum()),correct=int((top==r['target']).sum()),
            work=int(r['work'][m].sum()),overall=full,names=name,
            absent=interval(diff,r['absent']),tail=int((diff>2).sum()))
        tab[arm]['decision']=verdict(keep,m.mean(),full,name)
    assert tab['Switch']['Gap']['pairs']==52 and tab['Switch']['ordinary']['calls']==1000
    delta=groups['Gap']['Learned'].astype(int)-groups['Gap']['Mass']
    iid=np.random.default_rng(5252).integers(384,size=(5000,384))
    low,high=np.quantile(delta[iid].sum(1),[.025,.975])
    one,two=tab['Learned'],tab['Mass']
    ok=delta.sum()>=5 and one['Lead']['pairs']>=two['Lead']['pairs']-5
    ok=ok and one['ordinary']['calls']-two['ordinary']['calls']<=.02*15360
    tag=('success' if low>0 else 'inconclusive') if ok else 'negative'
    return dict(policies=tab,decision=one['decision'],gain=[int(delta.sum()),float(low),float(high)],
                comparison=tag,mass=a,learned=b)
