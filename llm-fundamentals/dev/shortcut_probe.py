"""F361. Estimate a parent search key without running the tree decoder."""
import numpy as np
import torch
from torch.nn import functional as F

ARMS=('Shuffled','Shortcut')
STEPS=4096


def schedule(count):
    offsets=np.random.default_rng(3611).choice(count//64,131072,replace=False)
    rng=np.random.default_rng(3612)
    passes=np.stack([rng.permutation(len(offsets)) for _ in range(8)])
    assert len(np.unique(offsets))==len(offsets)
    assert (np.sort(passes,axis=1)==np.arange(len(offsets))).all()
    return offsets*64,passes.reshape(STEPS,256)


def loss(head,batch,k):
    assert k in ARMS
    target=batch[:,512:].float().detach()
    if k=='Shuffled':target=target.roll(-1,0)
    out=head(batch[:,:512].float())
    return (1-F.cosine_similarity(out.float(),target,dim=-1).mean(),)


def stop(checks):
    return all(checks[str(i)]<checks['direct']-.05 for i in (1024,2048))


def unit(x):
    x=x.astype('f8')
    n=np.linalg.norm(x,axis=-1,keepdims=True)
    assert np.isfinite(n).all() and n.min()>1e-8
    return x/n


def search(queries,keys):
    assert len(queries)==4*len(keys) and len(keys)%1024==0
    q=unit(queries).reshape(-1,4096,128)
    k=unit(keys).reshape(-1,1024,128)
    leaders,ties=[],[]
    for a,b in zip(q,k,strict=True):
        sim=a@b.T
        idx=np.argsort(-sim,kind='stable',axis=1)[:,:10]
        leaders.append(idx.astype('<u2'))
        ties.append((sim==sim.max(1,keepdims=True)).sum(1)>1)
    return np.vstack(leaders).reshape(-1,4,10),np.concatenate(ties)


def summarize(ids,ties):
    matches=ids==(np.arange(len(ids))%1024)[:,None,None]
    top=matches[:,:,0]
    return (dict(first=float(top.mean()),ten=float(matches.any(2).mean()),
                 positions=top.mean(0).tolist(),ties=int(ties.sum())),top.mean(1))


def estimate(x):
    rng=np.random.default_rng(3613)
    means=np.concatenate([x[rng.integers(len(x),size=(100,len(x)),dtype='i4')].mean(1) for i in range(50)])
    return dict(mean=float(x.mean()),ci95=np.quantile(means,[.025,.975]).tolist())


def rule(signal,captured,gap,low):
    if signal<.05 or captured<.5*signal or gap<=0:return 'negative'
    return 'success' if low>0 else 'inconclusive'


def judge(top,group):
    comparisons={k:estimate(top['Shortcut']-top[k]) for k in ('Direct','Shuffled')}
    opportunity=estimate(top['Reopen']-top['Direct'])
    result=rule(opportunity['mean'],comparisons['Direct']['mean'],
                min(t['mean'] for t in comparisons.values()),
                min(t['ci95'][0] for t in comparisons.values()))
    v=group['Shortcut']
    better=v['purity']-max(group[k]['purity'] for k in ('Direct','Shuffled'))
    word=v['purity']>=.35 and better>=.05 and v['hit']>=.375 and v['purity']>v['q99']
    return dict(decision=result,opportunity=opportunity,gaps=comparisons,word=bool(word))


def controls():
    x=np.eye(4)
    a=torch.from_numpy(np.tile(x,(1,128))).float()
    b=a[:,:128]
    m=torch.nn.Linear(512,128,bias=False)
    with torch.no_grad():m.weight.copy_(torch.eye(128,512))
    batch=torch.cat([a,b],dim=1)
    assert loss(m,batch,'Shuffled')[0]>.99 and loss(m,batch,'Shortcut')[0]<1e-5
    assert stop(dict(direct=.9,**{'1024':.8,'2048':.849}))
    assert not stop(dict(direct=.9,**{'1024':.8,'2048':.86}))
    good=[.08,.04,.01,.01]
    assert rule(*good)=='success'
    for j in range(4):
        d=good.copy()
        d[j]-=.04
        assert rule(*d)==('negative' if j<3 else 'inconclusive')
    h=np.random.default_rng(3614).normal(size=(1024,128))
    for k,expected in ((h,1.),(np.roll(h,1,0),0.)):
        ids,ties=search(h.repeat(4,axis=0),k)
        assert not ties.any() and summarize(ids,ties)[0]['first']==expected
    ids,ties=search(np.ones((4096,128)),np.ones_like(h))
    assert ties.all() and np.all(ids==np.arange(10))
