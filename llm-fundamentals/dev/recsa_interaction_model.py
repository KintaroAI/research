"""F545. Shared per-pair comparators with three alternative input sets."""
import numpy as np
import torch
from torch import nn
from torch.nn.functional import cross_entropy
from subword_common import digest,cosine

ARMS={'Combine':slice(None),'Signal':slice(4),'Words':slice(4,None)}
STEPS=(0,192,768,1536,3072)


def order():
    rng=np.random.default_rng(5452)
    return np.stack([rng.permutation(49152) for _ in range(16)]).reshape(3072,256).astype('i4')


def fresh(arm):
    torch.manual_seed(5453)
    d=len(list(range(20))[ARMS[arm]])
    return nn.Sequential(nn.Linear(d,32),nn.GELU(),nn.Linear(32,1)).cuda()


def inputs(a):
    mean=a['mean']=a['Train_x'].mean((0,1),dtype='f8')
    sd=a['sd']=a['Train_x'].std((0,1),dtype='f8')
    assert (sd>1e-5).all()
    data={}
    a['batch']=order()
    for label in ('Train','Val'):
        data[label]=(torch.as_tensor((a[label+'_x']-mean)/sd,device='cuda',dtype=torch.float32),
                     torch.as_tensor(a[label+'_y'],device='cuda',dtype=torch.long))
    return data


def score(net,arm,x):
    return net(x[:,:,ARMS[arm]]).squeeze(-1)


def step(net,arm,opt,data,ids,lr):
    opt.param_groups[0]['lr']=float(lr)
    opt.zero_grad(set_to_none=True)
    x,y=data
    loss=cross_entropy(score(net,arm,x[ids]),y[ids])
    loss.backward()
    norm=nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return torch.stack([loss.detach(),norm])


def fit(arm,a,data,out,verify):
    net=fresh(arm)
    opt=torch.optim.AdamW(net.parameters(),.003,weight_decay=.01,fused=True)
    ids=torch.as_tensor(a['batch'],device='cuda',dtype=torch.long)
    trace=[]
    vals=[]
    hashes={}
    rates=cosine(3072,96,.003)
    for j in range(3073):
        if j and not verify:
            trace.append(step(net,arm,opt,data['Train'],ids[j-1],rates[j-1]))
        if j in STEPS:
            path=out/f'{arm}-{j}.pt'
            if verify:
                net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            else:
                assert not path.exists()
                torch.save(net.state_dict(),path)
            hashes[str(j)]=digest(path)
            with torch.no_grad():
                x,y=data['Val']
                z=score(net,arm,x)
                val=float(cross_entropy(z,y))
                assert np.isfinite(val) and (j!=768 or val<=np.log(16)+.05)
                vals.append(val)
                print(arm,j,'val',round(val,5),'first',int((z.argmax(1)==y).sum()),flush=True)
    file=out/f'{arm}.npy'
    if not verify:
        np.save(file,torch.stack(trace).cpu().numpy())
    stats=np.load(file)
    assert stats.shape==(3072,2) and np.isfinite(stats).all()
    best=STEPS[1+int(np.argmin(vals[1:]))]
    net.load_state_dict(torch.load(out/f'{arm}-{best}.pt',map_location='cpu',weights_only=True))
    return net.eval().cpu().double(),dict(best=best,val=vals,trace=digest(file),hashes=hashes)


@torch.no_grad()
def rank(nets,train,raw):
    for label in ('Fold','Rare'):
        for b in range(2):
            p=f'{label}_{b}_'
            orig=raw[p+'x']
            scores=dict(Cosine=orig[:,:,0].astype(float),Overlap=orig[:,:,11]+orig[:,:,19])
            for k in (*ARMS,'Exchange'):
                arm='Combine' if k=='Exchange' else k
                x=raw[p+('wrong' if k=='Exchange' else 'x')]
                value=torch.as_tensor((x-train['mean'])/train['sd'])
                scores[k]=score(nets[arm],arm,value).numpy()
            for name,s in scores.items():
                ids=np.argsort(-s,axis=1,kind='stable')
                raw[p+name]=np.take_along_axis(raw[p+'ids'],ids,axis=1)
                raw[p+name+'_logit']=s


def verdict(values,limits):
    if any(x[0]<n for x,n in zip(values,limits,strict=True)):
        return 'negative'
    return 'success' if min(x[1] for x in values)>0 else 'inconclusive'


def measures(raw):
    rng=np.random.default_rng(5454)
    idx=rng.integers(1536,size=(5000,3072),dtype='i4')
    idx[:,1536:]+=1536
    out={}
    for label in ('Fold','Rare'):
        methods={}
        for name in ('Reference','Cosine','Overlap',*ARMS,'Exchange'):
            ranks=np.zeros(3072,int)
            for b in (0,1):
                p=f'{label}_{b}_'
                truth=raw[p+'truth']
                valid=truth>=0
                query=raw[p+'ask'][valid]
                hits=raw[p+name][valid]==truth[valid,None]
                ranks[query]=np.where(hits.any(1),1+hits.argmax(1),17)
            assert ranks.min()>=1
            methods[name]=ranks[:,None]<=[1,2,8,16]
        def gain(method,j):
            d=methods['Combine'][:,j].astype('i2')-methods[method][:,j].astype('i2')
            return [int(d.sum()),*np.quantile(d[idx].sum(1),[.025,.975]).tolist(),
                    int((d>0).sum()),int((d<0).sum())]
        stats=[gain('Reference',0),gain('Reference',1),*[gain(k,0) for k in ('Signal','Overlap','Exchange')]]
        totals={k:m.sum(0).tolist() for k,m in methods.items()}
        assert len(set(v[-1] for v in totals.values()))==1
        assert totals['Reference'][0 if label=='Fold' else 1]==(745 if label=='Fold' else 1052)
        decision=verdict(stats,[90,90,30,30,30]) if label=='Fold' else verdict([stats[1]],[45])
        out[label]=dict(totals=totals,gains=stats,decision=decision)
    return out
