"""F540. Compare local corrections with recursion at identical query budget."""
from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F
from recsa_merger import fresh
from subword_common import digest,cosine

ARMS=('Local','Recursive')
STEPS=(512,2048,4096,8192)


def upward(keys,method,model):
    """Lowest cluster is the original triple. Return corrected binary levels only."""
    x=keys.unflatten(-2,(-1,3)).mean(-2)
    while x.size(-2)>2:
        a,b=x.unflatten(-2,(-1,2)).unbind(-2)
        mean=(a+b)*.5
        value=mean if model is None else model(a,b)
        yield value
        x=mean if method=='Local' else value


def loss(keys,v,ids,method,model):
    q=v[ids]
    labels=ids//3
    history=[]
    for z in upward(keys,method,model):
        labels=labels//2
        score=q@F.normalize(z,dim=-1).T
        history.append(F.cross_entropy(score/.07,labels))
    assert len(history)==9
    return torch.stack(history)


@torch.no_grad()
def valid(banks,method,model):
    batch=[]
    for i in (64,65):
        ids=torch.arange(3072,device='cuda')
        batch.append(loss(banks[0][i],banks[1][i],ids,method,model))
    return torch.stack(batch).mean(0).cpu().numpy()


def step(banks,r,arm,net,opt,lr,j):
    i=int(r['timeline'][j])
    pos=torch.as_tensor(r['queries'][j],device='cuda',dtype=torch.long)
    opt.param_groups[0]['lr']=float(lr)
    opt.zero_grad(set_to_none=True)
    total=loss(banks[0][i],banks[1][i],pos,arm,net).mean()
    total.backward()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return torch.stack((total.detach(),norm))


def fit(banks,r,arm,out,verify):
    net=fresh('Residual')
    opt=torch.optim.AdamW(net.parameters(),.0005,fused=True,weight_decay=.01)
    levels=[valid(banks,arm,net)]
    np.testing.assert_allclose(levels[0],r['Mean_val'],atol=1e-5,rtol=0)
    states=[]
    history=[]
    start=perf_counter()
    for j,lr in enumerate(cosine(STEPS[-1],256,.0005),1):
        if not verify:
            history.append(step(banks,r,arm,net,opt,lr,j-1))
        if j in STEPS:
            cp=out/f'{arm}-{j}.pt'
            if verify:
                net.load_state_dict(torch.load(cp,map_location='cpu',weights_only=True))
            else:
                torch.save(net.state_dict(),cp)
            states.append(digest(cp))
            totals=valid(banks,arm,net)
            levels.append(totals)
            print(arm,j,'held-out',totals.mean(),'elapsed',round(perf_counter()-start,1),flush=True)
            assert np.isfinite(totals).all()
            if j<STEPS[-1]:
                assert totals.mean()<=1.25*levels[0].mean()
    file=out/f'{arm}.npz'
    if not verify:
        np.savez(file,trace=torch.stack(history).cpu().numpy(),seconds=perf_counter()-start)
    with np.load(file) as f:
        assert f['trace'].shape==(8192,2) and np.isfinite(f['trace']).all()
    r[arm+'_val']=np.stack(levels)
    return net.cpu().eval(),dict(weights=states,log=digest(file))
