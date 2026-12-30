"""F378. The only trainable component is the packet readout on CPU."""
import numpy as np
import torch

from binding_head import network,rates,features,train_loss

ARMS=('Initial','Displaced','Directed')


def fit(x,y):
    assert x.shape==(128,2,256,512) and y.shape==(128,256)
    model=network()
    opt=torch.optim.AdamW(model.parameters(),weight_decay=.01,foreach=False)
    schedule=rates()
    rng=np.random.default_rng(3782)
    log=np.empty((1024,3))
    labels=torch.from_numpy(y)
    for i,j in enumerate(np.concatenate([rng.permutation(128) for _ in range(8)])):
        opt.param_groups[0]['lr']=float(schedule[i])
        opt.zero_grad(set_to_none=True)
        loss=train_loss(model,x[j],labels[j])
        loss.backward()
        opt.step()
        log[i]=j,schedule[i],float(loss.detach())
    assert np.isfinite(log).all()
    return model,log


def train(packet,data,evals):
    x=torch.from_numpy(packet).float()
    sd,mean=torch.std_mean(x,dim=0,correction=0)
    assert (sd>0).all() and x.shape==(65536,512)
    fit_x=((x-mean)/sd).reshape(128,2,256,512)
    results=dict(mean=mean.numpy(),sd=sd.numpy())
    for k in ARMS:
        if k=='Initial':
            m=network()
        else:
            labels=data['match' if k=='Directed' else 'displaced']
            m,results[k+'-log']=fit(fit_x,labels)
        for field,p in m.state_dict().items():
            results[k+'-'+field]=p.numpy()
        with torch.no_grad():
            for name,v in evals.items():
                z=(torch.from_numpy(v).float()-mean)/sd
                results[k+'-'+name]=features(m,z).numpy()
        print('CPU head',k,'n',sum(p.numel() for p in m.parameters()),flush=True)
    assert all(np.isfinite(v).all() for v in results.values())
    return results
