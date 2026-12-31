"""F548. Matched subsets, optimizer budgets and common held-out checkpoint selection."""
from copy import deepcopy
import numpy as np
import torch
import torch.nn.functional as F

import recsa_interaction_model as base
from subword_common import vector,digest,cosine

SETS = ('Found','Forced')
eq = np.testing.assert_array_equal


def batches(record,fit,regime):
    ids = record[regime+'_rows']
    x = fit['Train_x'][ids]
    mean,sd = x.mean((0,1),dtype=float),x.std((0,1),dtype=float)
    assert sd.min()>1.e-5
    record[regime+'_mean'] = mean
    record[regime+'_sd'] = sd
    def data(x,y):
        return (torch.as_tensor((x-mean)/sd,device='cuda',dtype=torch.float32),
                torch.as_tensor(y,device='cuda',dtype=torch.long))
    train = data(x,fit['Train_y'][ids])
    allval = data(fit['Val_x'],fit['Val_y'])
    index = torch.as_tensor(record['Val_found'],device='cuda',dtype=torch.long)
    real = tuple(t[index] for t in allval)
    return train,real,allval


def check(record,fit):
    n = len(record['Found_rows'])
    assert n==len(record['Forced_rows'])
    each = np.bincount(record['batch'].ravel(),minlength=n)
    assert len(each)==n and each.max()-each.min()<=1 and each.sum()==3072*256
    start = {}
    for label in SETS:
        train,_,_ = batches(record,fit,label)
        for k in base.ARMS:
            m = base.fresh(k)
            original = vector(m)
            if k in start:
                assert torch.equal(start[k],original)
            start[k] = original
            x = train[0][:256]
            swapped = torch.randperm(16,device='cuda')
            torch.testing.assert_close(base.score(m,k,x)[:,swapped],base.score(m,k,x[:,swapped]))
            opt = torch.optim.AdamW(m.parameters(),.003,weight_decay=.01,fused=True)
            base.step(m,k,opt,train,torch.arange(256,device='cuda'),.003/96)
            assert not torch.equal(original,vector(m))


@torch.no_grad()
def validation(model,k,pair):
    x,y = pair
    scores = base.score(model,k,x)
    loss = float(F.cross_entropy(scores,y))
    assert np.isfinite(loss)
    return [loss,int((scores.argmax(1)==y).sum()),len(y)]


def train_one(k,regime,data,record,out,verify):
    name = regime+k
    model = base.fresh(k)
    opt = torch.optim.AdamW(model.parameters(),.003,weight_decay=.01,fused=True)
    order = torch.as_tensor(record['batch'],device='cuda',dtype=torch.long)
    train,real,allval = data
    rates = cosine(3072,96,.003)
    evaluations,hashes,trace = {},{},[]
    for step in range(3073):
        if step:
            trace.append(base.step(model,k,opt,train,order[step-1],rates[step-1]))
        if step not in base.STEPS:
            continue
        path = out/f'{name}-{step}.pt'
        if verify:
            recovered = torch.load(path,map_location='cpu',weights_only=True)
            for key,x in model.state_dict().items():
                assert torch.equal(x.cpu(),recovered[key])
        else:
            assert not path.exists()
            torch.save(model.state_dict(),path)
        hashes[str(step)] = digest(path)
        natural = validation(model,k,real)
        forced = validation(model,k,allval)
        evaluations[str(step)] = dict(found=natural,forced=forced,train=validation(model,k,train))
        print(name,step,'validation losses',round(natural[0],4),round(forced[0],4),flush=True)
        if step==768 and k=='Combine':
            held = natural if regime=='Found' else forced
            assert held[0]<=np.log(16)+.05
    best = min(base.STEPS[1:],key=lambda j:evaluations[str(j)]['found'][0])
    path = out/f'{name}.npy'
    if verify:
        eq(np.load(path),torch.stack(trace).cpu().numpy())
    else:
        assert not path.exists()
        np.save(path,torch.stack(trace).cpu().numpy())
    terminal = model.eval().cpu().double()
    chosen = deepcopy(terminal)
    chosen.load_state_dict(torch.load(out/f'{name}-{best}.pt',map_location='cpu',weights_only=True))
    return chosen,terminal,dict(best=best,eval=evaluations,trace=digest(path),hashes=hashes)


def fit_all(fit,record,out,verify):
    logs,models = {},{}
    for regime in SETS:
        pairs = batches(record,fit,regime)
        for k in base.ARMS:
            selected,terminal,info = train_one(k,regime,pairs,record,out,verify)
            logs[regime+k] = info
            models[regime+k] = selected
            if k!='Words':
                models[regime+'Last'+k] = terminal
    return logs,models


@torch.no_grad()
def rankings(record,old,raw,models):
    for label in ('Fold','Rare'):
        for b in (0,1):
            p = f'{label}_{b}_'
            for regime in SETS:
                for k in (*base.ARMS,'Exchange','LastCombine','LastSignal'):
                    arm = 'Combine' if k=='Exchange' else k.removeprefix('Last')
                    m = models[regime+('Combine' if k=='Exchange' else k)]
                    z = old[p+('wrong' if k=='Exchange' else 'x')]
                    x = torch.as_tensor((z-record[regime+'_mean'])/record[regime+'_sd'])
                    scores = base.score(m,arm,x).cpu().numpy()
                    raw[p+regime+k+'_scores'] = scores
                    order = np.argsort(-scores,axis=1,kind='stable')
                    raw[p+regime+k] = np.take_along_axis(old[p+'ids'],order,1)
            idx = np.argsort(-raw[p+'exact'],kind='stable',axis=1)
            raw[p+'Exact'] = np.take_along_axis(old[p+'ids'],idx,1)
