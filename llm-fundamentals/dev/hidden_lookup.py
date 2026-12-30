"""F355. Frozen last-state keys, a full cosine search and fixed continuation votes."""
import numpy as np
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel

RULES=tuple((k,b) for k in (10,64,256) for b in (0,20,80))


@torch.no_grad()
def hidden(lm,windows):
    assert windows.shape==(len(windows),16) and len(windows)%256==0
    rows=[]
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        for start in range(0,len(windows),256):
            batch=torch.as_tensor(windows[start:start+256],dtype=torch.long,device='cuda')
            final=lm.hidden(lm.table(batch))[:,-1,:].contiguous()
            assert final.dtype==torch.float32
            rows.append(final.cpu().numpy())
    keys=np.vstack(rows)
    assert keys.shape==(len(windows),256) and np.isfinite(keys).all()
    return keys


@torch.no_grad()
def output_check(lm,windows,keys):
    x=torch.as_tensor(windows[:256],device='cuda',dtype=torch.long)
    state=torch.as_tensor(keys[:256],device='cuda')
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        direct=lm(x,select=(slice(None),-1))
        assert torch.equal(direct,lm.read(state))
        assert torch.isfinite(direct).all()


def unit(states):
    values=states.astype('f8')
    lengths=np.linalg.norm(values,axis=1,keepdims=True)
    assert np.isfinite(lengths).all() and lengths.min()>0
    return values/lengths


def scan(keys,store):
    """Selection sees only the two sets of states, in source order."""
    q,bank=unit(keys),unit(store)
    ids=np.empty((len(keys),256),'<i4')
    scores=np.empty_like(ids,dtype='f8')
    for start in range(0,len(q),128):
        sim=q[start:start+128]@bank.T
        assert np.isfinite(sim).all()
        cut=np.partition(sim,-256,axis=1)[:,-256]
        for j,row in enumerate(sim):
            eligible=np.flatnonzero(row>=cut[j])
            selected=eligible[np.argsort(-row[eligible],kind='stable')[:256]]
            ids[start+j]=selected
            scores[start+j]=row[selected]
    assert np.all(np.diff(np.sort(ids,axis=1),axis=1)>0)
    return ids,scores


def count(score,labels,truth,beta):
    """Normalize once per query over a preselected neighborhood."""
    assert score.shape==labels.shape and truth.shape==(len(score),)
    correct=labels==truth[:,None]
    if beta==0:
        return correct.mean(1)
    scale=np.exp((score-score[:,:1])*beta)
    return (scale*correct).sum(1)/scale.sum(1)


def votes(ids,scores,values,truth):
    labels=(values,np.random.default_rng(3491).permutation(values))
    np.testing.assert_array_equal(np.sort(labels[0]),np.sort(labels[1]))
    mass=np.empty((len(ids),len(RULES),2),'f8')
    for start in range(0,len(ids),1024):
        sl=slice(start,start+1024)
        for arm,y in enumerate(labels):
            selected=y[ids[sl]]
            for j,(k,beta) in enumerate(RULES):
                mass[sl,j,arm]=count(scores[sl,:k],selected[:,:k],truth[sl],beta)
    assert np.isfinite(mass).all() and ((0<=mass)&(mass<=1)).all()
    return mass
