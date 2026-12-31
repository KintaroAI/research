"""F521. Independent temporary reads from one unchanged Age4 history."""
import numpy as np
import torch

import recsa_bands as age
import recsa_partition as tree
from recsa_deliver import N, address
from recsa_types import STOP


def search(slots, keys, queries, sizes):
    """At each query only the completed eligible prefix can affect the index."""
    assert np.all(sizes>1)
    rank, work = np.empty((2,len(sizes)),dtype=np.int64)
    last = 0
    for i, n in enumerate(sizes):
        if n != last:
            index = tree.levels(keys[:n],'Group',0)
            last = n
        candidates, work[i] = tree.search(index,queries[i])
        rank[i] = slots[candidates[0]]
    return rank,work


def proposals(row):
    np.testing.assert_array_equal(row['remote'],row['slots'].searchsorted(STOP-512,side='right'))
    return search(row['slots'],row['keys'],row['queries'],row['remote'])


def missing(x,labels,row):
    old = labels[x[row['slots']]]
    target = labels[x[STOP+1]]
    return np.array([y>0 and y not in old[:n] for y,n in zip(target,row['remote'],strict=True)])


def places(proposal):
    a = address(STOP,proposal)
    a[:,1] = STOP-128
    return a


def tensor(x):
    return torch.as_tensor(x,dtype=torch.long,device='cuda')


def attend(history, current, rot, src, parent):
    """All 128 queries in the last block. Replace just each query's own state."""
    _,k,v = history
    q,now,value = current
    v = v.float()
    dev = k.device
    t = torch.arange(128,device=dev)
    block = N//128-1
    _,indices,clock,_,bias,mask = age.plan(N,dev,4)
    phase = rot[:,-128:]
    query = age.rotate(q,*phase)
    keys = age.rotate(k,*rot)
    current_keys = age.rotate(now,*phase)
    virtual = t[:,None]+(N-256)+torch.arange(8,device=dev)[None,:]
    original = src[:,None]+torch.arange(8,device=dev)[None,:]
    def pooled(x):
        return age.roll(x,indices[block:block+1])[:,:,0]
    old = age.rotate(pooled(keys),*clock[:,block])

    def combine(x,last,summaries,leaves):
        local = x[:,:,-640:].unsqueeze(2).expand(-1,-1,128,-1,-1).clone()
        local[:,:,t,512+t] = last
        return torch.cat((local,summaries.unsqueeze(2).expand(-1,-1,128,-1,-1),leaves),-2)
    key = combine(keys,current_keys,old,age.rotate(k[:,:,original],*rot[:,virtual]))
    val = combine(v,value.float(),pooled(v),v[:,:,original])
    prior = bias[block].expand(128,-1).clone()
    prior[t,parent.clamp_min(0)] = -torch.inf
    prior = torch.cat((mask[block],prior,prior.new_zeros((128,8))),1)
    logits = (query.unsqueeze(-2)*key).sum(-1)/8+prior
    return (logits.softmax(-1).unsqueeze(-1)*val).sum(-2)


@torch.no_grad()
def rolling(model,x,proposal):
    """Predict every final position. No temporary state feeds the next one."""
    src,_,parent = tensor(places(proposal)).T
    ids = tensor(x[None,:N].astype('i8'))
    rot = age.rotations(N,ids.device)
    state = model.table(ids)
    branch = state[:,-128:]
    for layer in model.layers:
        with torch.autocast('cuda',dtype=torch.bfloat16):
            past = age.qkv(layer,state)
            live = age.qkv(layer,branch)
        q,k,v = past
        y = age.mixture(age.rotate(q,*rot),age.rotate(k,*rot),v.float(),'Age4')
        z = attend(past,live,rot,src,parent)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            state = age.update(layer,state,y.to(v.dtype))
            branch = age.update(layer,branch,z.to(v.dtype))
        branch = torch.where((parent>=0)[None,:,None],branch,state[:,-128:])
    with torch.autocast('cuda',dtype=torch.bfloat16):
        h = torch.stack([state[0,-128:],branch[0]],1)
        return model.read(model.norm(h))
