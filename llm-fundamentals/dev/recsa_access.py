"""F438. Intervene at one causal query and leave its prefix unchanged."""
import numpy as np
import torch
from recsa_interrupt import bench,kernel

ARMS = ('Score','Exact','Sham')
CASES = ('Base','Lead4096','Gap4096','Lead16384','Gap16384')
core = bench.core


def read(q,keys,values,rot,pos,cue,route):
    b,h,one,d = q.shape
    assert one==1 and d==64
    device = q.device
    depth = len(keys)-1
    limit = pos[:,None,None,None]
    requested = cue[:,None,None,None]
    if route=='Sham':
        requested = requested^32
    ids = torch.arange(keys[-1].size(-2),device=device).expand(b,h,1,-1)
    scores,terms = [],[]
    coverage = torch.zeros_like(q[...,0],dtype=torch.long)
    work = torch.zeros_like(coverage)
    for i in range(depth,-1,-1):
        size = 8**i
        valid = ids<=limit//size
        dist = (valid.sum(-1,keepdim=True)-1-torch.arange(ids.size(-1),device=device)).clamp_min(0)
        adjusted = core.rotate(q.unsqueeze(-2),rot[0][dist],rot[1][dist])
        idx = ids.clamp_max(keys[i].size(-2)-1)
        s = (adjusted*core.gather(keys[i],idx)).sum(-1)/8
        terms.append(core.gather(values[i],idx))
        work += valid.sum(-1)
        if i:
            forced = ids==limit//size
            if route!='Score':
                forced = forced | (ids==requested//size)
            rank = s.masked_fill(forced,torch.inf).masked_fill(~valid,-torch.inf)
            choice = rank.topk(8,sorted=False).indices.sort(-1).values
            keep = valid.scatter(-1,choice,False)
            parents = ids.gather(-1,choice)
            ids = (parents.unsqueeze(-1)*8+torch.arange(8,device=device)).flatten(-2)
        else:
            keep = valid
        coverage += keep.sum(-1)*size
        scores.append(s.masked_fill(~keep,-torch.inf))
    weights = torch.cat(scores,-1).softmax(-1)
    leaf = (weights[...,-64:]*(ids==cue[:,None,None,None])).sum(-1)
    out = (torch.cat(terms,-2)*weights.unsqueeze(-1)).sum(-2).to(values[0].dtype)
    return out,parents.squeeze(2),leaf.squeeze(2),coverage.squeeze(2),work.squeeze(2)


def intervention(model,x,pools,pos,cue,route):
    state = model.table(x)
    trace = []
    rows = torch.arange(len(x),device=x.device)
    for layer,pool in zip(model.layers,pools,strict=True):
        q,k,v = core.qkv(layer,state)
        keys,values,_ = core.build(k,v,pool,8,8)
        y,_ = kernel.walk(q,keys,values,model.rot)
        single = q[rows,:,pos].unsqueeze(2)
        one,*record = read(single,keys,values,model.rot,pos,cue,route)
        y[rows,:,pos] = one.squeeze(2)
        trace.append(record)
        state = core.update(layer,state,y)
    z = model.read(model.norm(state)[rows,pos])
    return z,[torch.stack(items,1) for items in zip(*trace)]


@torch.no_grad()
def evaluate(model,pools,x,q,cue,tgt,route,check=False):
    b,_,n = x.shape
    ids = torch.as_tensor(x.reshape(-1,n),device='cuda')
    model.rot = bench.rotations(n,ids.device)
    pos = torch.as_tensor(q.repeat(2),device='cuda')
    name = torch.as_tensor(cue.repeat(2),device='cuda')
    ends = torch.as_tensor(tgt.repeat(2,axis=0),device='cuda')
    parts = []
    for i in range(0,len(ids),4):
        sl = slice(i,i+4)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z,observations = intervention(model,ids[sl],pools,pos[sl],name[sl],route)
            if check and i==0:
                broken = ids[sl].clone()
                broken[torch.arange(len(broken),device=ids.device),pos[sl]+1] += 1
                alt,_ = intervention(model,broken,pools,pos[sl],name[sl],route)
                assert torch.equal(alt,z)
        score = z.double().log_softmax(-1).gather(-1,ends[sl])/np.log(2)
        parts.append([score,*observations])
    fields = ['scores','parents','mass','coverage','work']
    out = {k:torch.cat(items).reshape(b,2,*items[0].shape[1:]).cpu().numpy()
           for k,items in zip(fields,zip(*parts),strict=True)}
    assert np.isfinite(out['scores']).all() and np.isfinite(out['mass']).all()
    assert (out['coverage']==q[:,None,None,None]+1).all()
    if route!='Score':
        target = cue^(32 if route=='Sham' else 0)
        assert (out['parents']==target[:,None,None,None,None]//8).any(-1).all()
    return dict(out,q=q,cue=cue)
