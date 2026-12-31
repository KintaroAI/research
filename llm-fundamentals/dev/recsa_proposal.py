"""F489. Pick an earlier leaf using the scores of a single trained head."""
import numpy as np
import torch
from recsa_access import bench,kernel,core,intervention


def choose(ids,scores,pos):
    allowed = ids<pos[:,None]
    best = scores.masked_fill(~allowed,-torch.inf).argmax(1)
    winner = ids.gather(1,best[:,None]).squeeze(1)
    return torch.where(allowed.any(1),winner,pos)


def proposal(sender,pools,text,pos):
    """Return a location before any evaluation of names or answers."""
    b,n = text.shape
    row = torch.arange(b,device=text.device)
    state = sender.table(text)
    for layer,pool in zip(sender.layers[:-1],pools[:-1],strict=True):
        q,k,v = core.qkv(layer,state)
        h,_ = kernel.fused(q,k,v,sender.rot,pool)
        state = core.update(layer,state,h)
    q,k,v = core.qkv(sender.layers[-1],state)
    _,trace = kernel.fused(q,k,v,sender.rot,pools[-1],True)
    parents = trace[row,0,pos,-1].long()
    ids = (parents[:,:,None]*8+torch.arange(8,device=text.device)).flatten(1)
    valid = ids<=pos[:,None]
    assert (ids[:,1:]>=ids[:,:-1]).all() and (ids==pos[:,None]).any(1).all()
    rank = (valid.sum(1,keepdim=True)-1-torch.arange(64,device=text.device)).clamp_min(0)
    q = q[row,0,pos][:,None,:]
    cos,sin = sender.rot[:,rank]
    vec = core.rotate(q,cos,sin)
    keys = k[row[:,None],0,ids.masked_fill(~valid,0)]
    values = ((vec*keys).sum(2)/8).masked_fill(~valid,0.)
    return dict(leaves=ids,weight=values,where=choose(ids,values,pos))


@torch.no_grad()
def send(model,pools,history,q,check=False):
    b,_,n = history.shape
    model.rot = bench.rotations(n,'cuda')
    x = torch.as_tensor(history.reshape(-1,n),device='cuda')
    question = torch.as_tensor(q.repeat(2),device='cuda')
    result = []
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for i in range(0,len(x),4):
            text,pos = x[i:i+4],question[i:i+4]
            r = proposal(model,pools,text,pos)
            if i==0 and check:
                change = torch.arange(n,device='cuda')>pos[:,None]
                altered = torch.where(change,(text+319)%10000,text)
                shadow = proposal(model,pools,altered,pos)
                assert all(torch.equal(shadow[k],v) for k,v in r.items())
            result.append(r)
    return {k:torch.cat([item[k] for item in result]).cpu().numpy().reshape(b,2,*v.shape[1:])
            for k,v in result[0].items()}


def nearby(address,q):
    return np.where((address^32)<=q[:,None],address^32,address)


@torch.no_grad()
def receive(model,pools,x,q,tgt,address,check=False):
    b,_,n = x.shape
    ids = torch.as_tensor(x.reshape(-1,n),device='cuda')
    model.rot = bench.rotations(n,ids.device)
    pos = torch.as_tensor(q.repeat(2),device='cuda')
    hint = torch.as_tensor(address.reshape(-1),device='cuda')
    assert (hint<=pos).all()
    ends = torch.as_tensor(tgt.repeat(2,axis=0),device='cuda')
    result = []
    for i in range(0,len(ids),4):
        sl = slice(i,i+4)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z,record = intervention(model,ids[sl],pools,pos[sl],hint[sl],'Exact')
            if check and i==0:
                broken = ids[sl].clone()
                later = torch.arange(n,device='cuda')>pos[sl][:,None]
                broken[later] = (broken[later]+201)%10000
                alt,_ = intervention(model,broken,pools,pos[sl],hint[sl],'Exact')
                assert torch.equal(alt,z)
        scores = z.double().log_softmax(-1).gather(-1,ends[sl])/np.log(2)
        result.append([scores,*record])
    fields = ['scores','parents','mass','coverage','work']
    raw = {k:torch.cat(items).reshape(b,2,*items[0].shape[1:]).cpu().numpy()
           for k,items in zip(fields,zip(*result),strict=True)}
    assert all(np.isfinite(arr).all() for arr in raw.values())
    assert (raw['coverage']==q[:,None,None,None]+1).all()
    assert (raw['parents']==address[:,:,None,None,None]//8).any(-1).all()
    return raw


def decide(lead,gap,goal):
    r = gap['Relay']
    enough = r['both']>=32 and r['wins']>=goal
    keep = lead['Relay']['wins']*10>=9*lead['Free']['wins']
    changes = list(gap['changes'].values())
    def outcome(point,lower):
        return 'negative' if not point else 'success' if lower>0 else 'inconclusive'
    useful = enough and min(v[0] for v in changes)>=10
    bound = min(v[1] for v in changes)
    total = gap['combined']
    return dict(interrupted=outcome(useful,bound),joint=outcome(useful and keep,bound),
                versus_sender=outcome(total[0]>0,total[1]))
