"""F543. Evaluate many independent temporary interventions using one causal history."""
import torch
import numpy as np
import recsa_bands as age
from recsa_contstory import N,COUNT,BANK

ARMS = ('Age4','Scan','Tree')
PARENTS = np.cumsum(np.repeat([512,256,128,64,16,8],16))
assert PARENTS[-1]==BANK
assert np.array_equal(np.cumsum(age.layout(N,4)[-1,:len(PARENTS),1]),PARENTS)


def selected_attention(base,local,rot,choice):
    """Attend at the final 128 questions. Share earlier states, replacing each self key."""
    k,v = base
    q,selfk,selfv = local
    device = k.device
    b,h,_,d = k.shape
    arms = choice.shape[1]
    assert choice.shape==(b,arms,COUNT)
    _,indices,clock,_,flat,mask = age.plan(N,device,4)
    source = choice//8*8
    parent = torch.searchsorted(torch.as_tensor(PARENTS,device=device),source,right=True)
    all_pos = torch.arange(COUNT,device=device)
    batch = torch.arange(b,device=device)
    arm = torch.arange(arms,device=device)
    rotary = rot[:,N-COUNT:].view(2,1,1,1,COUNT,32)

    def branch(y):
        return y.view(b,h,arms,COUNT,d).transpose(1,2)

    query = age.rotate(branch(q),*rotary)
    own = age.rotate(branch(selfk),*rotary)
    ownv = branch(selfv.float())
    krot = age.rotate(k,*rot)
    pooled = age.rotate(age.roll(krot,indices[-1:]),*clock[:,-1:])
    prior_k = torch.cat((krot[:,:,BANK:],pooled.squeeze(2)),2)
    prior_v = torch.cat((v[:,:,BANK:],age.roll(v,indices[-1:]).squeeze(2)),2)
    offsets = torch.arange(8,device=device)
    rows = []
    # Chunks only bound memory. Neither a different branch nor a different
    # question can write into an earlier position in this history.
    for i in range(0,COUNT,16):
        sl = slice(i,i+16)
        ask = all_pos[sl]
        ix = torch.arange(len(ask),device=device)
        original = source[:,:,sl,None]+offsets
        virtual = N-COUNT-128+ask[:,None]+offsets

        def extend(x,prefix,replace,rotated):
            extra = x.transpose(1,2)[batch[:,None,None,None],original].permute(0,1,4,2,3,5)
            if rotated:
                extra = age.rotate(extra,*rot[:,virtual])
            combined = torch.cat((prefix[:,None,:,None].expand(-1,arms,-1,len(ask),-1,-1),extra),-2)
            combined[:,:,:,ix,512+ask] = replace[:,:,:,sl]
            return combined

        key = extend(k,prior_k,own,True)
        value = extend(v,prior_v,ownv,False)
        weights = flat[-1].expand(b,arms,len(ask),-1).clone()
        weights[batch[:,None,None],arm[None,:,None],ix,parent[:,:,sl]] = -torch.inf
        prior = torch.cat([mask[-1,sl].expand(b,arms,-1,-1),weights,
                           q.new_zeros(b,arms,len(ask),8)],-1)
        logit = (query[:,:,:,sl,None,:]*key).sum(-1)/8 + prior[:,:,None]
        rows.append((logit.softmax(-1).unsqueeze(-1)*value).sum(-2))
    return torch.cat(rows,3).transpose(1,2).reshape(b,h,arms*COUNT,d)


@torch.no_grad()
def forecasts(model,x,at):
    """A true-history forecast and one per supplied method at every query."""
    assert not torch.backends.cuda.matmul.allow_tf32
    assert x.size(1)==N and at.shape==(len(x),2,COUNT)
    assert 0<=int(at.min()) and int(at.max())<BANK
    b = len(x)
    rot = age.rotations(N,x.device)
    state = model.table(x)
    # Keep a full projection shape. Smaller GEMMs can change BF16 rounding
    # in an FFN even when attention itself agrees with a separate call.
    trial = torch.nn.functional.pad(state[:,-COUNT:].repeat(1,2,1),(0,0,0,N-2*COUNT))
    for layer in model.layers:
        with torch.autocast('cuda',dtype=torch.bfloat16):
            q,k,v = age.qkv(layer,state)
            projections = tuple(v[:,:,:2*COUNT] for v in age.qkv(layer,trial))
        baseline = age.mixture(age.rotate(q,*rot),age.rotate(k,*rot),v.float(),'Age4')
        opened = selected_attention((k,v.float()),projections,rot,at)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            expanded = torch.nn.functional.pad(opened.to(v.dtype),(0,0,0,N-2*COUNT))
            trial = age.update(layer,trial,expanded)
            state = age.update(layer,state,baseline.to(v.dtype))
    with torch.autocast('cuda',dtype=torch.bfloat16):
        logits = model.read(model.norm(torch.cat((state[:,-COUNT:],trial[:,:2*COUNT]),dim=1)))
    return logits.view(b,3,COUNT,-1)
