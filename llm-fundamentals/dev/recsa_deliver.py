"""F512. Generalize F510's frozen question-only intervention to arbitrary learned addresses."""
import numpy as np
import torch
import recsa_bands as age

N = 16384
ARMS = ('Group','GroupOld','Time','Shuffle','Scan')
CASES = ('Gap','Lead')


def address(q, proposal, old=False):
    """The visible query offset and the locator output are the only placement inputs."""
    assert np.all((proposal>=0)&(proposal<=q-512))
    block = q//128
    src = proposal//8*8
    dst = src if old else q-256
    table = age.layout(N,4)[block]
    starts,sizes = table[:,:,0],table[:,:,1]
    selected = (src[:,None]>=starts)&(src[:,None]+8<=starts+sizes)
    active = src < (block-4)*128
    np.testing.assert_array_equal(selected.sum(1),active.astype(int))
    idx = np.where(active,selected.argmax(1),-1)
    assert np.all(dst+7<q)
    return np.column_stack((src,dst,idx))


def attend(q,k,v,rot,pos,address):
    """F510 attention with independently supplied source, rotary start and parent slot."""
    b,h,n,d = q.shape
    assert n==N and d==64
    idx = torch.arange(b,device=q.device)
    block,sub = pos//128,pos%128
    src,dst,parent = address.unbind(1)
    _,index,clock,_,flat,mask = age.plan(n,q.device,4)
    query = age.rotate(q[idx,:,pos],*rot[:,pos,None,:])
    keys = age.rotate(k,*rot)
    local = (block[:,None]-4)*128+torch.arange(640,device=q.device)

    def band(x):
        return x[idx[:,None],:,local].transpose(1,2)

    def pooled(x):
        return age.roll(x,index[block])[idx,:,idx]

    old = age.rotate(pooled(keys),*clock[:,block,None,:,:])
    prior = flat[block]
    j = torch.arange(8,device=q.device)
    original = src[:,None]+j
    virtual = dst[:,None]+j

    def leaves(x):
        return x[idx[:,None],:,original].transpose(1,2)

    current = age.rotate(leaves(k),*rot[:,virtual].unsqueeze(2))
    # Inactive rows are replaced by unmodified Age4 below.
    prior[idx,parent.clamp_min(0)] = -torch.inf
    key = torch.cat((band(keys),old,current),-2)
    val = torch.cat((band(v),pooled(v),leaves(v)),-2)
    prior = torch.cat((mask[block,sub],prior,q.new_zeros(b,8)),-1)
    scores = (query.unsqueeze(-2)*key).sum(-1)/8 + prior[:,None,:]
    probs = scores.softmax(-1)
    return (probs.unsqueeze(-1)*val).sum(-2),probs[...,-8:]


@torch.no_grad()
def forward(model,x,pos,address):
    assert not torch.backends.cuda.matmul.allow_tf32
    rot = age.rotations(N,x.device)
    state = model.table(x)
    idx = torch.arange(len(x),device=x.device)
    active = address[:,2,None,None]>=0
    weights = []
    for layer in model.layers:
        with torch.autocast('cuda',dtype=torch.bfloat16):
            q,k,v = age.qkv(layer,state)
        y = age.mixture(age.rotate(q,*rot),age.rotate(k,*rot),v.float(),'Age4')
        update,w = attend(q,k,v.float(),rot,pos,address)
        y[idx,:,pos] = torch.where(active,update,y[idx,:,pos])
        weights.append(torch.where(active,w,0.))
        with torch.autocast('cuda',dtype=torch.bfloat16):
            state = age.update(layer,state,y.to(v.dtype))
    with torch.autocast('cuda',dtype=torch.bfloat16):
        logits = model.read(model.norm(state)[idx,pos])
    return logits,torch.stack(weights,1)
