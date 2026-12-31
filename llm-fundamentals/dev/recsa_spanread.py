"""F559. Reopen the containing chronological span at exactly one F552 address."""
import math
import torch
import recsa_bands as age
from recsa_contstory import BANK,N,COUNT
from recsa_contread import PARENTS

ARMS = ('Full','Mean','Stride')


def layout(at):
    """Return the replaced slot, wide mask and 32 padded source and rotary indices."""
    device = at.device
    ends = torch.as_tensor(PARENTS,device=device)
    parent = torch.searchsorted(ends,at,right=True)
    start = torch.cat((ends.new_zeros(1),ends[:-1]))[parent]
    wide = ends[parent]-start>=32
    src = at//8*8
    i = torch.arange(32,device=device)
    original = torch.where(wide[...,None],at[...,None]//32*32+i,src[...,None]+i%8)
    where = torch.arange(N-COUNT,N,device=device)
    virtual = (where-128-src)[...,None]+original
    return parent,wide,original,virtual


def restrict(x,wide):
    """Keys are already individually rotated. Narrow parents reuse all eight."""
    use = wide[:,None,:,None,None]
    mean = x.unflatten(-2,(8,4)).mean(-2)
    return x,torch.where(use,mean,x[...,:8,:]),torch.where(use,x[...,1::4,:],x[...,:8,:])


def selected(base,local,rot,geometry):
    """Same causal history for all questions. A modified question keeps its own self key."""
    k,v = base
    q,selfk,selfv = local
    b,h,_,d = k.shape
    device = k.device
    parent,wide,source,virtual = geometry
    _,indices,clock,_,flat,mask = age.plan(N,device,4)
    batch = torch.arange(b,device=device)
    positions = torch.arange(COUNT,device=device)
    rotary = rot[:,N-COUNT:].view(2,1,1,1,COUNT,32)

    def split(x):
        return x.view(b,h,len(ARMS),COUNT,d).transpose(1,2)

    queries = age.rotate(split(q),*rotary)
    own = age.rotate(split(selfk),*rotary)
    own_value = split(selfv.float())
    krot = age.rotate(k,*rot)
    pooled = age.rotate(age.roll(krot,indices[-1:]),*clock[:,-1:])
    keys = torch.cat((krot[:,:,BANK:],pooled.squeeze(2)),2)
    values = torch.cat((v[:,:,BANK:],age.roll(v,indices[-1:]).squeeze(2)),2)
    blocks = []
    for i in range(0,COUNT,16):
        sl = slice(i,i+16)
        ask = positions[sl]
        ix = torch.arange(len(ask),device=device)
        big = wide[:,sl]
        weights = flat[-1].expand(b,len(ask),-1).clone()
        weights[batch[:,None],ix,parent[:,sl]] = -torch.inf
        prior = torch.cat((mask[-1,sl].expand(b,-1,-1),weights),-1)

        def gather(x):
            return x.transpose(1,2)[batch[:,None,None],source[:,sl]].permute(0,3,1,2,4)

        new_key = restrict(age.rotate(gather(k),*rot[:,virtual[:,sl]].unsqueeze(2)),big)
        new_value = restrict(gather(v),big)
        results = []
        for arm,extra in enumerate((32,8,8)):
            def full(x,content,replacement):
                item = torch.cat((x[:,:,None].expand(-1,-1,len(ask),-1,-1),content),-2)
                item[:,:,ix,512+ask] = replacement[:,arm,:,sl]
                return item
            key = full(keys,new_key[arm],own)
            value = full(values,new_value[arm],own_value)
            bias = prior.new_full((b,len(ask),extra),-math.log(extra/8))
            weights = torch.cat((prior,bias),-1)
            sim = (queries[:,arm,:,sl,None,:]*key).sum(-1)/8 + weights[:,None]
            results.append((sim.softmax(-1).unsqueeze(-1)*value).sum(-2))
        # Full's padded short-parent rows are never used. Select exactly the
        # 8-slot computation there for numerical identity with F552.
        results[0] = torch.where(big[:,None,:,None],results[0],results[1])
        blocks.append(torch.stack(results,2))
    return torch.cat(blocks,3).reshape(b,h,len(ARMS)*COUNT,d)


@torch.no_grad()
def forecasts(model,x,at):
    assert not torch.backends.cuda.matmul.allow_tf32
    assert x.size(1)==N and at.shape==(len(x),COUNT)
    assert 0<=int(at.min()) and int(at.max())<BANK
    geometry = layout(at)
    rot = age.rotations(N,x.device)
    m = len(ARMS)*COUNT
    state = model.table(x)
    trial = torch.nn.functional.pad(state[:,-COUNT:].repeat(1,len(ARMS),1),(0,0,0,N-m))
    for layer in model.layers:
        with torch.autocast('cuda',dtype=torch.bfloat16):
            q,k,v = age.qkv(layer,state)
            own = tuple(z[:,:,:m] for z in age.qkv(layer,trial))
        baseline = age.mixture(age.rotate(q,*rot),age.rotate(k,*rot),v.float(),'Age4')
        opened = selected((k,v.float()),own,rot,geometry)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            expanded = torch.nn.functional.pad(opened.to(v.dtype),(0,0,0,N-m))
            trial = age.update(layer,trial,expanded)
            state = age.update(layer,state,baseline.to(v.dtype))
    with torch.autocast('cuda',dtype=torch.bfloat16):
        z = model.read(model.norm(torch.cat((state[:,-COUNT:],trial[:,:m]),dim=1)))
    return z.view(len(x),len(ARMS)+1,COUNT,-1)
