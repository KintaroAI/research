"""F577. Full and two compact cached reads sharing a causal history."""
import math
import torch
import recsa_bands as age
import recsa_spanread as wide
import recsa_headcache_read as compact
from recsa_contstory import BANK,N,COUNT

ARMS = ('Full','Value','Shift')


def selected(k,v,local,layer,rot,at,route,check,sample):
    q,selfk,selfv = local
    b,h,_,d = k.shape
    device = k.device
    _,indices,clock,_,flat,mask = age.plan(N,device,4)
    batch = torch.arange(b,device=device)
    positions = torch.arange(COUNT,device=device)
    parent = route[-1]
    rotary = rot[:,N-COUNT:].view(2,1,1,1,COUNT,32)

    def split(x):
        return x.view(b,h,len(ARMS),COUNT,d).transpose(1,2)

    queries = age.rotate(split(q),*rotary)
    own = age.rotate(split(selfk),*rotary)
    own_value = split(selfv.float())
    krot = age.rotate(k,*rot)
    pooled = age.rotate(age.roll(krot,indices[-1:]),*clock[:,-1:])
    keys = torch.cat((krot[:,:,BANK:],pooled.squeeze(2)),2)
    values = torch.cat((v[:,:,BANK:].float(),age.roll(v.float(),indices[-1:]).squeeze(2)),2)
    choices = compact.norm_offsets(v)
    offsets,raw = compact.evidence(choices,v,at,sample)
    weights = flat[-1].expand(b,COUNT,-1).clone()
    weights[batch[:,None],positions,parent] = -torch.inf
    origin = torch.cat((mask[-1].expand(b,-1,-1),weights),-1)
    arms = []
    for j,method in enumerate(ARMS):
        if j==0:
            _,_,source,virtual = wide.layout(at)
            def gather(x):
                return x.transpose(1,2)[batch[:,None,None],source].permute(0,3,1,2,4)
            extras = age.rotate(gather(k),*rot[:,virtual].unsqueeze(2))
            content = gather(v).float()
        else:
            stored = compact.cache(k,v,layer,method,choices)
            extras,content,slots = compact.load(stored,layer,method,route,rot)
            if check:
                compact.check_cache(k,v,stored,method,layer,at,slots)
            del stored
        width = extras.size(-2)
        prior = torch.cat((origin,weights.new_full((b,COUNT,width),math.log(8/width))),-1)
        blocks = []
        for i in range(0,COUNT,16):
            sl = slice(i,i+16)
            ask = positions[sl]
            ix = torch.arange(len(ask),device=device)

            def full(x,new,replacement):
                item = torch.cat((x[:,:,None].expand(-1,-1,len(ask),-1,-1),new[:,:,sl]),-2)
                item[:,:,ix,512+ask] = replacement[:,j,:,sl]
                return item
            key = full(keys,extras,own)
            value = full(values,content,own_value)
            sim = (queries[:,j,:,sl,None,:]*key).sum(-1)/8 + prior[:,None,sl]
            blocks.append((sim.softmax(-1).unsqueeze(-1)*value).sum(-2))
        arms.append(torch.cat(blocks,2))
    # Discard 32-slot padding when the original parent spans fewer than 32.
    arms[0] = torch.where(route[0][:,None,:,None],arms[0],arms[1])
    return torch.cat(arms,2),offsets,raw


@torch.no_grad()
def forecasts(model,x,at,check=False,sample=False):
    assert not torch.backends.cuda.matmul.allow_tf32 and len(model.layers)==4
    assert x.size(1)==N and at.shape==(len(x),COUNT)
    assert 0<=int(at.min()) and int(at.max())<BANK
    route = compact.schedule(at)
    rot = age.rotations(N,x.device)
    m = len(ARMS)*COUNT
    state = model.table(x)
    trial = torch.nn.functional.pad(state[:,-COUNT:].repeat(1,len(ARMS),1),(0,0,0,N-m))
    codes,raw = [],[]
    for l,layer in enumerate(model.layers):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            q,k,v = age.qkv(layer,state)
            own = tuple(z[:,:,:m] for z in age.qkv(layer,trial))
        baseline = age.mixture(age.rotate(q,*rot),age.rotate(k,*rot),v.float(),'Age4')
        opened,offset,example = selected(k,v,own,l,rot,at,route,check,sample)
        codes.append(offset)
        if sample:
            raw.append(example)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            expanded = torch.nn.functional.pad(opened.to(v.dtype),(0,0,0,N-m))
            trial = age.update(layer,trial,expanded)
            state = age.update(layer,state,baseline.to(v.dtype))
    with torch.autocast('cuda',dtype=torch.bfloat16):
        z = model.read(model.norm(torch.cat((state[:,-COUNT:],trial[:,:m]),dim=1)))
    return z.view(len(x),len(ARMS)+1,COUNT,-1),torch.stack(codes,1),torch.stack(raw) if sample else None
