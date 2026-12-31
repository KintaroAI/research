"""F568. Per-layer cache of exact, selected older keys and values."""
import torch
import recsa_bands as age
from recsa_contstory import BANK,N,COUNT
from recsa_contread import PARENTS

ARMS = ('Spread','Layer','Value','Shift')
OLD = 15360
KEEP = OLD//4
ROWS = KEEP+BANK-OLD
assert ROWS==4224 and PARENTS[63]==OLD


def norm_offsets(v):
    # RMS normalization affects keys but not these original BF16 values.
    val = v[:,:,:OLD].double().square().sum(-1)
    return val.unflatten(-1,(-1,4)).argmax(-1).to(torch.uint8)


def fixed(method,layer,heads):
    assert method in ARMS[:2]
    return (1+layer+(heads if method=='Spread' else heads*0))%4


def cache(k,v,layer,method,choices):
    """Build compact K/V buffers. Only content-based selectors retain offset bytes."""
    b,h,_,d = k.shape
    device = k.device
    assert v.dtype==torch.bfloat16 and k.dtype==torch.float32 and h==4 and d==64
    groups = torch.arange(KEEP,device=device)
    if method in ARMS[:2]:
        which = fixed(method,layer,torch.arange(h,device=device))[None,:,None]
        which = which.expand(b,-1,KEEP)
        meta = None
    else:
        assert method in ARMS[2:]
        meta = choices if method=='Value' else choices.index_select(-1,groups^1)
        which = meta.long()
    pos = 4*groups+which
    rest = torch.arange(OLD,BANK,device=device).expand(b,h,-1)
    index = torch.cat((pos,rest),-1).unsqueeze(-1).expand(-1,-1,-1,d)
    return k.gather(2,index),v.gather(2,index),meta


def schedule(at):
    wide = at<OLD
    left = torch.where(wide,at//32*8,KEEP+at//8*8-OLD)
    ix = left[...,None]+torch.arange(8,device=at.device)
    virtual = torch.arange(N-COUNT,N,device=at.device)-128-at//8*8
    parent = torch.searchsorted(torch.as_tensor(PARENTS,device=at.device),at,right=True)
    return wide,ix,virtual,parent


def load(stored,layer,method,route,rot):
    """Use only the compact cache and address schedule at opening time."""
    k,v,meta = stored
    wide,ix,base,_ = route
    b,h,m,d = k.shape
    device = k.device
    assert m==ROWS
    batch = torch.arange(b,device=device)[:,None,None,None]
    heads = torch.arange(h,device=device)[None,:,None,None]
    j = ix[:,None]
    if meta is None:
        offset = fixed(method,layer,heads)
    else:
        offset = meta[batch,heads,j.clamp_max(KEEP-1)].long()
    slots = torch.where(wide[:,None,:,None],j*4+offset,j-KEEP+OLD)
    key = k[batch,heads,j]
    val = v[batch,heads,j]
    return age.rotate(key,*rot[:,slots+base[:,None,:,None]]),val.float(),slots


def check_cache(k,v,stored,method,layer,at,slots):
    """Compare against direct, uncompressed lookups on every selected pilot position."""
    ck,cv,meta = stored
    assert ck.is_contiguous() and cv.is_contiguous()
    assert ck.shape==cv.shape==(len(k),4,ROWS,64)
    assert ck.element_size()==4 and cv.element_size()==2
    assert meta is None or (meta.is_contiguous() and meta.shape==(len(k),4,KEEP)
                            and meta.element_size()==1)
    for h in range(4):
        if method in ARMS[:2]:
            start = (layer+1+(h if method=='Spread' else 0))%4
            p = torch.arange(start,OLD,4,device=k.device).expand(len(k),-1)
        else:
            z = v[:,h,:OLD].double().reshape(len(k),KEEP,4,64)
            offset = (z*z).sum(-1).argmax(-1)
            if method=='Shift':
                offset = offset.reshape(len(k),KEEP//2,2).flip(-1).flatten(1)
            assert torch.equal(meta[:,h],offset.to(torch.uint8))
            p = torch.arange(0,OLD,4,device=k.device)+offset
        row = torch.arange(len(k),device=k.device)[:,None]
        for src,dst in [(k,ck),(v,cv)]:
            assert torch.equal(dst[:,h,:KEEP],src[row,h,p])
            assert torch.equal(dst[:,h,KEEP:],src[:,h,OLD:BANK])
        g = at//32
        s = p.view(len(k),-1,8)[row,g.clamp_max(KEEP//8-1)]
        narrow = at[...,None]//8*8+torch.arange(8,device=k.device)
        assert torch.equal(slots[:,h],torch.where((at<OLD)[...,None],s,narrow))


def evidence(choices,v,at,sample):
    """Store each queried set of eight offsets in two bytes. Narrow rows use zero."""
    b = len(at)
    group = (at//32).clamp_max(KEEP//8-1)
    idx = torch.arange(b,device=at.device)[:,None]
    offset = choices.view(b,4,-1,8).transpose(1,2)[idx,group].transpose(1,2)
    a = torch.where((at<OLD)[:,None,:,None],offset,0).unflatten(-1,(2,4))
    packed = sum(a[...,j]<<(2*j) for j in range(4))
    raw = None
    if sample:
        starts = 32*group[0,:8]
        raw = v[0,:,starts[:,None]+torch.arange(32,device=v.device)].contiguous()
    return packed,raw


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
    choices = norm_offsets(v)
    offsets,raw = evidence(choices,v,at,sample)
    weights = flat[-1].expand(b,COUNT,-1).clone()
    weights[batch[:,None],positions,parent] = -torch.inf
    prior = torch.cat((mask[-1].expand(b,-1,-1),weights,weights.new_zeros(b,COUNT,8)),-1)
    arms = []
    for j,method in enumerate(ARMS):
        stored = cache(k,v,layer,method,choices)
        extras,content,slots = load(stored,layer,method,route,rot)
        if check:
            check_cache(k,v,stored,method,layer,at,slots)
        del stored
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
    return torch.cat(arms,2),offsets,raw


@torch.no_grad()
def forecasts(model,x,at,check=False,sample=False):
    assert not torch.backends.cuda.matmul.allow_tf32 and len(model.layers)==4
    assert x.size(1)==N and at.shape==(len(x),COUNT)
    assert 0<=int(at.min()) and int(at.max())<BANK
    route = schedule(at)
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
