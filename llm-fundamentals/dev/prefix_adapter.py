"""F293. Frozen packet senders and direct adapters for the frozen F258 reader."""
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel,SDPBackend

from adapt_writer import Writer
from subword_codec import payload,unit
from subword_common import Step,cosine,digest,fingerprint,load,vector
from subword_tree import Tree
import trit_wire

SEED = 2931
COUNT = 131072
CHECKS = (0,256,1024,2048,4096,8192)
ARMS = ('Mean','Hybrid','Pool','Synopsis')


def schedule(n):
    rng = np.random.default_rng(SEED)
    starts = rng.integers(n-575,size=COUNT)
    order = np.stack([rng.permutation(len(starts)) for _ in range(8)]).reshape(-1,128)
    return starts,order,cosine(len(order),256,.001)


def sender(name,lm,f263,f280,f284):
    if name=='Pool':
        return lm,None
    if name=='Synopsis':
        a = Writer(f263)
        a.load_state_dict(torch.load(f284/'Synopsis.pt',map_location='cpu',weights_only=True))
        a = a.eval().requires_grad_(False).cuda()
        return a.tree,a.key
    assert name in ('Mean','Hybrid')
    a = Tree('Mean')
    if name=="Hybrid":
        a.policy = name
    path = f263/'Mean.pt' if name=='Mean' else f280/'Hybrid.pt'
    a.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return a.eval().requires_grad_(False).cuda(),None


def encode_part(tree,part):
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        return tree.tree(part)[-1]


@torch.no_grad()
def encode(name,writer,source,capture=True):
    """The source consists only of independent 64-ID messages."""
    tree,key = writer
    assert source.shape[1]==64 and source.dtype==torch.long and len(source)%256==0
    if name=='Pool':
        out = []
        for x in source.split(1024):
            pooled = unit(tree.table(x).reshape(len(x),2,32,256).mean(2))
            out.append(payload(pooled.cpu().numpy()))
        return np.concatenate(out)
    x = source[:32].clone()
    if capture:
        stream = torch.cuda.Stream()
        current = torch.cuda.current_stream()
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(3):
                encode_part(tree,x)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                z = encode_part(tree,x)
        current.wait_stream(stream)
    out = []
    for group in source.split(8192):
        rows = torch.empty((len(group),2,256),device=group.device)
        for part,dst in zip(group.split(32),rows.split(32),strict=True):
            if capture:
                x.copy_(part)
                graph.replay()
                dst.copy_(z)
            else:
                dst.copy_(encode_part(tree,part))
        if key is not None:
            rows = torch.cat([key(c) for c in rows.split(256)])
        if name=='Hybrid':
            out.append(trit_wire.pack(rows,name))
        else:
            out.append(payload(rows.cpu().numpy()))
    return np.concatenate(out)


def values(name,wire,device='cuda'):
    assert wire.shape[1]==(96 if name=='Hybrid' else 1024)
    if name=='Hybrid':
        v = torch.cat([trit_wire.unpack(w,name,device).half() for w in np.array_split(wire,
                       max(1,len(wire)//8192))])
    else:
        a = np.ascontiguousarray(wire).view('<f2')
        assert np.isfinite(a).all()
        v = torch.as_tensor(a,device=device)
    return v.reshape(-1,8,512)


def fresh():
    torch.manual_seed(SEED)
    return nn.Sequential(nn.Linear(512,512),nn.GELU(),nn.Linear(512,512))


def logits(lm,adapter,v,ids,count):
    """The last real input directly precedes the last target being scored."""
    x = lm.table(ids)
    if adapter is not None:
        summary = adapter(16*v.float()).reshape(len(x),16,256).float()*.1
        x = torch.cat((summary,x),dim=1)
    return lm.read(lm.hidden(x)[:,-count:])


def objective(lm,bank,tail):
    def compute(model,ix):
        rows = tail[ix]
        y = logits(lm,model,bank[ix],rows[:,:-1],32)
        return (F.cross_entropy(y.float().flatten(0,1),rows[:,-32:].flatten()),)
    return compute


@torch.no_grad()
def predict(lm,model,v,ids,target):
    """For name scores the two candidate answers occupy a separate target axis."""
    names = target.ndim==3
    pred,cost = [],[]
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        for i,part in enumerate(ids.split(32)):
            w = None if v is None else v[i*32:(i+1)*32]
            z = logits(lm,model,w,part,1 if names else 32)
            t = target[i*32:(i+1)*32]
            if names:
                score = F.log_softmax(z.double(),dim=-1).gather(-1,t)[:,0]/math.log(2)
            else:
                pred.append(z.argmax(-1))
                score = -F.log_softmax(z.double(),dim=-1).gather(-1,t[:,:,None]).squeeze(-1)/math.log(2)
            cost.append(score)
    a = torch.cat(cost).cpu().numpy()
    assert np.isfinite(a).all()
    if names:
        return a.reshape(-1,2,2)
    return dict(pred=torch.cat(pred).cpu().numpy().astype('<u2'),cost=a)


def train(out,name,lm,train_data,validation,order,lr,verify):
    bank,tail = train_data
    val,msg = validation
    model = fresh().cuda()
    path,log = out/(name+'.pt'),out/(name+'-updates.npz')
    def check():
        y = predict(lm,model,msg,val[:,:-1],val[:,-32:])
        return dict(bits=float(y['cost'].mean()),choices=fingerprint(y['pred']))
    if verify:
        row = load(out/'scores.json')['training'][name]
        assert digest(path)==row['weights'] and digest(log)==row['updates']
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        assert check()==row['history']['8192']
        return model,row
    start = time.monotonic()
    idx,rates = (torch.as_tensor(a,device='cuda') for a in (order,lr))
    step = Step(model,idx[0],objective(lm,bank,tail))
    stats = torch.empty((len(idx),2),device='cuda')
    history = {}
    for i in range(len(order)+1):
        if i:
            stats[i-1] = step(idx[i-1],rates[i-1])
        if i in CHECKS:
            assert stats[:i].isfinite().all()
            row = history[str(i)] = check()
            print(name,i,round(time.monotonic()-start,1),row['bits'])
    torch.save(model.state_dict(),path)
    np.savez(log,order=order,rates=lr,stats=stats.cpu().numpy())
    return model,dict(weights=digest(path),updates=digest(log),seconds=time.monotonic()-start,
                      initial=fingerprint(vector(fresh()).numpy()),history=history)
