"""F441. A shared model for locating a masked prior mention from nearby words."""
import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from recsa_mentions import TRAIN,MASK
from subword_common import digest

CHECKS = (0,512,2048,8192)
METHODS = ('Learned','Mean','Bag','Shift')


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(128),nn.Linear(128,384,bias=False))
        self.output = nn.Linear(128,128,bias=False)
        self.ff = nn.Sequential(nn.LayerNorm(128),nn.Linear(128,512),nn.GELU(),nn.Linear(512,128))

    def forward(self,x):
        b,t,_ = x.shape
        q,k,v = self.project(x).view(b,t,3,2,64).transpose(1,3).unbind(2)
        y = F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape_as(x)
        x = x+self.output(y)
        return x+self.ff(x)


class Locator(nn.Module):
    def __init__(self,embedding):
        super().__init__()
        self.register_buffer('words',F.pad(embedding[:MASK].detach().clone(),(0,0,0,1)))
        self.project = nn.Linear(256,128,bias=False)
        self.pos = nn.Parameter(torch.randn(2,48,128)*.1)
        self.trunk = nn.Sequential(Layer(),Layer(),nn.LayerNorm(128))
        self.head = nn.ModuleList(nn.Linear(128,128) for _ in range(2))

    def forward(self,ids,side):
        x = F.layer_norm(self.words[ids],(256,))
        h = self.trunk(self.project(x)+self.pos[side,:ids.size(1)])
        return F.normalize(self.head[side](h.mean(1)).float(),dim=1)


def fresh(table):
    torch.manual_seed(4411)
    return Locator(table).cuda()


def schedule():
    rng = np.random.default_rng(4411)
    perm = np.concatenate([rng.permutation(TRAIN) for _ in range(8)]).reshape(-1,128)
    i = np.arange(1,8193)
    rate = .0003*np.minimum(i/256,1)*(.55+.45*np.cos(np.pi*np.maximum(0,i-256)/7936))
    return torch.as_tensor(perm,device='cuda'),rate


def similarity(model,keys,query):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        k = model(keys,0)
        q = model(query,1)
    return (q@k.T)/.07


def update(model,opt,keys,query,lr):
    opt.zero_grad(set_to_none=True)
    z = similarity(model,keys,query)
    labels = torch.arange(len(z),device=z.device)
    loss = (F.cross_entropy(z,labels)+F.cross_entropy(z.T,labels))*.5
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    opt.param_groups[0]['lr'] = float(lr)
    opt.step()
    return torch.stack((loss.detach(),norm))


@torch.no_grad()
def validate(model,keys,query):
    correct = []
    for k,q in zip(keys[TRAIN:].split(128),query[TRAIN:].split(128),strict=True):
        z = similarity(model,k,q)
        correct.append(z.argmax(1)==torch.arange(128,device=z.device))
    return float(torch.cat(correct).float().mean())


def fit(out,table,keys,query,verify):
    model = fresh(table)
    rows,rate = schedule()
    file = out/'train.npz'
    levels = [validate(model,keys,query)]
    print('start',levels,flush=True)
    if not verify:
        opt = torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01,fused=True)
        history = []
        start = time.perf_counter()
        for i,lr in enumerate(rate,1):
            idx = rows[i-1]
            history.append(update(model,opt,keys[idx],query[idx],lr))
            if i%256==0:
                block = torch.stack(history[-256:]).cpu().numpy()
                assert np.isfinite(block).all()
                print(i,'nats and norm',block.mean(0),'elapsed',round(time.perf_counter()-start,1))
            if i in CHECKS:
                levels.append(validate(model,keys,query))
                print(i,'validation',levels[-1],flush=True)
                assert i!=2048 or levels[-1]>.05
                torch.save(model.state_dict(),out/f'lookup-{i}.pt')
        elapsed = time.perf_counter()-start
        np.savez(file,rows=rows.cpu().numpy(),rate=rate,history=torch.stack(history).cpu().numpy(),
                 validation=levels,seconds=elapsed)
    else:
        for i in CHECKS[1:]:
            model.load_state_dict(torch.load(out/f'lookup-{i}.pt',map_location='cpu',weights_only=True))
            levels.append(validate(model,keys,query))
        np.testing.assert_array_equal(np.load(file)['validation'],levels)
    assert torch.equal(model.words[:MASK],table[:MASK])
    return model.eval(),dict(validation=levels,seconds=float(np.load(file)['seconds']),
            log=digest(file),weights=[digest(out/f'lookup-{i}.pt') for i in CHECKS[1:]])


def overlap(k,q,w):
    def encode(x):
        bag = np.zeros((len(x),MASK+1),np.float32)
        np.add.at(bag,(np.arange(len(x))[:,None],x),w[x])
        return bag/np.maximum(np.linalg.norm(bag,axis=1,keepdims=True),1.e-6)
    # One query per story. No all-pairs candidate matrix.
    return encode(k)@encode(q[None,:])[0]


@torch.no_grad()
def embed(model,ids,side):
    learned,mean = [],[]
    for part in torch.as_tensor(ids,device='cuda',dtype=torch.long).split(512):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            learned.append(model(part,side))
            mean.append(F.normalize(model.words[part].sum(1),dim=1))
    return torch.cat(learned),torch.cat(mean)


def choose(arms,offset):
    pos = {}
    assert np.all(np.diff(offset)>0)
    for arm,scores in arms.items():
        picks = []
        for a,b in zip(offset[:-1],offset[1:]):
            idx = np.argsort(-scores[a:b],kind='stable')[:8]
            picks.append(np.pad(idx+a,(0,8-len(idx)),constant_values=-1))
        pos[arm] = np.stack(picks)
    length = np.diff(offset)
    pos['Shift'] = np.where(pos['Learned']<0,-1,
        ((pos['Learned'].T-offset[:-1]+length//2)%length+offset[:-1]).T)
    return pos


@torch.no_grad()
def rank(model,views,q,borders,w):
    (k,m),(z,u) = embed(model,views,0),embed(model,q,1)
    row = torch.as_tensor(np.repeat(np.arange(len(q)),np.diff(borders)),device='cuda')
    parts = [overlap(views[a:b],q[i],w) for i,(a,b) in enumerate(zip(borders[:-1],borders[1:]))]
    scores = dict(Learned=(k*z[row]).sum(1).cpu().numpy(),Mean=(m*u[row]).sum(1).cpu().numpy(),
                  Bag=np.concatenate(parts))
    assert all(np.isfinite(s).all() for s in scores.values())
    return scores,choose(scores,borders)
