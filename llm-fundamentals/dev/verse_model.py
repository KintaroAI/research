"""F103. Character windows, small GPTs, and one optimizer per competing writer."""
import copy
import hashlib
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SOURCE = Path(__file__).resolve().parents[1]/'00001-karpathy-gpt-local/input.txt'
WIDTHS = (32, 48, 64, 96, 136)
V, T, B, P, SEED = 65, 128, 25, 32, 2701
STEPS = (625, 1250, 2500, 5000, 7500, 10000)


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def prepare(out):
    raw = SOURCE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == '86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed'
    out.mkdir(parents=True, exist_ok=True)
    lo, hi = int(.8*len(raw)), int(.9*len(raw))
    alphabet, encoded = np.unique(np.frombuffer(raw, np.uint8), return_inverse=True)
    assert len(alphabet) == V
    seen = {raw[k:k+48] for k in range(lo-47)}

    def valid(i, n):
        return all(raw[k:k+48] not in seen for k in range(i, i+n-47))

    rng = np.random.default_rng(2930)
    dev = [i for i in range(lo, hi-128, 129) if valid(i, 129)]
    test = [i for i in range(hi, hi+65536-128, 129) if valid(i, 129)]
    # One prompt in each 448-character segment, alternating word and line boundaries.
    writing = []
    for i in range(100):
        start = hi+65536+448*i
        boundary = 32 if i % 2 == 0 else 10
        choices = [j for j in range(start, start+193) if raw[j+127] == boundary and valid(j, 256)]
        if choices:
            writing.append(int(rng.choice(choices)))
        else:
            writing.append(None)
    # If a long line or a training match emptied a segment, use an unused gap.
    used = set(k for i in writing if i is not None for k in range(i, i+256))
    for i, pos in enumerate(writing):
        if pos is not None:
            continue
        for j in range(hi+65536, len(raw)-255):
            if raw[j+127] != (32 if i % 2 == 0 else 10) or any(k in used for k in range(j, j+256)):
                continue
            if valid(j, 256):
                writing[i] = j
                used.update(range(j,j+256))
                break
    assert None not in writing and len(used) == 25600 and min(len(dev),len(test)) >= 384
    rng.shuffle(writing)
    # Place both delimiter types in each successive rating packet.
    for group in np.array_split(writing, 3):
        assert min(sum(raw[j+127] == c for j in group) for c in (32,10)) >= 2
    train = np.random.default_rng(2931).integers(lo-128, size=(10000, B))
    np.savez_compressed(out/'data.npz', alphabet=alphabet, text=encoded.astype(np.uint8),
                        train=train, dev=dev[:384], test=test[:384], writing=writing)
    print('corpus',len(raw), lo,hi, 'clean windows', len(dev), len(test),'writing',len(writing))


def get_data(out, device):
    with np.load(out/'data.npz') as a:
        data = torch.as_tensor(a['text'], device=device, dtype=torch.long)
        return {key: data.unfold(0, 256 if key=='writing' else 129, 1)[torch.as_tensor(a[key],device=device)]
                for key in ('train','dev','test','writing')}


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3*d, bias=False)
        self.proj = nn.Linear(d,d)
        self.ff = nn.Sequential(nn.Linear(d,4*d), nn.ReLU(), nn.Linear(4*d,d))

    def forward(self,x):
        b,t,d = x.shape
        q,k,v = self.qkv(self.norm1(x)).view(b,t,3,4,d//4).permute(2,0,3,1,4).unbind(0)
        a = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x = x + self.proj(a.transpose(1,2).reshape(b,t,d))
        return x + self.ff(self.norm2(x))


class Writer(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.d = d
        self.embed, self.pos = nn.Embedding(V,d), nn.Embedding(T,d)
        self.core = nn.Sequential(Block(d), Block(d), nn.LayerNorm(d), nn.Linear(d,V))

    def forward(self,x):
        return self.core(self.embed(x) + self.pos.weight[:x.shape[1]])


def errors(net,rows):
    return F.cross_entropy(net(rows[:,:-1]).transpose(1,2),rows[:,1:],reduction='none')


def optimizer(net):
    return torch.optim.AdamW(net.parameters(), lr=.001, fused=True)


def save(path, group):
    torch.save([dict(d=net.d, model=net.state_dict(), opt=opt.state_dict()) for net,opt in group],path)


def load(path,device):
    group = []
    for entry in torch.load(path, weights_only=True, map_location='cpu'):
        net = Writer(entry['d']).to(device)
        net.load_state_dict(entry['model'])
        opt = optimizer(net)
        opt.load_state_dict(entry['opt'])
        group.append((net,opt))
    return group


@torch.no_grad()
def fork(group, seed):
    noise = torch.Generator().manual_seed(seed)
    children = []
    for parent in group:
        a,b = copy.deepcopy(parent),copy.deepcopy(parent)
        for x,y in zip(a[0].parameters(), b[0].parameters()):
            delta = torch.randn(x.shape, generator=noise).to(x.device)
            delta *= .001*x.norm()/delta.norm()
            x.add_(delta)
            y.sub_(delta)
        children.extend([a,b])
    return children


def tick(group, rows, gate=None):
    losses = [errors(net,rows) for net,_ in group]
    costs = torch.stack([loss[:,:P].detach().mean(1) for loss in losses],1)
    if gate is not None:
        costs.masked_fill_(~gate, torch.inf)
    winners = costs.argmin(1)
    active = range(1) if len(group)==1 else winners.unique().tolist()
    for i in active:
        opt = group[i][1]
        opt.zero_grad(set_to_none=True)
        loss = losses[i] if len(group)==1 else losses[i][winners==i]
        loss.mean().backward()
        opt.step()
    return winners, costs


@torch.no_grad()
def inspect(group, rows, gate=None):
    loss = torch.stack([torch.cat([errors(net, r) for r in rows.split(128)]) for net,_ in group],2)
    costs = loss[:,:P].mean(1)
    if gate is not None:
        costs.masked_fill_(~gate,torch.inf)
    win = costs.argmin(1)
    scores = loss[:,P:].double().mean(1)/math.log(2)
    bpc = scores.gather(1,win[:,None]).mean().item()
    assert math.isfinite(bpc)
    return bpc, dict(loss=loss.cpu().numpy(),win=win.cpu().numpy())


def fit(out,name,group,data,start,end,selector=None):
    now = time.monotonic()
    first = group[0][0]
    if start:
        for _,opt in group:
            opt.param_groups[0]['lr'] = .0003
    count = sum(x.numel() for x in first.parameters())
    state = dict(parameter_count=count, device=torch.cuda.get_device_name(), steps=[], bpc=[], dev=[])
    gates = {k:selector(v[..., :33]) if selector else None for k,v in data.items() if k!='writing'}
    traces, costs = [], []
    for i in range(start,end):
        gate = gates['train']
        w,c = tick(group,data['train'][i],None if gate is None else gate[i])
        traces.append(w)
        costs.append(c)
        if i+1 in STEPS:
            state['steps'].append(i+1)
            for k in ['test','dev']:
                bpc,check = inspect(group,data[k],gates[k])
                state['bpc' if k=='test' else k].append(bpc)
                np.savez_compressed(out/f'{name}-{i+1}-{k}.npz',**check)
            save(out/f'{name}-{i+1}.pt',group)
            traffic = torch.stack(traces).cpu().numpy()
            state.update(seconds=time.monotonic()-now,
                         counts=np.bincount(traffic.ravel(),minlength=len(group)).tolist(),
                         updates=[int((traffic==j).any(1).sum()) for j in range(len(group))])
            dump(out/f'{name}.json',state)
            print(name, i+1,'test',state['bpc'][-1], 'dev',bpc, state['counts'],round(state['seconds'],2),flush=True)
    np.savez_compressed(out/f'{name}-train.npz',win=traffic,cost=torch.stack(costs).cpu().numpy())
