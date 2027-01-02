"""F670. A single Transformer writes the leaves and merges the child events."""
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from . import geometry, panel
from .common import (FIELDS, LENGTHS, answers, configure, decision, dump, gate, known,
                     objective, sha, stats, targets, undo)

WIDTH = 64
SLOTS = 2


class Block(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width,3*width)
        self.out = nn.Linear(width,width)
        self.ff = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,2*width),
                                nn.GELU(),nn.Linear(2*width,width))

    def forward(self,x):
        n,l,w = x.shape
        q,k,v = self.qkv(self.norm(x)).view(n,l,3,4,w//4).transpose(1,3).unbind(2)
        update = F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape_as(x)
        x = x + self.out(update)
        return x + self.ff(x)


class Writer(nn.Module):
    def __init__(self,width=WIDTH,slots=SLOTS):
        super().__init__()
        self.width = width
        self.slots = slots
        self.table = nn.Embedding(10000,width)
        self.queries = nn.Parameter(torch.randn(slots,width)*.2)
        self.kind = nn.Parameter(torch.randn(2,width)*.2)
        self.pos = nn.Parameter(torch.randn(8,width)*.2)
        self.stack = nn.Sequential(Block(width),Block(width),nn.LayerNorm(width))
        self.readout = nn.Linear(slots*width,sum(FIELDS))

    def compress(self,vectors,internal):
        x = vectors + self.pos[:vectors.shape[1]] + self.kind[int(internal)]
        h = self.stack(torch.cat([self.queries.expand(len(x),-1,-1),x],dim=1))
        return h[:,:self.slots].to(torch.float16).float()

    def encode(self,x):
        return self.compress(self.table(x),False)

    def merge(self,x):
        return self.compress(x.reshape(-1,2*self.slots,self.width),True)

    def write(self,x):
        n = x.shape[0]
        wire = self.encode(x.reshape(-1,8))
        while len(wire)>n:
            wire = self.merge(wire)
        assert len(wire)==n
        return wire

    def read(self,wire):
        return self.readout(wire.float().flatten(1))

    def forward(self,x):
        return self.read(self.write(x))


def inputs(roots,split):
    fields = ['x','y','pos','pair','template','family','flip']
    rows = {}
    for k in LENGTHS:
        with np.load(roots/f'{split}{k}.npz') as z:
            rows[k] = {name:z[name] for name in fields}
    return rows


def setup(roots,tok,out,spec,seed,build=Writer,extra=()):
    out.mkdir(exist_ok=False,parents=True)
    cfg = configure(seed)
    geometry.verify(roots)
    net = build().cuda()
    obs = list(extra)
    for k,row in inputs(roots,'study').items():
        assert np.array_equal(panel.parse(row['x'],tok),row['y'])
        obs.append(('files',str(k),2,1))
        picks = np.concatenate([np.flatnonzero(row['pos']==i)[:32] for i in range(k//8)])
        x = targets(row['x'][picks])
        gold = targets(row['y'][picks])
        net.zero_grad(set_to_none=True)
        z = net.write(x)
        logits = net.read(z)
        assert z.shape==(len(x),net.slots,net.width)
        stored = z.detach().cpu().numpy().astype('<f2').tobytes()
        wire = torch.tensor(np.frombuffer(stored,'<f2').reshape(z.shape),device='cuda')
        assert torch.equal(net.read(wire),logits)
        pieces = logits.split(FIELDS,-1)
        for i in (0,2):
            cost = F.cross_entropy(pieces[i], gold[:,i])
            w = net.stack[0].qkv.weight
            grad, = torch.autograd.grad(cost,w,retain_graph=True)
            assert torch.isfinite(grad).all() and grad.norm()>0
        obs.append(('channel',str(k),len(x),1))
    y = row['y'][:4096]
    code = known(y)
    i = np.arange(len(y))
    for key,offset in [('roles',0),('flipped',1),('mention',i%4>=2)]:
        exact = (undo(code[i^offset])==y).all(1)
        obs.append(('exact',key,len(y),exact.mean()))
    dump(out/'setup.json',dict(config=cfg,parameters=sum(p.numel() for p in net.parameters()
                                                        if p.requires_grad),files=geometry.FILES))
    gate(out,spec,obs)


@torch.no_grad()
def predict(net,x):
    net.eval()
    values = np.concatenate([net.write(z).cpu().numpy().astype('<f2') for z in x.split(2048)])
    assert np.isfinite(values).all()
    y = answers(net.read(torch.tensor(values,device='cuda'))).cpu().numpy()
    net.train()
    return values,y


def fit(roots,out,seed,build=Writer,study=None,train=None,steps=8000):
    configure(seed)
    if train is None:
        train = inputs(roots,'train')
    if study is None:
        study = inputs(roots,'study')
    batch = {k:(targets(r['x']),targets(r['y'])) for k,r in train.items()}
    test = {k:targets(row['x']) for k,row in study.items()}
    net = build().cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.001,fused=True)
    rng = np.random.default_rng(seed)
    trace = {}
    start = time.monotonic()
    for step in range(1,steps+1):
        k = LENGTHS[rng.integers(4)]
        x,y = batch[k]
        idx = torch.randint(len(x),(128,),device='cuda')
        opt.zero_grad(set_to_none=True)
        loss = objective(net(x[idx]),y[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        scale = step/200 if step<=200 else .55+.45*math.cos(math.pi*(step-200)/(steps-200))
        opt.param_groups[0]['lr'] = .001*scale
        opt.step()
        if step in (500,2000,steps):
            pred = {k:predict(net,x) for k,x in test.items()}
            exact = {k:float((p==study[k]['y']).all(1).mean()) for k,(_,p) in pred.items()}
            trace[step] = dict(exact=exact,last_loss=loss.item(),elapsed=time.monotonic()-start)
            print('step',step,trace[step])
            dump(out/'training.json',trace)
        elif step%1000==0:
            print('step',step,'last loss',loss.item(),'elapsed',round(time.monotonic()-start,1))
    torch.save(net.state_dict(),out/'writer.pt')
    evaluate(study,pred,out)


def evaluate(study,pred,out):
    result,geometry_table,checking = {},{},{}
    rng = np.random.default_rng(670)
    for k,row in study.items():
        z,p = pred[k]
        np.save(out/f'wire{k}.npy',z)
        arms = dict(writer=p,reverse=p[np.arange(len(p))^1],shuffle=p[rng.permutation(len(p))])
        np.savez(out/f'answers{k}.npz',**arms)
        result[str(k)] = {name:stats(row,v,k) for name,v in arms.items()}
        keys = geometry.normalized(z)
        similarity,_ = geometry.scores(row,k,keys)
        geometry_table[k] = dict(scores=similarity,spread=geometry.spread(keys))
        literal = (p == row['y']).all(1)
        checking[k] = dict(by_template=[int(literal[row['template']==i].sum()) for i in range(8)],
                           identical=int((z[::2]==z[1::2]).all((1,2)).sum()),
                           slots=float(F.cosine_similarity(torch.tensor(z[:,0]).float(),
                                                           torch.tensor(z[:,-1]).float()).mean()))
        print(k,checking[k],similarity['all'])
    dump(out/'results.json',result)
    dump(out/'geometry.json',geometry_table)
    dump(out/'templates.json',checking)
    dump(out/'decision.json',{key:decision(result,key) for key in arms})


def audit(roots,tok,out,seed,build=Writer,study=None):
    from . import audit as independent
    from .geo_audit import scenes, totals, TARGETS
    configure(seed)
    if study is None:
        study = inputs(roots,'study')
    net = build().cuda()
    net.load_state_dict(torch.load(out/'writer.pt',map_location='cpu',weights_only=True))
    report = json.loads((out/'results.json').read_text())
    decisions = json.loads((out/'decision.json').read_text())
    similarity = json.loads((out/'geometry.json').read_text())
    scores = {s:{} for s in decisions}
    rng = np.random.default_rng(670)
    for k,row in study.items():
        x = targets(row['x'])
        z,p = predict(net,x)
        got = np.load(out/f'wire{k}.npy')
        assert got.dtype==np.float16 and np.array_equal(z,got)
        assert np.array_equal(row['y'],panel.parse(row['x'],tok))
        with np.load(out/f'answers{k}.npz') as values:
            assert np.array_equal(p,values['writer'])
            assert np.array_equal(p.reshape(-1,2,3)[:,::-1].reshape(-1,3),values['reverse'])
            assert np.array_equal(p[rng.permutation(len(p))],values['shuffle'])
            for s in scores:
                scores[s][k] = independent.recount(row['y'],values[s],row['family'],row['pos'],k,
                                                  report[str(k)][s])
        # Verify all local cosine decisions as 16x16 scene matrices.
        ix,pos = scenes({key:v.copy() for key,v in row.items()},k)
        value = geometry.normalized(got)[ix].astype('f8')
        gram = value @ value.transpose(0,2,1)
        q = np.arange(16)
        wins = {}
        for key,target in TARGETS.items():
            j = np.repeat(target,2)*2 + q%2
            wins[key] = (gram[:,q,j]-gram[:,q,j^1]>1e-8).reshape(-1,4,4)
        for g,v in totals(wins,pos,k).items():
            assert all(similarity[str(k)]['scores'][g][s]==n for s,n in v.items())
    assert {s:independent.decide(t) for s,t in scores.items()}==decisions
    dump(out/'audit.json',dict(decisions=decisions,counts=scores))
    print('reload, saved channel, group counts, decision and similarity verified')


def run(cmd,roots,base,out,spec):
    tok = base/'exp_00257/001_corpus'
    if cmd=='check':
        return setup(roots,tok,out,spec,670)
    assert sha(spec)==json.loads((out/'qualification.json').read_text())['spec_sha256']
    geometry.verify(roots)
    if cmd=='fit':
        return fit(roots,out,670)
    assert cmd=='audit'
    audit(roots,tok,out,670)


if __name__=='__main__':
    run(sys.argv[1],*map(Path,sys.argv[2:]))
