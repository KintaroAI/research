"""Evaluation shared by recursive and dense readers. No model receives a cue address."""
import math
import time
import numpy as np
import torch
from torch.nn import functional as F

from recsa_core import predict
from subword_common import stream
from subword_pairs import prepare
from subword_model import Reader


def load_reader(path):
    model = Reader().eval().requires_grad_(False)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return model.cuda()


def panel(f257,cache,f228,f242,nrows=64):
    rows, cases = prepare(f257,cache,f228,f242)
    # All four answers differ in one subword and end at the same position.
    answer = np.array([r['lo'] for r in rows])
    assert np.all(answer==answer[:,:1,:1])
    assert np.all(np.array([r['end'] for r in rows])==answer+1)
    cue = np.array([r['cue'] for r in rows])
    assert np.all(cue[:,:,1]-cue[:,:,0]==1) and np.all(cue[:,0]==cue[:,1])
    assert np.all(cue[:,:,1]<answer[:,:,0])
    i = np.arange(len(rows))
    q = answer[:,0,0]-1
    tgt = cases[i,:, :,q+1]
    assert np.all(tgt[:,0]==tgt[:,1]) and np.all(tgt[:,0,0]!=tgt[:,0,1])
    assert np.all((cases[:,:,0]!=cases[:,:,1]).sum(-1)==1)
    assert np.all((cases[:,0,0]!=cases[:,1,0]).sum(-1)==1)
    assert np.all(cases[i,0,0,cue[:,0,0]]!=cases[i,1,0,cue[:,0,0]])
    x = torch.as_tensor(cases[:,:,0].copy().reshape(-1,1024),device='cuda')
    text = stream(f257,'report')[:nrows*1024+1].astype('i8')
    test = torch.as_tensor(text,device='cuda').unfold(0,1025,1024)
    return (rows, x, torch.as_tensor(q.repeat(2),device='cuda'),
            torch.as_tensor(tgt.reshape(-1,2),device='cuda'),
            torch.as_tensor(cue[:,:,0].reshape(-1),device='cuda'), test)


def trace_names(index, question, cue, batch, counts, exposures):
    def observe(layer, traces):
        # Read only after selection. Keep the exact position by head and layer.
        seen, reads, used = [], [], []
        for part in traces:
            reads.append(sum(valid.sum(-1) for _,_,valid,_ in part))
            used.append(sum(kept.sum(-1) for _,_,_,kept in part))
            _, leaves, _, valid = part[-1]
            seen.append(((leaves==cue[index:index+batch,None,None,None]) & valid).any(-1))
        pos = question[index:index+batch,None]  # shape B,1
        hit = torch.cat(seen,2).gather(2,pos[:,:,None].expand(-1,4,1)).squeeze(-1)
        exposures.append(hit)
        if not index and not layer:
            for data in (reads,used):
                counts.append(torch.cat(data,2)[0,0])
    return observe


@torch.no_grad()
def assess(model, panel, options=None, batch=4):
    """Score both single-ID completions from one causal forward for each prompt."""
    rows, x, q, tgt, cue, test = panel
    dense = options is None
    costs, name, exposure, counts = [], [], [], []
    start = time.perf_counter()
    for i in range(0,len(x),batch):
        inp = x[i:i+batch]
        b = inp.size(0)
        sel = (torch.arange(b,device=x.device), q[i:i+b])
        hits = []
        with torch.autocast('cuda',dtype=torch.bfloat16):
            if dense:
                z = model(inp,sel)
            else:
                observe = trace_names(i,q,cue,b,counts,hits)
                z = predict(model,inp,select=sel,observer=observe,**options)
        if hits:
            exposure.append(torch.stack(hits,1))
        name.append(z.double().log_softmax(-1).gather(-1,tgt[i:i+b])/math.log(2))
    for xy in test.split(batch):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z = model(xy[:,:-1]) if dense else predict(model,xy[:,:-1],**options)
        ce = F.cross_entropy(z.flatten(0,1).double(),xy[:,1:].flatten(),reduction='none')
        costs.append(ce.view(len(xy),-1)/math.log(2))
    data = dict(scores=torch.cat(name).reshape(-1,2,2).cpu().numpy(),
                cost=torch.cat(costs).cpu().numpy())
    if counts:
        data['counts'] = torch.stack(counts).cpu().numpy()
        data['hits'] = torch.cat(exposure).view(len(rows),2,4,4).cpu().numpy()
    print('evaluated',len(rows),'pairs',len(test),'windows',round(time.perf_counter()-start,2),'s')
    return data


def wins(data):
    a,b,c,d = data['scores'].reshape(-1,4).T
    return ((a>b) & (d>c)).astype(float)


def bands(data):
    return [int(a.sum()) for a in np.split(wins(data),[128,256])]


def summary(data):
    hits = wins(data)
    a,b,c,d = data['scores'].reshape(-1,4).T
    out = dict(bands=bands(data),wins=int(hits.sum()),median=float(np.median((a-b+d-c)/2)),
               bits=float(np.mean(data['cost'])))
    if 'counts' in data:
        out.update(reads=data['counts'].mean(-1).tolist(),last=data['counts'][:,-1].tolist(),
                   seen=data['hits'].any((2,3)).mean(),visible=data['hits'].mean((0,1,3)).tolist())
    return out


def compare(a,b,seed=4152):
    rng = np.random.default_rng(seed)
    result = []
    for delta in (wins(a)-wins(b), (b['cost']-a['cost']).mean(1)):
        sample = rng.integers(len(delta),size=(5000,len(delta)))
        low, high = np.quantile(delta[sample].mean(1),[.025,.975])
        result.append([float(delta.mean()),float(low),float(high)])
    return result


def judge(dense, learned, rel):
    (wins,lower,_),(saving,lo,_) = rel
    good = (learned['wins']>=.9*dense['wins'] and
            all(v>=t for v,t in zip(learned['bands'],[80,80,128])) and
            learned['bits']<=dense['bits']+.02)
    decision = 'negative'
    if wins>=-.01 and saving>=-.005 and (wins>=.01 or saving>=.005):
        ok = (wins>=.01 and lower>0) or (saving>=.005 and lo>0)
        decision = 'success' if ok else 'inconclusive'
    return good,decision
