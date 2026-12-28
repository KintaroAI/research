"""C58. Read immutable checkpoints with both original and corrected votes."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from cell_curiosity import BATCH, WIDTH, joint, metrics
from live_practice import CHECKS, POLICIES, SEEDS, STEPS, corrected_table, stream
from prototype_swaps import assignments
from live_page import page

READOUTS = ('Original','Adjusted')


def group(x,cells):
    ids=assignments(x,cells)
    counts=torch.tensor([c['counts'] for c in cells],dtype=torch.float64)
    votes=counts/counts.sum(2,keepdim=True)
    normal,adj = [v[torch.arange(len(cells))[:,None],ids].mean(0)
                  for v in (votes,corrected_table(counts))]
    return dict(Original=normal,Adjusted=adj)


def frozen(states,x,y):
    previous={}
    results={}
    pair=4*y[:,0]+y[:,1]
    total=[torch.bincount(t,minlength=4).tolist() for t in y.T]
    for t in CHECKS:
        key=str(t)
        readouts, practice=[],[]
        for s,cells in enumerate(states[key]):
            readouts.append(group(x[:,s*WIDTH:(s+1)*WIDTH],cells))
            observed=(torch.tensor([c['counts'] for c in cells]).long()-1).sum(1)
            assert (observed==observed[0]).all() and int(observed[0].sum())==t
            practice.append(observed[0].tolist())
        scores=results[key]={}
        for name in READOUTS:
            left,right=[r[name] for r in readouts]
            p=joint(left,right)
            brier,acc=metrics(p,pair)
            correct=p.argmax(1)==pair
            assert int(correct.sum())==acc*len(pair)
            hits=[]
            for target,pred in zip(y.T,(left,right),strict=True):
                hits.append(torch.bincount(target[pred.argmax(1)==target],minlength=4).tolist())
            old=previous.get(name,correct)
            scores[name]=dict(correct=int(correct.sum()),brier=brier,lost=int((old&~correct).sum()),
                              gained=int((correct&~old).sum()),practice=practice,hits=hits,totals=total)
            previous[name]=correct
        if len(results)==1:
            assert scores['Original']==scores['Adjusted'] and scores['Adjusted']['brier']==15/16
    return results


def changed(a,b):
    return [i for i,(u,v) in enumerate(zip(a,b,strict=True),1) if u['chosen']!=v['chosen']]


def verdict(data,choices,control,t):
    rows=[r['runs'] for r in data]
    pairs=[(r['Corrected'][str(t)]['Adjusted'],r[control][str(t)]['Adjusted']) for r in rows]
    if all(a['brier']<b['brier'] and a['correct']>=b['correct'] for a,b in pairs) and all(
            any(j<=t for j in changed(c['Corrected'],c[control])) for c in choices):
        return 'gain'
    if all(a['brier']>b['brier'] for a,b in pairs):
        return 'harm'
    return 'inconclusive'


@torch.no_grad()
def score(out):
    if not __debug__:
        raise RuntimeError('Enable assertions')
    torch.set_num_threads(1)
    data,choices,files=[],[],[]
    for seed in SEEDS:
        x,y=stream(seed)
        runs,traces={},{}
        for policy in POLICIES:
            path=out/f'{seed}-{policy}.json'
            files.append(path)
            r=json.loads(path.read_bytes())
            assert r['seed']==seed and r['policy']==policy and len(r['steps'])==STEPS
            traces[policy]=r['steps']
            runs[policy]=frozen(r['states'],x[BATCH*STEPS:],y[BATCH*STEPS:])
            for key,m in runs[policy].items():
                print(seed,policy,key,*(f"{v['brier']:.5f} {v['correct']}" for v in m.values()))
        choices.append(traces)
        data.append(dict(seed=seed,runs=runs))
        diff=changed(traces['Corrected'],traces['Shared'])
        print(seed,'different questions',[sum(j<=t for j in diff) for t in CHECKS])
    for control in ('Shared','Random'):
        for t in (64,STEPS):
            print('Corrected vs',control,t,verdict(data,choices,control,t))
    (out/'summary.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    (out/'comparison.html').write_text(page(data,choices))
    with (out/'SHA256SUMS').open('w') as f:
        for path in files+[out/'summary.json',out/'comparison.html']:
            print(sha256(path.read_bytes()).hexdigest(),' '+path.name,file=f)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    score(**vars(parser.parse_args()))
