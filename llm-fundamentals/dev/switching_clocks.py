"""F00073. Predict from earlier errors under an unknown rate of source changes."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

import identical_endings as f70
from identical_endings import f42, f46, filter25, overlap

BASE = '26f4cc84cd6d2af09db6951d441a9f626fbcb571dcb58411e3b739c2abec6826'
SHARE = 1/1024
FIXED = ('Slow','Fast','Equal')
METHODS = FIXED + ('Average','Adaptive')
SCHEDULES = ('256','32','long','short')
CHUNK = 16384
N = 20000


def schedule(mode, first):
    """(Source, length) pairs. Sources are for construction and evaluation only."""
    assert mode in SCHEDULES and first in 'SG'
    order = (0,1) if first=='S' else (1,0)
    spans = []
    for i in range(4):
        if mode.isnumeric():
            width = int(mode)
            visits = [[width]*(CHUNK//width)]*2
        else:
            width = 256 if (i%2==0)==(mode=='long') else 32
            visits = []
            for src in range(2):
                rng = np.random.default_rng(2773+2*i+src)
                magnitude = rng.integers(1,width//2+1,size=CHUNK//width//2)
                lengths = np.r_[width-magnitude,width+magnitude]
                rng.shuffle(lengths)
                visits.append(lengths.tolist())
        for j in range(len(visits[0])):
            for src in order:
                spans.append((src,visits[src][j]))
    return spans


def stream(probes, mode, first):
    spans = schedule(mode,first)
    raw, position = [],[0,0]
    for src,n in spans:
        i = position[src]
        raw.append(probes['SG'[src]][i:i+n])
        position[src] += n
    labels = np.repeat(*zip(*spans)).astype(np.uint8)
    raw = b''.join(raw)
    assert position==[65536,65536] and len(raw)==len(labels)==131072
    return raw,labels,spans


def clocks(costs):
    """Pre-answer weights on three fixed rates. Track likelihoods in relative units."""
    assert costs.ndim==2 and costs.shape[1]==3 and np.isfinite(costs).all()
    strengths = np.exp2(costs.min(1,keepdims=True)-costs)
    priors = np.empty_like(strengths)
    s = f = e = 1./3
    for i,(a,b,c) in enumerate(strengths.tolist()):
        priors[i] = (s,f,e)
        s *= a
        f *= b
        e *= c
        factor = (1.-SHARE)/(s+f+e)
        s = s*factor + SHARE/3
        f = f*factor + SHARE/3
        e = e*factor + SHARE/3
    assert np.all(priors>0.)
    np.testing.assert_allclose(priors.sum(1),1.,atol=1e-12,rtol=0)
    return priors


def predict(costs):
    """The only predictor input is a stream of the two revealed snapshot losses."""
    if (costs.ndim!=2 or costs.shape[1]!=2 or np.any(costs<0) or not np.isfinite(costs).all()):
        raise ValueError('Invalid snapshot stream')
    priors = dict(Slow=filter25.filter_prior(costs,switch=1/256),
                  Fast=filter25.filter_prior(costs,switch=1/32),Equal=np.full(len(costs),.5))
    losses = {k:filter25.mix_loss(costs,v) for k,v in priors.items()}
    w = clocks(np.column_stack(list(losses.values())))
    fixed = np.column_stack(list(priors.values()))
    priors['Average'] = fixed.mean(1)
    priors['Adaptive'] = (fixed*w).sum(1)
    for k in ('Average','Adaptive'):
        losses[k] = filter25.mix_loss(costs,priors[k])
    assert all(np.isfinite(v).all() and v.min()>=0 for v in losses.values())
    assert all(np.all((v>=0)&(v<=1)) for v in priors.values())
    return losses,priors,w


def bound(n):
    """Per-character loss above the best fixed clock via its no-change path."""
    return (math.log2(3)-(n-1)*math.log2(1.-SHARE+SHARE/3))/n


def region(mask, losses, priors, w, labels):
    n = int(mask.sum())
    assert n
    scores = {name:float(a[mask].mean()) for name,a in losses.items()}
    align = {name:float(np.where(labels[mask]==1,x[mask],1.-x[mask]).mean())
             for name,x in priors.items()}
    return dict(n=n,scores=scores,alignment=align,clock=w[mask].mean(0).tolist(),
                best=min(FIXED,key=scores.get))


def matched(train, rows, labels, age, losses):
    ids = overlap.code(rows,8)
    intact = age>=8
    common = np.intersect1d(ids[intact & (labels==0)],ids[intact & (labels==1)])
    conflicts = f70.histories(train,common)['conflict']
    sources = {}
    for j,k in enumerate('SG'):
        mask = (labels==j) & intact & np.isin(ids,conflicts)
        idx = np.searchsorted(conflicts,ids[mask])
        counts = np.bincount(idx,minlength=len(conflicts))
        assert len(conflicts)>0 and np.all(counts>0)
        sources[k] = dict(n=int(mask.sum()),scores={
            name:float((np.bincount(idx,weights=v[mask])/counts).mean())
            for name,v in losses.items()})
    mean = {name:.5*(sources['S']['scores'][name]+sources['G']['scores'][name]) for name in METHODS}
    return dict(histories=len(conflicts),mean=mean,**sources)


def timeline(losses,w,labels,age):
    """512-character bins for the viewer only. First bin omits the eight warm-up inputs."""
    series = []
    for start in range(0,131072,512):
        use = slice(max(0,start-8),start+504)
        series.append(dict(start=start,n=len(w[use]),clock=w[use].mean(0).tolist(),
                           scores=[float(losses[k][use].mean()) for k in METHODS],
                           switches=int(np.count_nonzero(age[use]==0)),stories=int(labels[use].sum())))
    return series


def summarize(raw, hidden, spans, train, rows, losses, priors, w):
    targets = np.arange(8,len(raw))
    labels = hidden[8:]
    age = filter25.ages(hidden)[8:]
    after = targets>=spans[0][1]
    masks = dict(all=np.ones(len(labels),bool), S=labels==0,G=labels==1,
                 early=after&(age<8), later=after&(age>=8))
    for lo,hi in [(0,1),(1,4),(4,8),(8,16),(16,32),(32,64),(64,128),(128,512)]:
        mask = after & (age>=lo) & (age<hi)
        if mask.any():
            masks[str(lo)] = mask
    def collect(mask):
        return region(mask,losses,priors,w,labels)
    groups = {k:collect(m) for k,m in masks.items()}
    stretches = []
    for j in range(4):
        use = targets//(CHUNK*2)==j
        x = collect(use)
        stops = np.flatnonzero(use & (age==0))
        if j==0:
            stops = np.r_[-8,stops]
        sizes = np.diff(np.r_[stops,2*CHUNK*(j+1)-8])
        assert sizes.sum()==2*CHUNK
        x.update(mean=float(sizes.mean()),shortest=int(sizes.min()),longest=int(sizes.max()),
                 visits=len(sizes))
        stretches.append(x)
    hindsight = sum(r['scores'][r['best']]*r['n'] for r in stretches)/len(labels)
    return dict(groups=groups,stretches=stretches,hindsight=hindsight,
                conflict=matched(train,rows,labels,age,losses),switches=len(spans)-1,
                timeline=timeline(losses,w,labels,age))


def fixed_reference(base, n, case, raw, costs, losses, priors, report, summary):
    folder = base/f'{n}-{case}.npz'
    with np.load(folder, allow_pickle=False) as x:
        np.testing.assert_array_equal(x['costs'],costs)
        np.testing.assert_array_equal(x['prior'],priors['Slow'])
    ref = summary['arms'][str(n)][case]
    assert f42.te.digest(raw)==ref['raw']
    for k,name in [('Slow','Filter'),('Equal','Equal')]:
        assert f42.te.digest(losses[k].tobytes()) == ref['digests'][name]
        for key,expected in ref['overall'].items():
            if key in ('all','S','G','early','later'):
                assert report['groups'][key]['scores'][k] == expected[name]
        assert report['conflict']['histories']==ref['conflict']['histories']
        assert abs(report['conflict']['mean'][k]-ref['conflict']['mean'][name])<1e-12


def decide(cases):
    decisions = {}
    for name,info in cases.items():
        mixed = name.split('-')[0] in ('long','short')
        groups = info['groups']
        best = groups['all']['best']
        def gain(k,against):
            v = groups[k]['scores']
            return v[against]-v['Adaptive']
        delta = gain('all',best)
        source = {k:gain(k,best) for k in 'SG'}
        passed = (delta>=.005 and min(source.values())>=-.01) if mixed else delta>=-.005
        repair = gain('all','Equal')>=.005 if name.startswith('32-') else None
        decisions[name] = dict(best=best,gain=delta,source=source,vs_equal=gain('all','Equal'),
                               mixed=mixed,passed=passed,repair=repair)
    adaptation = all(x['passed'] for x in decisions.values())
    repair = all(x['repair'] for x in decisions.values() if x['repair'] is not None)
    return dict(cases=decisions,adaptive=adaptation,short=repair)


def execute(args):
    verify = args.action == 'verify'
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(exist_ok=True,parents=True)
    if not verify and any(args.out.iterdir()):
        raise FileExistsError('Choose a fresh output folder')
    assert f46.digest(args.base/'summary.json') == BASE
    prior = json.loads((args.base/'summary.json').read_text())
    assert prior['source']==f70.SOURCE
    ref,raw_train,probes,table = f70.load(args.source)
    training = f70.training_codes(raw_train)
    banks = f70.checkpoints(args.source,N,ref)
    cases, checks = {}, {}
    for mode in SCHEDULES:
        for first in 'SG':
            name = mode+'-'+first
            raw,hidden,spans = stream(probes,mode,first)
            rows = f42.samples(raw)
            scores = f70.forecast(rows[:,:8],table,banks)
            costs = f70.observed(scores,rows[:,8])
            del scores
            losses,priors,w = predict(costs)
            info = summarize(raw,hidden,spans,training,rows,losses,priors,w)
            info.update(raw=f42.te.digest(raw), labels=f42.te.digest(hidden.tobytes()),
                        clocks=f42.te.digest(w.tobytes()),
                        hashes={k:f42.te.digest(x.tobytes()) for k,x in losses.items()})
            if mode.isnumeric():
                fixed_reference(args.base,N,name,raw,costs,losses,priors,info,prior)
            path = args.out/(name+'.npz')
            if verify:
                with np.load(path,allow_pickle=False) as x:
                    np.testing.assert_array_equal(x['costs'],costs)
                    np.testing.assert_array_equal(x['adaptive'],priors['Adaptive'])
                from check_switching_clocks import audit
                checks[name] = audit(mode,first,raw,probes,hidden,spans,costs,losses,priors,
                                     w,info,raw_train,table,banks)
            else:
                np.savez_compressed(path,costs=costs,adaptive=priors['Adaptive'])
            cases[name] = info
            print(name,info['groups']['all']['scores'], 'hindsight',info['hindsight'],flush=True)
    result = dict(source=f70.SOURCE,base=BASE,share=SHARE,bound=bound(131064),
                  methods=METHODS,cases=cases,decision=decide(cases))
    if verify:
        assert json.loads((args.out/'summary.json').read_text()) == json.loads(json.dumps(result))
        (args.out/'audit.json').write_text(json.dumps(checks,indent=2,allow_nan=False)+'\n')
    else:
        f42.te.save_json(args.out,result)
    print(args.action,result['decision'],flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=['run','verify','page'])
    for name in ('source','base','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    args=cli.parse_args()
    if args.action=='page':
        from switching_clocks_page import render
        render(args.out)
    else:
        execute(args)
