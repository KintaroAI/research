"""F00033. Do specialists help if formatting no longer gives away the source?"""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch

import matched_text as text
import tiny_experts as te
import two_paths as paths
from private_path import gpu_predict

SOURCES = 'SGH'
PAIRS = ('SG','GH')
STEPS = 2048
NAMES = dict(S='Shakespeare', G='GPT-4 stories', H='GPT-3.5 stories')


def tensor(raw, device):
    return torch.frombuffer(bytearray(raw),dtype=torch.uint8).to(device)


def models(train, probes, device='cuda'):
    streams = {k:tensor(v,device) for k,v in train.items()}
    fixed = {k:tensor(v,device).unfold(0,te.T+1,te.T).long() for k,v in probes.items()}
    order = {k:te.starts(len(train[k]),STEPS,te.SEED+i).to(device)
             for i,k in enumerate(SOURCES)}
    return streams, fixed, order


def schedule(name, length=STEPS):
    for step in range(length):
        for key in name:
            yield key, step


def train_or_check(name, train, probe, order, folder, verify):
    net = te.Model(200,0,te.SEED).cuda()
    opt = te.optimizer(net)
    records = []
    step = 0
    offsets = torch.arange(te.T+1,device='cuda')
    for key,i in schedule(name):
        step += 1
        if not verify:
            seq = train[key][order[key][i,:,None]+offsets].long()
            loss = te.train_step(net,opt,seq,step)
            if step%128==0:
                assert math.isfinite(float(loss))
        if i+1 not in (128,512,1024,STEPS) or key!=name[-1]:
            continue
        filename = folder/f'{name}-{step}.pt'
        if verify:
            state = torch.load(filename,map_location='cuda',weights_only=True)
            assert state['step']==step and state['stage']==str(step)
            net.load_state_dict(state['model'])
        else:
            te.checkpoint(folder,name,str(step),net,opt,step)
        scores = {k:te.evaluate(net,probe[k])[0]['bpb'] for k in SOURCES}
        assert all(math.isfinite(v) for v in scores.values())
        records.append(dict(step=step,per_source=i+1,bpb=scores,model=te.model_hash(net)))
        print(name, step, {k:round(v,4) for k,v in scores.items()}, flush=True)
        if i+1==512 and any(scores[k]>4.5 for k in name):
            return None,records
    return net.eval(), records


def table(raw):
    # All complete adjacent pairs occur at least once in the training batches.
    arr = np.frombuffer(raw,dtype=np.uint8).astype(np.int32)
    counts = np.bincount(arr[:-1]*256+arr[1:],minlength=65536).reshape(256,256)
    smoothed = counts.astype('float64')+.5
    return -np.log2(smoothed/smoothed.sum(axis=1,keepdims=True))


def proxy(trace, pair, tables):
    arr = np.frombuffer(b'\n'+trace,dtype=np.uint8)
    cost = np.stack([tables[k][arr[:-1],arr[1:]] for k in pair],axis=1)
    # The starting newline has no history in any normalized training corpus.
    return paths.filter_prior(cost)


def selectors(cost, prior, joint):
    w = paths.filter_prior(cost)
    return dict(joint=joint, half=paths.mix_loss(cost,.5), mixture=paths.mix_loss(cost,w),
                hard=cost[np.arange(len(w)), (w>.5).astype(int)],
                bigram=cost[np.arange(len(w)), (prior>.5).astype(int)]), w


def summarize(cost, prior, joint, labels, splice):
    values, w = selectors(cost,prior,joint)
    # Below this line labels and boundaries are for evaluation only.
    values['source'] = cost[np.arange(len(labels)),labels]
    assert all(np.isfinite(v).all() for v in values.values())
    scores = {name:[float(x[labels==0].mean()),float(x[labels==1].mean()),float(x.mean())]
              for name,x in values.items()}
    switch = np.r_[False, labels[1:]!=labels[:-1]]
    assert not (switch & ~splice).any()
    same = splice & ~switch
    def traffic(p):
        win = p>.5
        flip = np.r_[False, np.diff(win)]
        def revisit(mask):
            idx = np.flatnonzero(mask)[:,None]+np.arange(16)
            idx = idx[idx<len(labels)]
            # End the after-splice window at the next splice, even on a short tail.
            positions = np.arange(len(labels))
            start = np.maximum.accumulate(np.where(splice,positions,0))
            idx = idx[(idx-start[idx] < 16) & mask[start[idx]]]
            idx = np.unique(idx)
            return dict(n=int(len(idx)),match=float((win[idx]==labels[idx]).mean()),
                        flips=int(flip[idx].sum()))
        return dict(match=float((win==labels).mean()), flips=int(flip.sum()),
                    after_switch=revisit(switch), after_same=revisit(same))
    return dict(scores=scores,changes=int(switch.sum()), same=int(same.sum()),
                hard=traffic(w), bigram=traffic(prior))


def gate(rows):
    for order in (0,1):
        s = rows[f'512-{order}']['scores']
        if min(s['joint'][2],s['half'][2])-s['mixture'][2] < .03:
            return False
        if any(s['mixture'][k] - s['joint'][k] > .03 for k in (0,1)):
            return False
    return True


def experiment(a):
    te.configure()
    train, probes, metadata = text.corpora()
    assert sorted(train)==sorted(probes)==sorted(SOURCES)
    assert all(len(v)==text.TRAIN for v in train.values())
    assert all(len(v)==text.PROBE for v in probes.values())
    stream, fixed, order = models(train, probes)
    verify = a.action=='verify'
    out = a.out
    out.mkdir(exist_ok=True,parents=True)
    prefix = dict(data=metadata,seed=te.SEED,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
                  script={Path(x).name:te.digest(Path(x).read_bytes()) for x in
                          [__file__,text.__file__,paths.__file__,te.__file__]},
                  order={k:te.digest(t.cpu().numpy().tobytes()) for k,t in order.items()})
    report = dict(prefix,records={},pairs={})
    if (out/'summary.json').exists():
        last = json.loads((out/'summary.json').read_text())
        assert all(last[k] == v for k,v in prefix.items())
    else:
        assert not verify
        last = report.copy()
    nets = {}
    for name in [*SOURCES,*PAIRS]:
        replay = verify or name in last['records']
        net, rec = train_or_check(name,stream,fixed,order,out,replay)
        if replay:
            assert last['records'][name]==rec
        report['records'][name]=rec
        if net is None:
            report['stop']='early learning failure in '+name
            if not verify:
                te.save_json(out,report)
            else:
                assert report==last
            return
        nets[name]=net
        if not replay:
            te.save_json(out,report)
    tables = {k:table(raw) for k,raw in train.items()}
    for pair in PAIRS:
        rows = {}
        for scale in (64,512):
            for first in (0,1):
                key = f'{scale}-{first}'
                raw,labels,splice = text.stream(pair,probes,scale,first)
                costs = np.stack([gpu_predict(nets[k],raw) for k in pair],axis=1)
                joint = gpu_predict(nets[pair],raw)
                prior = proxy(raw,pair,tables)
                rows[key] = dict(summarize(costs,prior,joint,labels,splice),hash=te.digest(raw))
                cache = out/f'{pair}-{key}.npz'
                arrays = dict(cost=costs,joint=joint,prior=prior,labels=labels,splice=splice)
                if verify:
                    with np.load(cache) as saved:
                        for k,v in arrays.items():
                            np.testing.assert_array_equal(v,saved[k])
                else:
                    np.savez_compressed(cache,**arrays)
        report['pairs'][pair] = dict(passed=gate(rows),rows=rows)
        print(pair,'passed',gate(rows),flush=True)
    if verify:
        assert report==last
    else:
        te.save_json(out,report)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['run','verify','page'])
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.action=='page':
        from writing_page import render
        render(args.out)
    else:
        experiment(args)
