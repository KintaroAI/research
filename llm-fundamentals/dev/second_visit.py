"""F00037. Can one rolling average replace a saved skill on each change?"""
import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch

from average_alarm import RATE, ma, te, text, mw
import two_paths as tp

ENDS = (173, 430, 747)
CHECK = (0, 173, 181, 301, 430, 438, 558, 747)
ARMS = ('live', 'fixed', 'replace', 'exact')


class Rearm:
    def __init__(self):
        self.window = ma.Alarm()
        self.times = []
        self.t = 0

    def tick(self, adjusted):
        self.t += 1
        if self.window.observe(adjusted):
            self.window = ma.Alarm()
            self.times.append(self.t)
            return True
        return False


def labels(key, change):
    first, second = key
    return second*173 + (first if change else second)*257 + second*317


def restore(a, key, blocks, memory):
    live = te.Model(200,0).cuda()
    opt = te.optimizer(live)
    load = lambda path: torch.load(path, map_location='cuda', weights_only=True)
    state = load(a.blocks/f'{key}-2048.pt')
    assert state['step']==4096
    live.load_state_dict(state['model'])
    opt.load_state_dict(state['optimizer'])
    assert all(int(v['step'])==4096 for v in opt.state.values())
    assert te.model_hash(live)==blocks['arms'][key]['records'][-1]['model']
    slot = copy.deepcopy(live).eval().requires_grad_(False)
    old = load(a.memory/f'{key}.pt')
    slot.load_state_dict(old['saved']['excess'])
    row = memory['arms'][key]['excess']
    assert te.model_hash(slot)==row['hash'] and old['first'][1]['step']==row['step']
    return live,opt,slot


def update(live, opt, sample, step):
    # Return every pre-update cost. A readout can be compared offline because the
    # predictions of saved models have no influence on learning in this experiment.
    live.train()
    opt.zero_grad(set_to_none=True)
    for group in opt.param_groups:
        group['lr'] = .001 * min(1.,step/64)
    logits,_ = live(sample[:,:-1])
    raw = te.losses(logits,sample[:,1:])
    loss = raw.mean()
    values = ma.signals(logits,loss)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(live.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return raw.detach(), values


@torch.no_grad()
def predict(net, seq):
    logits,_ = net(seq[:,:-1])
    return te.losses(logits, seq[:,1:])


def score(matrix):
    assert np.isfinite(matrix).all()
    costs = matrix.astype(np.float64).reshape(-1,len(ARMS)) / math.log(2)
    scores = {'live':costs[:,0]}
    for i, name in enumerate(ARMS[1:],1):
        pair = costs[:,[0,i]]
        scores[name] = tp.mix_loss(pair,tp.filter_prior(pair))
    return scores


def probe(nets, tests):
    costs = {}
    for k in 'SG':
        rows = [torch.stack([predict(net,sample) for net in nets],dim=1)
                for sample in tests[k].split(32)]
        scores = score(torch.cat(rows).cpu().numpy())
        costs[k] = {label:float(x.mean()) for label,x in scores.items()}
    return costs


def means(trace, i, j):
    return {k:float(x[i:j].mean()) for k,x in trace.items()}


def choose(record, null):
    writes = record['writes']
    timely = (len(writes)==2 and 174<=writes[0]<=181 and 431<=writes[1]<=438
              and not null['writes'])
    second = record['second8']
    gain = second['fixed']-second['replace']
    overall = record['both']['fixed']-record['both']['replace']
    worst = max(v['replace']-v['exact'] for t in ('430','747') for v in record['probes'][t].values())
    return dict(timely=timely, first8_gain=gain, both_gain=overall, worst_probe_cost=worst,
                passed=timely and gain>=.03 and overall>=0 and worst<=.03)


def run(a,key,change,blocks,memory,data,tests,order):
    name = key+('-return' if change else '-control')
    live,opt,fixed = restore(a,key,blocks,memory)
    slot,exact = copy.deepcopy(fixed),copy.deepcopy(fixed)
    avg = copy.deepcopy(live).eval().requires_grad_(False)
    nets = [live,fixed,slot,exact]
    cursor = {k:2048 for k in key}
    offsets = torch.arange(te.T+1,device='cuda')
    gate = Rearm()
    traces,observed,held = [],[],{}
    held['0'] = probe(nets,tests)
    for step,source in enumerate(labels(key,change),1):
        if change and step-1 in ENDS[:2]:
            # Privileged diagnostic only. Neither the learner nor the alarm sees this.
            exact.load_state_dict(avg.state_dict())
        ids = order[source][cursor[source]]
        cursor[source] += 1
        sample = data[source][ids[:,None]+offsets].long()
        losses = [predict(net,sample) for net in nets[1:]]
        cost,values = update(live,opt,sample,4096+step)
        traces.append(torch.stack([cost]+losses,dim=1))
        observed.append(values)
        with torch.no_grad():
            torch._foreach_lerp_(list(avg.parameters()),list(live.parameters()),RATE)
        if gate.tick(values[1]):
            slot.load_state_dict(avg.state_dict())
        if step in CHECK:
            held[str(step)] = probe(nets,tests)
    raw = torch.stack(traces).cpu().numpy()
    values = np.array(observed)
    # Independent audit of all first crossings, with a fresh history after each.
    audit = []
    start = 0
    while len(values)-start >= 132:
        tail = values[start:,1]
        x = np.lib.stride_tricks.sliding_window_view(tail,132)
        past = x[:,:128]
        hits = np.flatnonzero(x[:,128:].mean(1) > past.mean(1)+np.maximum(.1,3*past.std(1)))
        if not len(hits):
            break
        start += int(hits[0])+132
        audit.append(start)
    assert audit==gate.times
    np.testing.assert_allclose(raw[:,:,0].mean(1)/math.log(2),values[:,0],rtol=1e-6)
    # Filter each arm ONCE on the full series. No label, visit reset or lookahead.
    trace = {k:cost.reshape(len(raw),-1).mean(1) for k,cost in score(raw).items()}
    if not change:
        np.testing.assert_array_equal(trace['fixed'],trace['exact'])
    log = dict(values=values, **trace)
    file = a.out/f'{name}.npz'
    if a.action=='run':
        np.savez(file,**log)
        te.checkpoint(a.out,name,'747',live,opt,4096+747)
        torch.save(dict(slot=slot.state_dict(),avg=avg.state_dict()),a.out/f'{name}-copy.pt')
    else:
        with np.load(file) as item:
            for k,v in log.items():
                np.testing.assert_array_equal(v,item[k])
        for net,path,field in [(live,'747','model'),(slot,'copy','slot'),(avg,'copy','avg')]:
            state = torch.load(a.out/f'{name}-{path}.pt',map_location='cpu',weights_only=True)[field]
            assert all(torch.equal(v.cpu(),state[k]) for k,v in net.state_dict().items())
    record = dict(writes=gate.times, probes=held, model=te.model_hash(live), copy=te.model_hash(slot),
                  first8=means(trace,173,181), second8=means(trace,430,438),
                  first=means(trace,173,430), second=means(trace,430,747), both=means(trace,173,747))
    print(name,gate.times,record['both'],flush=True)
    return record


def experiment(a):
    te.configure()
    train,probes,meta = text.corpora()
    data,tests,_ = mw.models(train,probes)
    blocks,memory = (json.loads((d/'summary.json').read_text()) for d in (a.blocks,a.memory))
    assert memory['source']['blocks']==te.digest((a.blocks/'summary.json').read_bytes())
    assert memory['selected']=='excess'
    order = {k:te.starts(len(train[k]),4096,te.SEED+i).cuda() for i,k in enumerate(mw.SOURCES)}
    assert {k:te.digest(v[:2048].cpu().numpy().tobytes()) for k,v in order.items()}==blocks['order']
    if a.action=='run':
        if a.out.exists() and any(a.out.iterdir()):
            raise FileExistsError('Use an empty output folder')
        a.out.mkdir(parents=True,exist_ok=True)
    report = dict(arms={}, decisions={}, data=meta, device=torch.cuda.get_device_name(),
                  script=te.digest(Path(__file__).read_bytes()),torch=str(torch.__version__))
    for key in ('SG','GS'):
        arms = {name:run(a,key,name=='return',blocks,memory,data,tests,order)
                for name in ('control','return')}
        assert arms['control']['probes']['173']==arms['return']['probes']['173']
        report['arms'][key]=arms
        report['decisions'][key]=choose(arms['return'],arms['control'])
        print(key,report['decisions'][key],flush=True)
    if a.action=='run':
        te.save_json(a.out,report)
    else:
        assert report==json.loads((a.out/'summary.json').read_text())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['run','verify','page'])
    for name in ('blocks','memory','out'):
        p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    if args.action=='page':
        from visit_page import render
        render(args.out)
    else:
        experiment(args)
