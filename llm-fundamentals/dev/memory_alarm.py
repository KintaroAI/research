"""F00035. Two scalar online alarms. No corpus or clock input except the running count."""
import argparse
from collections import deque
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch

import tiny_experts as te
import two_paths as tp
import matched_writing as mw
import matched_text as text
import block_writing as bw
from private_path import gpu_predict

MEASURES = ('raw','excess')
ORDER = ('SS','GG','HH','SG','GS','GH','HG')


class Alarm:
    def __init__(self):
        self.values = deque(maxlen=132)
        self.t = 0
        self.first = None

    def observe(self, value):
        assert math.isfinite(value)
        self.t += 1
        self.values.append(value)
        if len(self.values)<132 or self.first is not None:
            return False
        total = list(self.values)
        past, recent = total[:-4], total[-4:]
        baseline = sum(past)/128
        sd = math.sqrt(sum((x-baseline)**2 for x in past)/128)
        limit = baseline + max(.1,3*sd)
        if sum(recent)/4 > limit:
            self.first = dict(step=self.t, saved=(self.t-4)//16*16,
                              baseline=baseline, limit=limit, actual=sum(recent)/4)
            return True
        return False


def signals(logits, loss):
    with torch.no_grad():
        lp = logits.detach().log_softmax(-1)
        entropy = -(lp.exp()*lp).sum(-1).mean()
        return (torch.stack((loss.detach(),loss.detach()-entropy))/math.log(2)).double().tolist()


def update(model, opt, seq, step):
    # Identical update to F00033, plus a read-only observation of the pre-update scores.
    model.train()
    for group in opt.param_groups:
        group['lr']=.001*min(1.,step/64)
    opt.zero_grad(set_to_none=True)
    logits,_=model(seq[:,:-1])
    loss = te.losses(logits,seq[:,1:]).mean()
    observed = signals(logits,loss)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return observed


def weights(model):
    return {k:v.detach().clone() for k,v in model.state_dict().items()}


class Monitor:
    def __init__(self):
        self.alarms = [Alarm() for _ in MEASURES]
        self.recent = {}
        self.saved = {}
        self.log = []  # Measurement only. The two alarms read only their own capped queues.

    def tick(self, values, net):
        for name, alarm, x in zip(MEASURES,self.alarms,values,strict=True):
            if alarm.observe(x):
                self.saved[name] = self.recent[alarm.first['saved']]
        t = self.alarms[0].t
        if t%16 == 0:
            self.recent = {k:v for k,v in self.recent.items() if k>=t-16}
            self.recent[t] = weights(net)
        self.log.append(values)


def train_phase(model,opt,monitor,data,starts,expected):
    offsets = torch.arange(te.T+1,device='cuda')
    for step,ids in enumerate(starts.unbind(),1):
        seq = data[ids[:,None]+offsets].long()
        observed = update(model,opt,seq,monitor.alarms[0].t+1)
        monitor.tick(observed, model)
        if step in expected:
            assert te.model_hash(model) == expected[step], (step, 'model trajectory mismatch')


def train(out, data, order, reference, blocks):
    with torch.no_grad():
        assert all(t.shape==(4096,16) for t in order.values())
    for old in mw.SOURCES:
        net = te.Model(200,0,te.SEED).cuda()
        opt = te.optimizer(net)
        monitor = Monitor()
        expected = {x['step']:x['model'] for x in reference['records'][old]}
        train_phase(net,opt,monitor,data[old],order[old][:2048],expected)
        initial = {k:copy.deepcopy(v) for k,v in
                   dict(model=net.state_dict(),opt=opt.state_dict(),monitor=monitor).items()}
        print(old, 'trajectory passed', [a.first for a in monitor.alarms],flush=True)
        for key in (pair for pair in ORDER if pair[0]==old):
            new = key[1]
            net.load_state_dict(initial['model'])
            opt.load_state_dict(copy.deepcopy(initial['opt']))
            monitor = copy.deepcopy(initial['monitor'])
            start = 0 if old!=new else 2048
            expected = ({x['step']:x['model'] for x in blocks['arms'][key]['records']}
                        if old!=new else {})
            train_phase(net,opt,monitor,data[new],order[new][start:start+2048],expected)
            np.save(out/f'{key}.npy',np.asarray(monitor.log))
            torch.save(dict(final=weights(net),saved=monitor.saved,
                       alarms=[a.first for a in monitor.alarms]),out/f'{key}.pt')
            print(key,[None if a.first is None else a.first['step'] for a in monitor.alarms], flush=True)


def audit_signal(x):
    # Independent vectorized threshold crossing on the recorded per-update scalar.
    assert x.shape==(4096,) and np.isfinite(x).all()
    rolling = np.lib.stride_tricks.sliding_window_view(x,132)
    baseline = rolling[:,:128].mean(axis=1)
    limit = baseline + np.maximum(.1,3*rolling[:,:128].std(axis=1))
    flag = np.flatnonzero(rolling[:,128:].mean(axis=1)>limit)
    if not len(flag):
        return None
    i = int(flag[0])
    return dict(step=i+132,saved=i//16*16+128,baseline=float(baseline[i]),
                limit=float(limit[i]),actual=float(rolling[i,-4:].mean()))


def measure(final, saved, key, probes, blocks):
    pair = blocks['arms'][key]['pair']
    rows = {}
    for first in (0,1):
        raw, labels, _ = text.stream(pair,probes,512,first)
        old = labels==pair.index(key[0])
        end = gpu_predict(final,raw)
        if saved is not None:
            cost = np.stack((gpu_predict(saved,raw),end),axis=1)
            score = tp.mix_loss(cost,tp.filter_prior(cost))
        else:
            score = end
        ref = blocks['arms'][key]['mixed'][f'512-{first}']['scores']
        values = {}
        for k,mask in [('old',old),('new',~old),('all',np.ones_like(old))]:
            assert abs(float(end[mask].mean())-ref['final'][k])<1e-12
            values[k] = float(score[mask].mean())
            values[k+'_cost'] = values[k]-ref['filter'][k]
        rows[str(first)] = values
    return rows


def summarize(out,probes,reference,blocks):
    result = {}
    for key in ORDER:
        data = torch.load(out/f'{key}.pt',weights_only=True,map_location='cuda')
        log = np.load(out/f'{key}.npy')
        final = te.Model(200,0).cuda().eval()
        final.load_state_dict(data['final'])
        matched = key[0]==key[1]
        if not matched:
            assert te.model_hash(final) == blocks['arms'][key]['records'][-1]['model']
        record = {}
        for i,name in enumerate(MEASURES):
            alarm = audit_signal(log[:,i])
            actual = data['alarms'][i]
            assert (alarm is None) == (actual is None)
            saved = None
            if alarm:
                assert (actual['step'],actual['saved'])==(alarm['step'],alarm['saved'])
                assert all(abs(actual[k]-alarm[k])<1e-10 for k in alarm)
                saved = te.Model(200,0).cuda().eval()
                saved.load_state_dict(data['saved'][name])
                if actual['saved']==2048:
                    assert te.model_hash(saved)==reference['records'][key[0]][-1]['model']
            else:
                assert name not in data['saved']
            row = dict(alarm=actual, hash=None if saved is None else te.model_hash(saved))
            if not matched:
                row['mixed'] = measure(final,saved,key,probes,blocks)
                row['worst_cost'] = max(v[k+'_cost'] for v in row['mixed'].values() for k in ('old','new'))
            record[name]=row
        result[key]=record
    passing = {}
    for name in MEASURES:
        quiet = all(result[k][name]['alarm'] is None for k in ('SS','GG','HH'))
        timely = all(result[k][name]['alarm'] and 2049<=result[k][name]['alarm']['step']<=2056
                     for k in ('SG','GS'))
        accurate = all(result[k][name]['worst_cost']<=.03 for k in ('SG','GS'))
        passing[name] = dict(quiet=quiet,timely=timely,accurate=accurate,passed=quiet and timely and accurate,
                             story_alarms=sum(result[k][name]['alarm'] is not None for k in ('GH','HG')))
    order = [(v['story_alarms'],i,k) for i,(k,v) in enumerate(passing.items()) if v['passed']]
    return dict(arms=result, decisions=passing, selected=min(order)[2] if order else None)


def experiment(a):
    te.configure()
    train_data,probes,meta = text.corpora()
    ref = json.loads((a.source/'summary.json').read_text())
    blocks = json.loads((a.blocks/'summary.json').read_text())
    assert meta==ref['data'] and ref['order']==blocks['order']
    data = {k:mw.tensor(v,'cuda') for k,v in train_data.items()}
    order = {k:te.starts(len(train_data[k]),4096,te.SEED+i).cuda() for i,k in enumerate(mw.SOURCES)}
    assert {k:te.digest(v[:2048].cpu().numpy().tobytes()) for k,v in order.items()}==ref['order']
    if a.action=='run':
        if a.out.exists() and any(a.out.iterdir()):
            raise FileExistsError('Use an empty folder')
        a.out.mkdir(exist_ok=True, parents=True)
        train(a.out,data,order,ref,blocks)
    report = summarize(a.out,probes,ref,blocks)
    report.update(script=te.digest(Path(__file__).read_bytes()),data=meta,
                  device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                  order={k:te.digest(v.cpu().numpy().tobytes()) for k,v in order.items()})
    print(report['decisions'],flush=True)
    if a.action=='run':
        te.save_json(a.out,report)
    else:
        assert report==json.loads((a.out/'summary.json').read_text())


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['run','verify','page'])
    for name in ('source','blocks','out'):
        p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    if args.action=='page':
        from alarm_page import render
        render(args.out)
    else:
        experiment(args)
