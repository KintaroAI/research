"""F00036. A slowly moving copy that stops at the first surprise."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

import memory_alarm as ma
from memory_alarm import te, mw, text, MEASURES

RATE = 1 - 2 ** (-1 / 32)


class Average:
    def __init__(self, net):
        self.shadow = copy.deepcopy(net).eval().requires_grad_(False)
        self.alarms = [ma.Alarm(), ma.Alarm()]
        self.saved = {}

    @torch.no_grad()
    def tick(self, net, values):
        torch._foreach_lerp_(list(self.shadow.parameters()), list(net.parameters()), RATE)
        for name, alarm, x in zip(MEASURES, self.alarms, values, strict=True):
            if alarm.observe(x):
                self.saved[name] = ma.weights(self.shadow)


def prefix(key, out, data, order, ref, blocks, observations, last):
    """Stop once all requested copies exist. No change to the learner."""
    net = te.Model(200, 0).cuda()
    opt, track = te.optimizer(net), Average(net)
    target = {r['step']:r['model'] for r in ref['records'][key[0]]}
    target.update({2048+r['step']:r['model'] for r in blocks['arms'][key]['records']})
    offsets = torch.arange(te.T+1, device='cuda')
    # An independent double precision reference for every scalar of the saved copy.
    direct = [p.detach().double() for p in net.parameters()]
    for t in range(1, last+1):
        phase, i = divmod(t-1, 2048)
        source = key[phase]
        seq = data[source][order[source][i,:,None]+offsets].long()
        obs = ma.update(net, opt, seq, t)
        assert np.array_equal(obs, observations[t-1])
        track.tick(net, obs)
        with torch.no_grad():
            torch._foreach_mul_(direct, 1-RATE)
            torch._foreach_add_(direct, list(net.parameters()), alpha=RATE)
        if t in target:
            assert te.model_hash(net) == target[t]
        if any(a.first and a.first['step'] == t for a in track.alarms):
            for p, q in zip(track.shadow.parameters(), direct, strict=True):
                torch.testing.assert_close(p, q.float(), atol=2e-6, rtol=2e-6)
    torch.save(dict(saved=track.saved, first=[a.first for a in track.alarms]), out/f'{key}.pt')
    print(key, 'checked all losses through', last, 'and saved', list(track.saved), flush=True)


def decide(arms):
    choices = {}
    for name in MEASURES:
        silent = all(arms[k][name]['step'] is None for k in ('SS','GG','HH'))
        timely = all(arms[k][name]['step'] is not None and 2049<=arms[k][name]['step']<=2056
                     for k in ('SG','GS'))
        ok = all(arms[k][name]['worst_cost']<=.03 for k in ('SG','GS'))
        choices[name] = dict(quiet=silent, timely=timely, accurate=ok, passed=silent and timely and ok,
                             story_alarms=sum(arms[k][name]['step'] is not None for k in ('GH','HG')))
    valid = [(v['story_alarms'],i,k) for i,(k,v) in enumerate(choices.items()) if v['passed']]
    return choices, min(valid)[2] if valid else None


def experiment(a):
    te.configure()
    train, probes, meta = text.corpora()
    ref, blocks, prior = (json.loads((folder/'summary.json').read_text())
                          for folder in (a.source, a.blocks, a.alarms))
    assert meta == ref['data'] == prior['data'] and ref['order']==blocks['order']
    data = {k:mw.tensor(v,'cuda') for k,v in train.items()}
    order = {k:te.starts(len(train[k]),4096,te.SEED+i).cuda() for i,k in enumerate(mw.SOURCES)}
    assert {k:te.digest(v.cpu().numpy().tobytes()) for k,v in order.items()}==prior['order']
    if a.action=='run':
        if a.out.exists() and any(a.out.iterdir()):
            raise FileExistsError('Use an empty folder')
        a.out.mkdir(exist_ok=True, parents=True)
    arms = {}
    for key in ma.ORDER:
        raw = np.load(a.alarms/f'{key}.npy')
        assert raw.shape==(4096,2)
        alarms = [ma.audit_signal(raw[:,i]) for i in range(2)]
        expected = [prior['arms'][key][m]['alarm'] for m in MEASURES]
        for check, record in zip(alarms,expected):
            assert (check is None) == (record is None)
            if record:
                assert all(abs(value-record[k])<1e-10 for k,value in check.items())
        last = max([al['step'] if al else 0 for al in alarms])
        saved = {}
        if last:
            if a.action=='run':
                prefix(key,a.out,data,order,ref,blocks,raw,last)
            item = torch.load(a.out/f'{key}.pt', map_location='cuda', weights_only=True)
            assert item['first'] == expected
            saved = item['saved']
        matched = key[0]==key[1]
        if not matched:
            final = te.Model(200,0).cuda().eval()
            final.load_state_dict(torch.load(a.alarms/f'{key}.pt', map_location='cuda',
                                             weights_only=True)['final'])
            assert te.model_hash(final)==blocks['arms'][key]['records'][-1]['model']
        arms[key] = {}
        for signal, alarm in zip(MEASURES,alarms):
            copy_net = None
            assert (signal in saved)==bool(alarm)
            if alarm:
                copy_net = te.Model(200,0).cuda().eval()
                copy_net.load_state_dict(saved[signal])
            row = dict(step=alarm and alarm['step'], hash=alarm and te.model_hash(copy_net))
            if not matched:
                row['mixed']=ma.measure(final,copy_net,key,probes,blocks)
                row['worst_cost']=max(v[k+'_cost'] for v in row['mixed'].values() for k in ('old','new'))
                row['periodic']=prior['arms'][key][signal]['worst_cost']
                if not alarm:
                    assert row['mixed']==prior['arms'][key][signal]['mixed']
            arms[key][signal]=row
    choices,selected = decide(arms)
    result = dict(rate=RATE,arms=arms,selected=selected,decisions=choices,
                  device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  source={x:te.digest((getattr(a,x)/'summary.json').read_bytes())
                          for x in ('blocks','alarms','source')},
                  script=te.digest(Path(__file__).read_bytes()))
    print(choices, selected)
    if a.action=='run':
        te.save_json(a.out,result)
    else:
        assert result==json.loads((a.out/'summary.json').read_text())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['run','verify','page'])
    for name in ('source','blocks','alarms','out'):
        p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    if args.action=='page':
        from average_page import render
        render(args.out)
    else:
        experiment(args)
