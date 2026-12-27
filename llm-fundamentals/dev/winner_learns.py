"""F00038. Both paths predict, then one optimizer advances."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

import second_visit as sv
from second_visit import te, mw, text, tp


def fit(nets, opts, steps, sample):
    raw = []
    for net in nets:
        net.train()
        logits,_ = net(sample[:,:-1])
        raw.append(te.losses(logits,sample[:,1:]))
    # Higher likelihood of the observed batch wins the one available update.
    # The mixed prediction uses both *pre-update* outputs, with past evidence only.
    cost = torch.stack([r.detach() for r in raw],dim=1)
    winner = int(cost.double().sum(0).argmin())
    opt = opts[winner]
    steps[winner] += 1
    for group in opt.param_groups:
        group['lr']=.001*min(1.,steps[winner]/64)
    opt.zero_grad(set_to_none=True)
    raw[winner].mean().backward()
    torch.nn.utils.clip_grad_norm_(nets[winner].parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return cost, winner


def scores(raw):
    cost = raw.astype(np.float64).reshape(-1,2)/math.log(2)
    assert np.isfinite(cost).all()
    prior = tp.filter_prior(cost)
    return dict(live=cost[:,0],saved=cost[:,1],routed=tp.mix_loss(cost,prior))


def probe(nets,tests):
    output = {}
    for k in 'SG':
        raw = torch.cat([torch.stack([sv.predict(n,x) for n in nets],dim=1)
                         for x in tests[k].split(32)]).cpu().numpy()
        output[k] = {name:float(x.mean()) for name,x in scores(raw).items()}
    return output


def choose(row,control):
    both = row['both']['keep']-row['both']['routed']
    early = max(row[k]['routed']-row[k]['keep'] for k in ('first8','second8'))
    held = max(v['routed']-v['keep'] for i in ('430','747') for v in row['probes'][i].values())
    extra = control['all']['routed']-control['all']['keep']
    return dict(both_gain=both, worst_early=early, worst_probe=held, control_cost=extra,
                passed=both>=.03 and early<=.03 and held<=.03 and extra<=.03)


def traffic(w):
    return dict(saved=int(w.sum()), live=int(len(w)-w.sum()), switches=int((w[1:]!=w[:-1]).sum()))


def run(a,key,change,blocks,memory,data,tests,order,visits):
    name = key+('-return' if change else '-control')
    live,first,saved = sv.restore(a,key,blocks,memory)
    nets = (live,saved.requires_grad_(True))
    opts = (first,te.optimizer(saved))
    steps = [4096,0]
    cursors = {k:2048 for k in key}
    offsets = torch.arange(te.T+1,device='cuda')
    held = {'0':probe(nets,tests)}
    traces,who = [],[]
    for step,k in enumerate(sv.labels(key,change),1):
        sample = data[k][order[k][cursors[k],:,None]+offsets].long()
        cursors[k] += 1
        raw,winner = fit(nets,opts,steps,sample)
        traces.append(raw)
        who.append(winner)
        if step in sv.CHECK:
            held[str(step)] = probe(nets,tests)
    raw = torch.stack(traces).cpu().numpy()
    who = np.array(who)
    np.testing.assert_array_equal(who,raw.astype(np.float64).sum(1).argmin(axis=1))
    for i,opt in enumerate(opts):
        assert steps[i]==(4096 if i==0 else 0)+int((who==i).sum())
        assert all(int(x['step'])==steps[i] for x in opt.state.values())
    ref = visits['arms'][key]['return' if change else 'control']
    trace = {k:x.reshape(len(who),-1).mean(1) for k,x in scores(raw).items()}
    with np.load(a.visits/f'{name}.npz') as old:
        trace['keep'] = old['fixed']
    until = int(np.flatnonzero(who)[0]+1) if who.any() else len(who)
    np.testing.assert_array_equal(trace['routed'][:until],trace['keep'][:until])
    assert float(trace['keep'][173:].mean())==ref['both']['fixed']
    for t,fields in held.items():
        for k,v in fields.items():
            v['keep']=ref['probes'][t][k]['fixed']
            if int(t)<until or not who.any():
                assert v['routed']==v['keep']
    if not who.any():
        assert te.model_hash(live)==ref['model'] and te.model_hash(saved)==ref['copy']
    log = dict(winner=who,**trace)
    file = a.out/f'{name}.npz'
    if a.action=='run':
        np.savez(file,**log)
        torch.save([dict(model=n.state_dict(), opt=o.state_dict(), step=i)
                    for n,o,i in zip(nets,opts,steps)],a.out/f'{name}.pt')
    else:
        with np.load(file) as prior:
            for k,v in log.items():
                np.testing.assert_array_equal(v,prior[k])
        prev = torch.load(a.out/f'{name}.pt',map_location='cpu',weights_only=True)
        for net,opt,t,refnet in zip(nets,opts,steps,prev,strict=True):
            assert all(torch.equal(v.cpu(),refnet['model'][k]) for k,v in net.state_dict().items())
            cur=opt.state_dict()
            assert refnet['step']==t and cur['param_groups']==refnet['opt']['param_groups']
            assert cur['state'].keys()==refnet['opt']['state'].keys()
            for k,states in cur['state'].items():
                assert all(torch.equal(v.cpu(),refnet['opt']['state'][k][s]) for s,v in states.items())
    result = dict(probes=held, hashes=[te.model_hash(n) for n in nets],steps=steps,
                  traffic=dict(warm=traffic(who[:173]),first=traffic(who[173:430]),
                               second=traffic(who[430:]),all=traffic(who)),
                  first8=sv.means(trace,173,181),second8=sv.means(trace,430,438),
                  first=sv.means(trace,173,430),second=sv.means(trace,430,747),
                  both=sv.means(trace,173,747),all=sv.means(trace,0,747))
    print(name,result['traffic']['all'],result['both'],flush=True)
    return result


def experiment(a):
    te.configure()
    train,probes,meta = text.corpora()
    data,tests,_ = mw.models(train,probes)
    blocks,memory,visits = (json.loads((d/'summary.json').read_text())
                            for d in (a.blocks,a.memory,a.visits))
    assert memory['source']['blocks']==te.digest((a.blocks/'summary.json').read_bytes())
    assert memory['selected']=='excess' and meta==visits['data']
    assert visits['script']==te.digest(Path(sv.__file__).read_bytes())
    order = {k:te.starts(len(train[k]),4096,te.SEED+i).cuda() for i,k in enumerate(mw.SOURCES)}
    assert {k:te.digest(v[:2048].cpu().numpy().tobytes()) for k,v in order.items()}==blocks['order']
    if a.action=='run':
        if a.out.exists() and any(a.out.iterdir()):
            raise FileExistsError('Use an empty output folder')
        a.out.mkdir(parents=True,exist_ok=True)
    report = dict(arms={}, decisions={}, data=meta, device=torch.cuda.get_device_name(),
                  script=te.digest(Path(__file__).read_bytes()),torch=str(torch.__version__))
    for key in ('SG','GS'):
        arms = {name:run(a,key,name=='return',blocks,memory,data,tests,order,visits)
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
    for name in ('blocks','memory','visits','out'):
        p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    if args.action=='page':
        from winner_page import render
        render(args.out)
    else:
        experiment(args)
