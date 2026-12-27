"""F00034. Match all examples and optimizer steps, changing just their order."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch

import matched_writing as mw
import matched_text as text
import tiny_experts as te
import two_paths as tp
from private_path import gpu_predict

DIRECTIONS = ('SG','GS','GH','HG')
CHECKS = [0,1,8,32,128,512,1024,2048]


def resume(folder, corpus, reference, device='cuda'):
    net = te.Model(200,0,te.SEED).to(device)
    opt = te.optimizer(net)
    data = torch.load(folder/f'{corpus}-2048.pt',weights_only=True,map_location=device)
    assert data['step'] == 2048
    net.load_state_dict(data['model'])
    opt.load_state_dict(data['optimizer'])
    assert all(int(v['step'])==2048 for v in opt.state.values())
    assert te.model_hash(net)==reference['records'][corpus][-1]['model']
    return net,opt


def endpoint(net, initial, current, probes, folder, source, pair, direction, scale, first, verify):
    key = f'{scale}-{first}'
    raw, labels, _ = text.stream(pair,probes,scale,first)
    old_id = pair.index(direction[0])
    mask = labels != old_id
    assert te.digest(raw) == source['pairs'][pair]['rows'][key]['hash']
    with np.load(initial/f'{pair}-{key}.npz') as cache:
        np.testing.assert_array_equal(labels, cache['labels'])
        old = cache['cost'][:,old_id]
        separate = tp.mix_loss(cache['cost'],tp.filter_prior(cache['cost']))
        joint = cache['joint']
    final = gpu_predict(net,raw)
    cost = np.stack([old,final],axis=1)
    prior = tp.filter_prior(cost)
    # The forecast weights above use only completed forecasts. Labels enter scores below.
    losses = dict(joint=joint, final=final, original=old, halves=tp.mix_loss(cost,.5),
                  filter=tp.mix_loss(cost,prior), label=np.where(mask,final,old),
                  independent=separate)
    file = folder/f'{direction}-{key}.npy'
    if verify:
        np.testing.assert_array_equal(final,np.load(file))
    else:
        np.save(file, final)
    score = {name:dict(old=float(v[~mask].mean()), new=float(v[mask].mean()),
                       all=float(v.mean())) for name,v in losses.items()}
    for arm,ref in [('joint','joint'), ('independent','mixture')]:
        assert score[arm]['all']==source['pairs'][pair]['rows'][key]['scores'][ref][2]
    assert all(np.isfinite(l).all() for l in losses.values())
    current[key] = dict(scores=score,old_first=not bool(mask[0]),
                        hard_match=float(np.mean((prior>.5)==mask)))


def decision(rows):
    detail = []
    for first in (0,1):
        s = rows[f'512-{first}']['scores']
        gains = {k:s['final'][k]-s['filter'][k] for k in ('old','new','all')}
        detail.append(dict(gain=gains, cost_over_joint=s['filter']['all']-s['joint']['all'],
                           passed=gains['old']>=.10 and gains['new']>=-.03 and gains['all']>=.03))
    return dict(passed=all(e['passed'] for e in detail),orders=detail)


def fit(a, direction, train, probe, order, probes, reference, verify):
    old,new = direction
    pair = next(p for p in mw.PAIRS if p in (direction,direction[::-1]))
    net,opt = resume(a.source,old,reference)
    steps = torch.arange(te.T+1, device='cuda')
    arm = dict(direction=direction,pair=pair,records=[],mixed={},status='complete')
    previous = 0
    for step in CHECKS:
        file = a.out/f'{direction}-{step}.pt'
        if step:
            if verify:
                saved = torch.load(file,weights_only=True,map_location='cuda')
                assert saved['step'] == step+2048 and saved['stage']==str(step)
                assert all(int(x['step'])==step+2048 for x in saved['optimizer']['state'].values())
                net.load_state_dict(saved['model'])
            else:
                for j, idx in enumerate(order[new][previous:step].unbind(),previous+1):
                    data = train[new][idx[:,None]+steps].long()
                    loss = te.train_step(net,opt,data,2048+j)
                    if j%128==0:
                        assert math.isfinite(float(loss))
                te.checkpoint(a.out,direction,str(step),net,opt,2048+step)
        previous = step
        scores = {k:te.evaluate(net,probe[k])[0]['bpb'] for k in mw.SOURCES}
        assert all(math.isfinite(v) for v in scores.values())
        if step==0:
            assert scores==reference['records'][old][-1]['bpb']
        arm['records'].append(dict(step=step, model=te.model_hash(net), bpb=scores))
        print(direction,step,round(scores[old],5),round(scores[new],5),flush=True)
        if step==512 and scores[new]>4.5:
            arm['status']='early stop'
            return arm
    for scale in (512,64):
        for first in (0,1):
            endpoint(net,a.source,arm['mixed'],probes,a.out,reference,pair,direction,scale,first,verify)
    arm['decision'] = decision(arm['mixed'])
    print(direction,'keep',arm['decision']['passed'],flush=True)
    return arm


def experiment(a):
    te.configure()
    verify = a.action=='verify'
    train,probes,meta = text.corpora()
    train,probe,order = mw.models(train,probes)
    sums = {line.split()[1]:line.split()[0] for line in (a.source/'SHA256SUMS').read_text().splitlines()}
    for name in ['summary.json',*(f'{k}-2048.pt' for k in mw.SOURCES),
                 *(f'{p}-{s}-{f}.npz' for p in mw.PAIRS for s in (512,64) for f in (0,1))]:
        assert te.digest((a.source/name).read_bytes())==sums[name]
    reference = json.loads((a.source/'summary.json').read_text())
    assert meta == reference['data']
    assert reference['order'] == {k:te.digest(t.cpu().numpy().tobytes()) for k,t in order.items()}
    prefix = dict(reference=sums['summary.json'],order=reference['order'],seed=te.SEED,
                  script=te.digest(Path(__file__).read_bytes()),torch=str(torch.__version__),
                  device=torch.cuda.get_device_name())
    a.out.mkdir(exist_ok=True,parents=True)
    report = dict(prefix,arms={})
    if (a.out/'summary.json').exists():
        prior=json.loads((a.out/'summary.json').read_text())
        assert all(prior[k]==v for k,v in prefix.items())
    else:
        assert not verify
        prior = dict(arms={})
    for direction in DIRECTIONS:
        check = verify or direction in prior['arms']
        arm = fit(a,direction,train,probe,order,probes,reference,check)
        report['arms'][direction]=arm
        if check:
            assert arm==prior['arms'][direction]
        else:
            te.save_json(a.out,report)
    if verify:
        assert report==prior


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['run','verify','page'])
    for k in ('source','out'):
        parser.add_argument('--'+k,type=Path,required=True)
    args=parser.parse_args()
    if args.action=='page':
        from block_page import render
        render(args.out)
    else:
        experiment(args)
