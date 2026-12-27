"""Sensitivity audit for F00027, F00028 and F00030. Keep all histories intact."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from byte_selector import repeat_spans, merged_ranges, keep_targets
import tiny_experts as te
import private_path as pp
import two_paths as tp


def targets(parent, data, raw):
    # The original fixed probes have their own first input, unlike the mixed stream.
    result = []
    for seq in data.split(te.BATCH):
        with torch.inference_mode():
            logits, _ = parent(seq[:,:-1].cuda())
            result.append(te.losses(logits, seq[:,1:].cuda()).view(-1,te.T))
    loss = torch.cat(result).double().cpu().numpy().reshape(-1)/np.log(2)
    assert len(loss) == len(raw)
    return loss


def sensitivity(net, arm, fixed, clean_mask, mixed, visits):
    standalone, filtered = {}, {}
    for k, (tokens, raw) in fixed.items():
        costs = targets(net, tokens, raw)
        assert abs(float(costs.mean())-arm['records'][-1][k]['bpb']) < 1e-5
        standalone[k] = float(costs[clean_mask[k]].mean())
    for name, (stream, labels, old) in visits.items():
        keep = keep_targets(labels, mixed)
        cost = np.stack([old,pp.gpu_predict(net,stream)],axis=1)
        loss = tp.mix_loss(cost, tp.filter_prior(cost))
        assert abs(float(loss.mean()) - arm['mixed'][name]['scores']['filter']['all']) < 1e-8
        filtered[name] = {k:float(loss[(labels==i)&keep].mean()) for i,k in enumerate('AB')}
        filtered[name]['old'] = float(old[(labels==0)&keep].mean())
    return dict(fixed=standalone, mixed=filtered)


def main(a):
    te.configure()
    train, probe, meta = te.read_data('cpu')
    parent = pp.load_parent(a.source, 'cuda')
    regular = {k:(probe[k],probe[k][:,1:].byte().numpy().tobytes()) for k in 'AB'}
    result = {'ranges':{},'scores':{}}
    for split, texts in [('mixed',tp.fresh_texts()),('fixed',tuple(regular[k][1] for k in 'AB'))]:
        spans = []
        for k in 'AB':
            spans.extend(repeat_spans(train[k].numpy().tobytes(), np.array([],dtype=int), texts, k))
        result['ranges'][split] = merged_ranges(spans)
    masks = {k:np.ones(te.EVAL,dtype=bool) for k in 'AB'}
    for k,ranges in result['ranges']['fixed'].items():
        for start,end in ranges:
            masks[k][start:end] = False
    print('Removed', {s:{k:sum(b-a for a,b in r) for k,r in v.items()} for s,v in result['ranges'].items()})
    visits = {k:v for k,v in pp.original_scores(parent).items() if k.startswith('512-')}
    def arms():
        for folder in [a.ref,a.small]:
            for arm in json.loads((folder/'summary.json').read_text())['arms']:
                if folder == a.small and arm['name'] == 'Full':
                    continue
                yield 2048, folder, arm
        for point in json.loads((a.out/'summary.json').read_text())['points']:
            for arm in point['arms']:
                yield point['step'], a.out/str(point['step']), arm
    for step, folder, arm in arms():
        name = arm['name']
        saved = torch.load(folder/(name+'.pt'), weights_only=True, map_location='cpu')
        net = pp.restore(parent,arm['rank'],saved['branch'],arm.get('tied',False)).cuda().eval()
        assert te.model_hash(net)==arm['endpoint']
        scores = sensitivity(net,arm,regular,masks,result['ranges']['mixed'],visits)
        rows = result['scores'].setdefault(str(step),{})
        rows[name] = scores
        ref = rows['Full']
        scores['fixed_gap'] = scores['fixed']['B'] - ref['fixed']['B']
        scores['mixed_gap'] = max(x['B']-ref['mixed'][k]['B'] for k,x in scores['mixed'].items())
        scores['old_cost'] = max(x['A']-x['old'] for x in scores['mixed'].values())
        scores['quality'] = (scores['fixed_gap'] <= .15 and scores['mixed_gap'] <= .15
                             and scores['old_cost'] <= .03)
        print(step,name,*(round(scores[k],6) for k in ('fixed_gap','mixed_gap','old_cost')),scores['quality'])
    path = a.out/'sensitivity.json'
    if path.exists():
        assert json.loads(path.read_text()) == result
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    for key in ('source','small','ref','out'):
        p.add_argument('--'+key, type=Path, required=True)
    main(p.parse_args())
