"""F100 B. Hold F99's predictions fixed and vary how much probability survives."""
import argparse
import io
import json
import math
from pathlib import Path

import numpy as np
import torch

import lock_map as lm
from lock_map import bs, te

F99 = 'e15261c0d961dc489e970f59d033188d8ae791a030623d844f0b411ec80f2aa3'
MODES = ('fixed', 'adapt', 'full')
CUTS = (8, 32, 64, 128)
PRIOR = (.25, .50, .25)  # G specialist, other original, branch
N_VISITS = 32


def route(bits, prior=PRIOR, diffuse=False):
    """Score from existing weights, then update and switch. No passage cues."""
    assert bits.ndim == 2 and bits.shape[1] == 3
    assert np.isfinite(bits).all() and bits.min() >= 0
    p, q, r = prior
    assert min(prior) > 0 and abs(p+q+r-1) < 1e-12
    costs = np.empty(len(bits))
    h = 1/512  # each of the two other slots
    for i, (a, b, c) in enumerate(np.exp2(-bits).tolist()):
        a, b, c = p*a, q*b, r*c
        evidence = a+b+c
        assert 0 < evidence <= 1+1e-12
        costs[i] = -math.log2(evidence)
        scale = (1-3*h)/evidence
        p, q, r = a*scale+h, b*scale+h, c*scale+h
        if diffuse:
            p = (31*p + PRIOR[0])/32
            q = (31*q + PRIOR[1])/32
            r = (31*r + PRIOR[2])/32
    assert min(p, q, r) > 0 and abs(p+q+r-1) < 1e-12
    return costs, (p, q, r)


def compare(online, G, H):
    """All alternative visits inherit their rule's same end-of-stream state."""
    carry, end = route(online)
    results = {}
    for rule in ('carry', 'reset', 'diffuse'):
        diffuse = rule == 'diffuse'
        if diffuse:
            losses, prior = route(online, diffuse=True)
        else:
            # Only the Reset diagnostic sees a boundary.
            losses, prior = carry, PRIOR if rule == 'reset' else end
        row = dict(prior=prior, online=float(losses.mean()))
        for name, visits in [('G', G), ('H', H)]:
            costs = np.stack([route(v, prior, diffuse)[0] for v in visits])
            assert costs.shape == (N_VISITS, CUTS[-1])
            row[name] = [float(costs[:, :n].mean()) for n in CUTS]
            row[name + '_each'] = costs.mean(1).tolist()
        results[rule] = row
    return results


def check_carry(measured, original, key):
    """Require agreement even on individual visits, then check the original failure."""
    for mode in MODES:
        carry = measured[mode]['carry']
        ref = original['arms'][mode]
        gap = carry['G'][-1] - measured['fixed']['carry']['G'][-1]
        for observed, saved in [(carry['prior'], ref['return_prior']),
                                (carry['online'], ref['points']['512']['routed']),
                                (carry['G_each'], ref['first_return']),
                                (gap, original['decision']['access'][mode])]:
            np.testing.assert_allclose(observed, saved, rtol=0, atol=1e-6)
        if key != 'H' and mode != 'fixed':
            assert gap > .03


def frozen_costs(model, rows):
    model.requires_grad_(False).eval()
    before = te.model_hash(model)
    costs = {k: bs.evaluate(model, v) for k, v in rows.items()}
    assert te.model_hash(model) == before
    return costs


def forecasts(nets, saved, data, returns):
    """Keep pre-update branch costs online and restore step 512 for new visits."""
    visits = dict(G=returns, H=data['H'][:N_VISITS])
    rows = dict(online=data['train'], **visits)
    specialist, other = [frozen_costs(net, rows) for net in nets]
    np.testing.assert_allclose(specialist['online'], saved['fixed']['online'].numpy(),
                               rtol=0, atol=1e-6)
    raw = {}
    for mode in MODES:
        arm = saved[mode]
        branch = lm.restore(nets[0], arm['states']['512'])
        costs = frozen_costs(branch, visits) if mode != 'fixed' else specialist
        for name in rows:
            child = arm['online'].numpy() if name == 'online' else costs[name]
            values = np.column_stack((specialist[name], other[name], child))
            if name == 'online':
                assert values.shape == (65536, 3)
            else:
                values = values.reshape(N_VISITS, CUTS[-1], 3)
            raw[mode + '_' + name] = values
    return raw


@torch.no_grad()
def experiment(args):
    te.configure()
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise FileExistsError('Use an empty output directory')
    source = (args.source/'summary.json').read_bytes()
    assert te.digest(source) == F99
    previous = json.loads(source)
    assert previous['script'] == te.digest(Path(lm.__file__).read_bytes())
    base, common, cases, meta = lm.inputs(args)
    assert meta == previous['sources'] and base['seed'] == previous['seed'] == 2701
    run = dict(seed=base['seed'], device=torch.cuda.get_device_name(), torch=str(torch.__version__),
               script=te.digest(Path(__file__).read_bytes()), cuts=CUTS, base=meta['files'],
               source=F99, archives={}, forecasts={}, cases={})
    for order in ('SG', 'GS'):
        ref = base['arms'][order]['winner']
        nets, opts, _ = lm.pair.restore(args.base/(order+'-winner.pt'), ref, base['seed'])
        earlier = previous['orders'][order]
        ordered = nets if order == 'SG' else nets[::-1]
        for key, data in cases.items():
            name = order + '-' + key
            record = earlier['conditions'][key]
            archive = (args.source/(name+'.pt')).read_bytes()
            assert te.digest(archive) == record['sha256']
            saved = torch.load(io.BytesIO(archive), map_location='cpu', weights_only=True)
            raw = forecasts(ordered, saved, data, common['G'])
            assert [[te.model_hash(m), bs.tensors_hash(bs.opt_tensors(o))]
                    for m, o in zip(nets, opts, strict=True)] == earlier['originals']
            result = {m: compare(raw[m+'_online'], raw[m+'_G'], raw[m+'_H']) for m in MODES}
            check_carry(result, record, key)
            path = args.out/(name+'.npz')
            np.savez_compressed(path, **raw)
            run['archives'][name] = record['sha256']
            run['forecasts'][name] = te.digest(path.read_bytes())
            run['cases'][name] = result
            print('Verified Carry', name, run['forecasts'][name], flush=True)
    te.save_json(args.out, run)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for field in ('base', 'source', 'out'):
        parser.add_argument('--'+field, type=Path, required=True)
    experiment(parser.parse_args())
