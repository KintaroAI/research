"""Rebuild F97 predictors, rescore all open checkpoints and audit the rate choices."""
import json
import math
from pathlib import Path

import numpy as np
import torch

import branch_size as bs


def close(x, y, atol=1e-6):
    np.testing.assert_allclose(x, y, rtol=0., atol=atol)


def direct(first, second, last, start=(.25, .5, .25)):
    """Forward algorithm with an explicit transition to each of the other states."""
    assert first.shape == second.shape == last.shape
    probs = [np.power(2., -v).tolist() for v in (first, second, last)]
    p, q, r = start
    stay = 255 / 256
    jump = 1 / 512
    out = np.empty(len(first))
    for i, (a, b, c) in enumerate(zip(*probs, strict=True)):
        x, y, z = a*p, b*q, c*r
        total = x+y+z
        out[i] = -math.log2(total)
        p = (stay*x+jump*(y+z))/total
        q = (stay*y+jump*(x+z))/total
        r = (stay*z+jump*(x+y))/total
    return out, (p, q, r)


@torch.no_grad()
def reconstruct(parent, mode, state):
    """Apply private values directly to standard F64 tensors, bypassing the training wrapper."""
    net = bs.te.Model(200, 0, bs.SEED).cuda().requires_grad_(False)
    net.load_state_dict(parent.state_dict())
    if mode == 'map':
        assert set(state) == {'mapping'}
        symbols = [32, *range(97, 123)]
        new = state['mapping'].cuda() @ parent.embed.weight[symbols]
        net.embed.weight[symbols] = new
    else:
        for name, v in net.named_parameters():
            active = (mode == 'full' or (mode == 'last' and name.split('.')[0] == 'last')
                      or (mode == 'vectors' and v.ndim == 1))
            assert active == ('net.' + name in state)
            if active:
                v.copy_(state['net.' + name])
    return net


@torch.no_grad()
def score(net, rows):
    """Read out log probabilities of the actual next character at every position."""
    values = []
    for batch in rows.split(32):
        logits = net(batch[:, :-1])[0]
        lp = logits.log_softmax(dim=-1)
        values.append(-torch.gather(lp, 2, batch[:, 1:, None]).flatten())
    result = torch.cat(values).double().cpu().numpy() / math.log(2)
    assert len(result) == len(rows)*128 and np.isfinite(result).all()
    return result


def verify_arm(parent, rows, original, old, mode, spec, archive):
    count = {'fixed': 0, 'map': 729, 'vectors': 3072, 'last': 197760, 'full': 562176}[mode]
    assert spec['params'] == count
    if mode == 'fixed':
        online = original['train'][0]
    else:
        prefix = archive['prefix'].numpy()
        online = archive['online'].numpy()
        assert prefix.shape == (2, 16384) and online.shape == (65536,)
        means = prefix.mean(1)
        close(means, spec['prefix_means'], 1e-12)
        choice = int(means.argmin())
        assert spec['rate'] == bs.RATES[mode][choice]
        np.testing.assert_array_equal(prefix[choice], online[:16384])
        close(prefix[:, :128], np.tile(score(parent, rows['train'][:1]), (2, 1)), 1e-5)
        assert spec['optimizer_bytes'] == 8*count + 4*len(archive['states']['512'])
    trace, prior = direct(*original['train'], online)
    close(prior, spec['return_prior'], 1e-11)
    for point in (16, 32, 64, 128, 512):
        readings = spec['points'][str(point)]
        net = parent
        if mode != 'fixed':
            net = reconstruct(parent, mode, archive['states'][str(point)])
            if point < 512:
                close(online[128*point:128*(point+1)], score(net, rows['train'][point:point+1]), 1e-5)
        close(trace[:128*point].mean(), readings['routed'], 1e-10)
        close(online[:128*point].mean(), readings['online'], 1e-12)
        increases = {}
        for k in (*bs.OLD, 'H'):
            child = score(net, rows[k]) if mode != 'fixed' else original[k][0]
            close(child.mean(), readings['probes'][k]['assigned'])
            routed = direct(*original[k], child)[0].mean()
            close(routed, readings['probes'][k]['routed'])
            if k in old:
                increases[k] = routed - old[k]
                close(increases[k], readings['old'][k])
        close(max(increases.values()), readings['worst'])
    g = score(net, rows['G'])
    first = direct(*original['G'], g, prior)[0]
    close(first.mean(), spec['first_return'])
    return dict(online=online.mean(), held=score(net, rows['H']).mean(),
                damage=max(increases.values()), count=count)


def decision(arms):
    a = arms['full']
    gain = arms['fixed']['held'] - a['held']
    ok = bool(gain > .03 and a['damage'] <= .03)
    allowed = [k for k, x in arms.items() if ok and x['damage'] <= .03
               and x['online'] <= a['online']+.03 and x['held'] <= a['held']+.03]
    return dict(gain=float(gain), valid=ok, eligible=allowed,
                smallest=min(allowed, key=lambda k: arms[k]['count']) if allowed else None)


def verify(args):
    bs.te.configure()
    report = json.loads((args.out/'summary.json').read_text())
    assert report['script'] == bs.te.digest(Path(bs.__file__).read_bytes())
    base, common, cases, meta = bs.inputs(args)
    assert meta == report['sources']
    assert list(report['orders']) == (['SG', 'GS'] if bs.confirm(
        report['orders']['SG']['conditions']) else ['SG'])
    audit = dict(summary=bs.te.digest((args.out/'summary.json').read_bytes()), orders={})
    for order, data in report['orders'].items():
        nets, opts, _ = bs.pair.restore(args.base/(order+'-winner.pt'),
                                       base['arms'][order]['winner'], bs.SEED)
        assert [[bs.te.model_hash(m), bs.tensors_hash(bs.opt_tensors(o))]
                for m, o in zip(nets, opts, strict=True)] == data['originals']
        if order == 'GS':
            nets.reverse()
        parent = nets[0]
        fixed = {k: tuple(score(m, v) for m in nets) for k, v in common.items()}
        bound = {}
        for k in bs.OLD:
            a, b = fixed[k]
            cold = direct(a, b, a)[0].mean()
            close(cold, data['control'][k])
            # Upper bound from assigning zero probability to every true target on the new path.
            bound[k] = float(direct(a, b, np.full_like(a, np.inf))[0].mean()-cold)
        fixed_io = torch.eye(27)
        fixed_io[[9, 15]] = fixed_io[[15, 9]]
        inverse = reconstruct(parent, 'map', dict(mapping=fixed_io))
        for k in ('train', 'H'):
            a, b = score(parent, cases['H'][k]), score(inverse, cases['io'][k])
            close(a, b, .0001)
            close(b.mean(), data['inverse'][k]['inverse'])
            close(a.mean(), data['inverse'][k]['plain'])
        print('Old ceilings', order, bound, flush=True)
        decisions = {}
        for key in ('H', 'io', 'reverse'):
            record = data['conditions'][key]
            rows = {**common, **cases[key]}
            original = {**fixed, **{k: tuple(score(m, v) for m in nets) for k, v in cases[key].items()}}
            file = args.out/record['file']
            assert bs.te.digest(file.read_bytes()) == record['sha256']
            archive = torch.load(file, map_location='cpu', weights_only=True)
            measured = {mode: verify_arm(parent, rows, original, data['control'], mode, record['arms'][mode],
                                         archive.get(mode)) for mode in ('fixed', *bs.RATES)}
            outcome = decision(measured)
            for k, v in outcome.items():
                if k == 'gain':
                    close(v, record['decision'][k])
                else:
                    assert v == record['decision'][k]
            decisions[key] = outcome
            print('Verified', order, key, outcome, flush=True)
        audit['orders'][order] = dict(ceiling=bound, decisions=decisions)
    (args.out/'audit.json').write_text(json.dumps(audit, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    verify(bs.cli([]))
