"""F00094. Forecast frozen models' own samples to probe retention at an endpoint."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import tiny_experts as te
import torch
from winner_learns import scores

SEEDS = (2915, 2916)
CUTS = (.03, .15)
LETTERS = b' abcdefghijklmnopqrstuvwxyz'
FINGERPRINTS = {
    'base': '26e1d7f2d387e9fc31b991079a36805cee2b7cbb12f9904aa4840163956f525b',
    'second': 'c771b34c321aa3bb5e2029507be1c9e6037c732acd5e0b379380b99d16337ca0',
    'window': '8467d631ba31fb73590993596b16e70db03ccd8c65a6c9af11ab17540d2dbb5c',
    'shifts': 'f847dbab758f3259b3d4611888256eb6195718d1abbd2ab3eb462078590636ac',
}


def choose(probabilities, draws):
    # Inverse CDF on an ordered alphabet. The upper endpoint is excluded.
    cumulative = np.cumsum(probabilities, axis=1)
    assert np.isfinite(cumulative).all() and (probabilities >= 0).all()
    assert np.allclose(cumulative[:, -1], 1., rtol=0, atol=1e-10)
    assert ((draws >= 0) & (draws < 1)).all()
    cumulative[:, -1] = 1.
    return (draws[:, None] >= cumulative).sum(axis=1)


def sample(net, seed):
    draws = np.random.default_rng(seed).random((128, 64))
    alphabet = torch.tensor(list(LETTERS), device='cuda')
    rows = torch.full((64, 129), 32, dtype=torch.long, device='cuda')
    for t in range(128):
        logits = net(rows[:, :t+1])[0][:, -1].index_select(1, alphabet)
        probs = logits.double().softmax(-1).cpu().numpy()
        rows[:, t+1] = alphabet[torch.from_numpy(choose(probs, draws[t])).cuda()]
    return rows


def restore(path, hashes):
    state = torch.load(path, map_location='cpu', weights_only=True)
    nets = []
    for entry in state:
        net = te.Model(200, 0)
        net.load_state_dict(entry['model'])
        nets.append(net.eval().requires_grad_(False).cuda())
    assert len(nets)==2 and [te.model_hash(n) for n in nets]==hashes
    return nets


def raw_losses(nets, batch):
    values = []
    for rows in batch:
        loss = [te.losses(net(rows[:, :-1])[0], rows[:, 1:]).reshape(64, 128) for net in nets]
        values.append(torch.stack(loss, dim=1))
    result = torch.stack(values).cpu().numpy()
    assert result.shape==(2, 64, 2, 128) and np.isfinite(result).all()
    return result


def cost(raw):
    # Each generator has its own filter. Keep both members of a forecast adjacent.
    return [float(scores(x.transpose(0, 2, 1))['routed'].mean()) for x in raw]


def grade(predicted, target, cut):
    if target > cut:
        return 'hit' if predicted > cut else 'miss'
    return 'false' if predicted > cut else 'quiet'


def assess(before, after, damage):
    delta = [z-a for a, z in zip(before, after, strict=True)]
    peak = max(delta)
    return dict(before=before, after=after, delta=delta, peak=peak,
                grades={str(c): grade(peak, damage, c) for c in CUTS})


def report(cases):
    counts, changed, passed = {}, {}, {}
    for cut in map(str, CUTS):
        verdicts = {k: [d['grades'][cut] for d in row['draws'].values()] for k, row in cases.items()}
        counts[cut] = {str(seed): dict(Counter(v[i] for v in verdicts.values()))
                       for i, seed in enumerate(SEEDS)}
        changed[cut] = [k for k, v in verdicts.items() if v[0]!=v[1]]
        passed[cut] = all(g in ('hit', 'quiet') for v in verdicts.values() for g in v)
    checks = {k: all(d['grades']['0.15']==('quiet' if k.startswith('85H') else 'hit')
                     for d in row['draws'].values())
              for k, row in cases.items() if k.split('-')[0] in ('io','nt','85H')}
    assert len(checks)==6 and len(cases)==18
    return dict(counts=counts, changed=changed, passed=passed, narrow=checks, progress=all(checks.values()))


def variants(a, info, base, order):
    if base=='64':
        for name in ('ae','io','nt','bp','mw','ck','qz'):
            entry = info['shifts']['arms'][name][order]
            yield name, a.shifts/name, entry['initial'], entry['final']
    else:
        for name, folder in [('85H','plain'), ('85ae','altered')]:
            entry = info['window']['controls'][folder][order]
            yield name, a.window/folder, entry['initial'], entry['at']['512']


@torch.inference_mode()
def run(a):
    a.out.mkdir(exist_ok=True, parents=True)
    if any(a.out.iterdir()):
        raise FileExistsError('Use an empty directory')
    inputs = {k: (getattr(a,k)/'summary.json').read_bytes() for k in FINGERPRINTS}
    assert {k: te.digest(v) for k,v in inputs.items()}==FINGERPRINTS
    info = {k: json.loads(v) for k,v in inputs.items()}
    te.configure()
    samples, losses, cases = {}, {}, {}
    for base, source in [('64','base'), ('67','second')]:
        for order in ('SG','GS'):
            file = order+'-winner.pt'
            start = base+'-'+order
            ref = info[source]['arms'][order]['winner']
            initial = restore(getattr(a,source)/file, ref['hashes']['8192'])
            batches = {}
            for seed in SEEDS:
                tag = str(seed)+'-'+start
                rows = torch.stack([sample(n,seed) for n in initial])
                samples[tag] = rows.cpu().numpy().astype(np.uint8)
                batches[seed] = rows
                loss = raw_losses(initial,rows)
                losses[tag] = loss
                unchanged = raw_losses(initial,rows)
                np.testing.assert_array_equal(unchanged,loss)
                assert assess(cost(loss),cost(unchanged),0.)['peak']==0
            for label, folder, before, end in variants(a,info,base,order):
                name = label+'-'+order
                assert {k:v for k,v in before.items() if k!='H'}==ref['probes']['8192']
                final = restore(folder/file,end['hashes'])
                comparisons = {}
                for seed, rows in batches.items():
                    tag = str(seed)+'-'+name
                    losses[tag] = raw_losses(final,rows)
                    comparisons[str(seed)] = cost(losses[str(seed)+'-'+start]), cost(losses[tag])
                delta = {k:end['probes'][k]['routed']-before[k]['routed'] for k in before if k!='H'}
                assert len(delta)==4 and delta==end['result']['damage']
                damage = max(delta.values())
                draws = {k:assess(*v,damage) for k,v in comparisons.items()}
                cases[name] = dict(start=start, damage=damage, draws=draws)
                print(name, *(round(v,5) for v in [damage, *(d['peak'] for d in draws.values())]), flush=True)
            assert [te.model_hash(n) for n in initial]==ref['hashes']['8192']
    np.savez_compressed(a.out/'samples.npz', **samples)
    np.savez_compressed(a.out/'losses.npz', **losses)
    result = dict(inputs=FINGERPRINTS, cases=cases, results=report(cases),
                  device=torch.cuda.get_device_name(), torch=str(torch.__version__))
    te.save_json(a.out,result)
    print(result['results'])


def page(out):
    template = Path(__file__).with_name('dream_check.html.in').read_text()
    data = json.loads((out/'summary.json').read_text())
    with np.load(out/'samples.npz', allow_pickle=False) as archive:
        samples = {k:[[bytes(row).decode('ascii') for row in part] for part in archive[k]]
                   for k in archive.files}
    rendered = template.replace('__SUMMARY__', json.dumps(data)).replace('__SAMPLES__', json.dumps(samples))
    (out/'comparison.html').write_text(rendered)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action',choices=('run','page'))
    for field in (*FINGERPRINTS,'out'):
        p.add_argument('--'+field,type=Path,required=True)
    args=p.parse_args()
    if args.action=='run':
        run(args)
    else:
        page(args.out)
