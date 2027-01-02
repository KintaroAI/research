"""F680. Keep the messages fixed, change only the role reader and interventions."""
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

from event_memory.common import configure, dump, gate, sha
from event_memory.panel import NAMES
from .base import (cosine, decode, encode, gpu, host, leaves, load, source)
from .measure import checkpoint, predict
from .objectives import ARMS
from .panels import INPUTS
from .parent import Parent
from .probe import reopen
from .role import Probe, make

SEEDS = (678, 6801, 6802, 6803)
MANIFEST = 'acce8691fc3db07344f4951ab14ca5f52ac20f778949bf0d39379da8b099ac8e'


def parents(root):
    path = root/'exp_00679/001_objectives'
    assert sha(path/'verified.json') == MANIFEST
    meta = load(path/'verified.json')
    networks = {}
    for label in ARMS:
        checkpoint_path = path/f'{label}.pt'
        assert sha(checkpoint_path) == meta[label]['sha']
        model = Parent()
        model.load_state_dict(torch.load(checkpoint_path, weights_only=True, map_location='cpu'))
        networks[label] = model.eval().cuda().requires_grad_(False)
    return networks, path


def noise_control(original, perturbed, seed):
    """Randomize the direction of each slot displacement at fixed angle and norm."""
    a = F.normalize(original, dim=-1)
    b = F.normalize(perturbed, dim=-1)
    generator = torch.Generator(device=a.device).manual_seed(seed)
    r = torch.randn(a.shape, device=a.device, generator=generator)
    direction = F.normalize(r - (r*a).sum(-1, keepdim=True)*a, dim=-1)
    c = (a*b).sum(-1, keepdim=True).clamp(-1, 1)
    y = a*c + direction*(1 - c.square()).clamp_min(0).sqrt()
    return y * perturbed.norm(dim=-1, keepdim=True)


def metrics(y, template, predicted, exact_text):
    wrong = predicted != y
    at_name = y[:, ::2][wrong[:, ::2]]
    errors = np.bincount(at_name, minlength=32)
    inverse = template % 2 == 1
    first = np.where(inverse, wrong[:, 2], wrong[:, 0])
    second = np.where(inverse, wrong[:, 0], wrong[:, 2])
    exact = ~wrong.any(1)
    return dict(n=len(y), exact=int(exact.sum()), per_name=errors.tolist(),
                first=int(first.sum()), second=int(second.sum()), item=int(wrong[:, 1].sum()),
                exact_text=int(exact_text.sum()), failures_on_exact=int((exact_text & ~exact).sum()))


def fixture():
    y = np.tile([3, 1, 2], (4, 1))
    pred = np.array([[3, 1, 2], [4, 1, 2], [3, 1, 4], [3, 5, 2]])
    stats = metrics(y, np.array([1, 0, 1, 0]), pred, np.ones(4, bool))
    return (stats['exact'], stats['first'], stats['second'], stats['item'],
            stats['per_name'][2:4]) == (1, 2, 0, 1, [1, 1])


def train_probe(seed, train, data):
    torch.manual_seed(seed)
    probe = Probe().cuda()
    optimizer = torch.optim.AdamW(probe.parameters(), lr=.001, weight_decay=.01)
    labels, template = gpu(data['y']), gpu(data['template'])
    for _ in range(3000):
        ix = torch.randint(len(train), (256,), device='cuda')
        loss = probe.loss(train[ix], labels[ix], template[ix])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    print('trained', seed, 'final loss', loss.item())
    return probe.eval().requires_grad_(False)


@torch.no_grad()
def features(codec, nets, probe, dataset, prior):
    use = dataset['family'] < 2
    sequence = encode(codec, leaves(gpu(dataset['x'])))
    base = sequence[use, 1]
    features = {'original': base, 'reverse': base[torch.arange(len(base), device='cuda') ^ 3]}
    for name, model in nets.items():
        for variant in ('clean', 'middle'):
            values, digest = predict(codec, model, sequence, variant, name)
            assert digest == load(prior/'verified.json')[name][variant]['roles']['packet']
            with np.load(prior/f'{name}-{variant}-roles.npz') as ref:
                np.testing.assert_array_equal(dataset['x'], ref['x'])
                np.testing.assert_array_equal(host(probe.predict(values[:, 1])), ref['prediction'])
            features[f'{name}_{variant}'] = values[use, 1]
    return features


def preflight(out, spec, cfg, row, tensors, original):
    y = row['y']
    counts = np.bincount(y[:, ::2].ravel(), minlength=32)
    assert counts.max() == counts.min()
    a = tensors['original']
    b = tensors['RP_middle']
    q = noise_control(a, b, 680)
    angle = (F.cosine_similarity(a, b, dim=-1)-F.cosine_similarity(a, q, dim=-1)).abs()
    known, reverse = [host(original.predict(tensors[k])) for k in ('original', 'reverse')]
    gate(out, spec, [('verified', 'assets', 8, 1), ('coverage', 'names', 32, counts.min()),
                     ('exact', 'original', len(y), (known == y).all(1).mean()),
                     ('exact', 'reversed', len(y), (reverse == y).all(1).mean()),
                     ('same', 'replay', 8, 1), ('angle', 'fixture', len(y), angle.max().item()),
                     ('correct', 'attribution', 4, fixture())])
    dump(out/'setup.json', dict(cfg, spec=sha(spec), manifest=MANIFEST,
                                 qualification=sha(out/'qualification.json')))


def variants(codec, tensors):
    original = tensors['original']
    yield from tensors.items()
    for arm in ARMS:
        predicted = tensors[arm+'_middle']
        yield arm+'_slot1', torch.stack((predicted[:, 0], original[:, 1]), 1)
        yield arm+'_slot2', torch.stack((original[:, 0], predicted[:, 1]), 1)
        yield arm+'_rewrite', encode(codec, decode(codec, predicted))
        for i in range(4):
            moved = noise_control(original, predicted, 68010+i)
            assert (cosine(original, moved) - cosine(original, predicted)).abs().max() < 1e-5
            yield f'{arm}_random{i}', moved


def decisions(report, counts):
    active = []
    for seed, clean in report['original'].items():
        if (clean['exact'] >= .99*clean['n'] and
                (np.array(clean['per_name']) <= .05*counts).all() and
                report['reverse'][seed]['exact'] <= .01*clean['n']):
            active.append(seed)
    votes = {}
    for arm in ARMS:
        agree = np.zeros(32, int)
        for seed in active:
            miss = np.array(report[arm+'_middle'][seed]['per_name'])
            ref = np.array(report['original'][seed]['per_name'])
            agree += (miss-ref) > .05*counts
        votes[arm] = {name:int(v) for name,v in zip(NAMES, agree) if v}
    return dict(qualified=active, opportunities=counts.tolist(), votes=votes)


def main(mode, root, out, spec):
    cfg = configure(680)
    out.mkdir(exist_ok=True, parents=True)
    codec, tok = source(root)
    weights = root/'exp_00678/001_probe/reader.pt'
    assert sha(weights) == INPUTS['exp_00678/001_probe/reader.pt']
    original = reopen(weights)
    nets, prior = parents(root)
    data = make(tok, 'study')
    tensors = features(codec, nets, original, data, prior)
    row = {k:v[data['family'] < 2] for k,v in data.items()}
    if mode == 'check':
        return preflight(out, spec, cfg, row, tensors, original)
    setup = load(out/'setup.json')
    assert setup['spec'] == sha(spec) and setup['qualification'] == sha(out/'qualification.json')
    assert mode in ('fit', 'audit')
    audit = mode == 'audit'
    models = {'678': original}
    if not audit:
        training = make(tok, 'train')
        train = encode(codec, gpu(training['x'][:, 4:12]))
    for seed in SEEDS[1:]:
        path = out/f'probe{seed}.pt'
        if not audit:
            probe = train_probe(seed, train, training)
            torch.save(probe.state_dict(), path)
        models[str(seed)] = reopen(path)

    y = row['y']
    report = {}
    answers = {k:row[k] for k in ('y','pair','template')}
    for name, matrix in variants(codec, tensors):
        exact = (host(decode(codec, matrix)) == row['x'][:, 4:12]).all(1)
        answers[name+'_text'] = exact
        report[name] = {}
        for seed, probe in models.items():
            prediction = host(probe.predict(matrix))
            answers[name+'__'+seed] = prediction.astype('u1')
            report[name][seed] = metrics(y, row['template'], prediction, exact)
        print(name, [v['n']-v['exact'] for v in report[name].values()])
    result = decisions(report, np.bincount(y[:, ::2].ravel(), minlength=32))
    print(result)
    result.update(scores=report, readers={str(s):sha(out/f'probe{s}.pt') for s in SEEDS[1:]})
    checkpoint(out, 'answers', answers, audit)
    if audit:
        from .check_readers import check
        assert check(answers, report)
        assert result == load(out/'results.json')
    dump(out/('verified.json' if audit else 'results.json'), result)


if __name__ == '__main__':
    main(sys.argv[1], *map(Path, sys.argv[2:]))
