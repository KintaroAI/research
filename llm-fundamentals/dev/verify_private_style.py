"""Independent, read-only F124 audit. Use MIX OUT or --compare OUT REPEAT.

MIX is the verified F122 run. Pin its logical trajectories, including every
forecast, while allowing the source revision and torch archive metadata to
differ on reproduction. No F124 data, training or scoring imports.
"""
import argparse
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import torch

import verify_natural as natural
import verify_teach as teach
from verify_teach import END, MID, ORDERS, PROBES, STEPS, identical, load, read

W = 562176
PRIVATE = dict(Vectors=3072, Interface=49408, First=197760, Middle=117248, Last=197760,
               Attention=196608, Feedforward=314624)
ARMS = tuple(PRIVATE)
F122 = 'd6ce624217adfdecd1c86be4c99333d96e7bf07334504f8842385d9329666add'
DATA = '707c9379a06f62b5702cb141bda6c22e51f7132ac7b3ba1cc980d9e85a84ec87'
# SHA256 of canonical fingerprints followed by sorted array names and contents.
REFERENCES = {
    ('SG', 'Winner'): '18d301eda8ef1ec8afed4ac679373c58d02537a2c8a064787dbdce561e52ae13',
    ('SG', 'Single'): 'fda1a6a78852534fe827a1b0a073a0db2808f0bb8fd434e19cfe03fe0260de9d',
    ('GS', 'Winner'): '58b80226427429713e5f14cddb08cd27985a9e4ea9245d881e01480078ab2c9c',
    ('GS', 'Single'): '72a6aad415cacfc3376262bec0bf44ddf9ccd8eb9f042efc2f67f580e3b02c9e',
}
ADAM = dict(lr=.0001, betas=(.9, .99), eps=1e-8, weight_decay=0, amsgrad=False,
            maximize=False, foreach=None, capturable=False, differentiable=False,
            fused=True, decoupled_weight_decay=True)


@lru_cache(None)
def shapes():
    return {k: tuple(p.shape) for k, p in teach.Model(200, 0).state_dict().items()}


def names(arm):
    """Enumerate the anatomy of all three blocks, including the bias-free middle FF."""
    layers = ('first', 'mid', 'last')
    attention = {f'{kind}.{matrix}.weight' for kind in layers for matrix in ('qkv', 'out')}
    feedforward = {f'{kind}.ff.{level}.{item}' for kind in ('first', 'last')
                   for level in (0, 2) for item in ('weight', 'bias')}
    feedforward.update({'mid.ff.up.weight', 'mid.ff.down.weight'})
    norms = {f'{kind}.{layer}.{item}' for kind in layers
             for layer in ('ln', 'ln2') for item in ('weight', 'bias')}
    groups = dict(Attention=attention, Feedforward=feedforward,
                  Interface={'pos', 'embed.weight', 'norm.weight', 'norm.bias'},
                  Vectors=norms | {'norm.bias', 'norm.weight'} |
                          {k for k in feedforward if k.endswith('bias')})
    blocks = norms | attention | feedforward
    assert set(shapes()) == groups['Interface'] | blocks
    for label, layer in zip(('First', 'Middle', 'Last'), layers, strict=True):
        groups[label] = {k for k in blocks if k.split('.')[0] == layer}
    return [k for k in shapes() if k in groups[arm]]


def storage(tensor, shape):
    assert tensor.device.type == 'cpu' and tensor.dtype == torch.float32
    assert tuple(tensor.shape) == tuple(shape) and tensor.is_contiguous()
    assert tensor.storage_offset() == 0 and tensor.untyped_storage().nbytes() == tensor.numel()*4
    assert np.isfinite(tensor.numpy()).all()
    return tensor.untyped_storage().data_ptr()


def snapshot(children, arm, parent=None):
    """Account backing stores once. Clocks are checked separately from weight/moment bytes."""
    assert type(children) is list and len(children) == 2
    keys = names(arm)
    ids = list(range(len(keys)))
    stamps = dict(models=[], optimizers=[], steps=[])
    shared, locations = {}, set()
    weights = moments = 0
    if parent is not None:
        assert list(parent['model']) == list(shapes())
        inherited = dict(zip(parent['model'], parent['opt']['state'].values(), strict=True))
    for j, child in enumerate(children):
        assert set(child) == {'model', 'opt', 'step'}
        model, opt, clock = child['model'], child['opt'], child['step']
        assert list(model) == list(shapes()) and type(clock) is int and clock > 0
        assert set(opt) == {'param_groups', 'state'}
        assert opt['param_groups'] == [dict(ADAM, params=ids)]
        assert list(opt['state']) == ids
        active, frozen, optimizer = sha256(), sha256(), sha256()
        if parent is not None:
            assert clock == parent['step']
            assert parent['opt']['param_groups'] == [dict(ADAM, params=list(range(len(model))))]
        for key, p in model.items():
            address = storage(p, shapes()[key])
            if key in keys or j == 0:
                assert address not in locations, (key, j, 'unexpected alias')
                locations.add(address)
                weights += p.numel()
                if key not in keys:
                    shared[key] = address
            else:
                assert shared[key] == address, (key, 'duplicated frozen parameter')
            bucket = active if key in keys else frozen
            bucket.update(key.encode())
            bucket.update(p.numpy().tobytes())
            if parent is not None:
                identical(p.numpy(), parent['model'][key].numpy(), (key, 'initial weight'))
        for idx, key in enumerate(keys):
            record = opt['state'][idx]
            assert set(record) == {'step', 'exp_avg', 'exp_avg_sq'}
            for part in ('step', 'exp_avg', 'exp_avg_sq'):
                value = record[part]
                address = storage(value, () if part == 'step' else shapes()[key])
                assert address not in locations, (key, part, 'optimizer alias')
                locations.add(address)
                if part == 'step':
                    assert value.item() == clock
                else:
                    moments += value.numel()
                    if part == 'exp_avg_sq':
                        assert value.min().item() >= 0
                optimizer.update(value.numpy().tobytes())
                if parent is not None:
                    identical(value.numpy(), inherited[key][part].numpy(), (key, part, 'inheritance'))
        stamps['models'].append(active.hexdigest())
        stamps['optimizers'].append(optimizer.hexdigest())
        stamps['steps'].append(clock)
        assert stamps.setdefault('fixed', frozen.hexdigest()) == frozen.hexdigest()
    p = PRIVATE[arm]
    assert weights == W+p and moments == 4*p
    return stamps, dict(private=p, weights=weights, moments=moments, bytes=4*(weights+moments))


def checkpoints(folder, order, arm, parent=None):
    """Recompute manifests from every saved tensor, including both copies' Adam slots."""
    state = read(folder/'state.json')
    assert set(state) == {'order', 'arm', 'keys', 'counts', 'fingerprints', 'torch', 'source'}
    assert state['order'] == order and state['arm'] == arm and state['keys'] == names(arm)
    assert re.fullmatch('[0-9a-f]{40}', state['source'])
    assert type(state['torch']) is str and state['torch']
    assert {f.name for f in folder.glob('*.npy')} == {
        'online.npy', 'choices.npy', *(f'test_{n:05}.npy' for n in STEPS)}
    assert {f.name for f in folder.glob('*.pt')} == {f'{n:05}.pt' for n in STEPS}
    marks = state['fingerprints']
    assert set(marks) == {str(n) for n in STEPS}
    for n in STEPS:
        stamp, cost = snapshot(load(folder/f'{n:05}.pt'), arm, parent if n == 0 else None)
        teach.progress.exact_fields(state['counts'], cost, str(folder))
        assert json.dumps(stamp, sort_keys=True) == json.dumps(marks[str(n)], sort_keys=True), (folder, n)
        assert stamp['fixed'] == marks['0']['fixed'], (folder, n, 'frozen weight changed')
    return state


def data(mix):
    teach.pin(mix/'summary.json', F122)
    teach.pin(mix/'data.json', DATA)
    arrays = teach.archive(mix/'data.npz')
    assert {k: teach.digest(x) for k, x in arrays.items()} == natural.PINS
    for k, n in [('train', END), ('tests', 2*PROBES)]:
        assert arrays[k].shape == (n, 129) and arrays[k].dtype == np.uint8
    identical(arrays['shakespeare'], teach.schedule(), 'F122 interleaving')
    return arrays


def arrays(folder, copies):
    online = teach.losses(np.load(folder/'online.npy'), (END, 128, copies))
    probes = {n: teach.losses(np.load(folder/f'test_{n:05}.npy'), (2*PROBES, 128, copies)) for n in STEPS}
    chosen = np.load(folder/'choices.npy')
    assert chosen.shape == (END,) and chosen.dtype == np.uint8 and chosen.max() < copies
    return online, probes, chosen


def disagreements(raw, choices, periods):
    """Use all 128 targets for selection, resolving exact ties in favor of copy zero."""
    cost = raw.sum(axis=1, dtype=np.float64)
    other = (cost[:, 1] < cost[:, 0]) if raw.shape[2] == 2 else np.zeros(len(raw), bool)
    changed = other != choices
    totals = {k: int(changed[periods[k]].sum()) for k in ('play', 'story', 'return')}
    totals['all'] = int(changed.sum())
    assert totals['all'] == totals['play']+totals['story']+totals['return']
    return totals


def metrics(raw, probes, choices, flags, counts):
    periods = natural.periods(flags)
    tests = dict(story=slice(0, PROBES), play=slice(PROBES, 2*PROBES))
    # Teach replays the causal posterior after each observed character of the suffix.
    online = teach.measurements(raw, periods, choices)
    held = {str(n): teach.measurements(probes[n], tests) for n in STEPS}
    left, right = np.bincount(choices, minlength=2)
    assert left+right == END
    cost = dict(counts, targets=raw.size, first=int(left), second=int(right))
    return dict(online=online, probes=held, cost=cost, disagreements=disagreements(raw, choices, periods))

def references(mix, order, rows):
    """Pin Full and Single independently, then score them from the actual F122 arrays."""
    source = read(mix/'summary.json')[order]['arms']
    arms = {}
    for arm, name, paths in [('Full', 'Winner', 2), ('Single', 'Single', 1)]:
        folder = mix/order/name
        marks = teach.marks(folder, order, name)['fingerprints']
        pin = sha256(json.dumps(marks, sort_keys=True).encode())
        for path in sorted(folder.glob('*.npy')):
            pin.update(path.name.encode())
            pin.update(np.load(path).tobytes())
        assert pin.hexdigest() == REFERENCES[order, name]
        raw, probes, selected = arrays(folder, paths)
        identical(selected, teach.assignments(name, raw, None), (order, name))
        if arm == 'Full':
            parent = load(folder/'00000.pt')[0]
            initial = teach.fingerprint([parent])
            history = raw, probes[0], selected
        natural.stamps(initial, selected, marks, probes)
        teach.samples(folder, rows['train'], rows['tests'], raw, probes)
        counts = dict(weights=paths*W, private=(paths-1)*W, moments=2*paths*W, bytes=12*paths*W)
        result = metrics(raw, probes, selected, rows['shakespeare'], counts)
        assert not result['disagreements']['all']
        baseline = dict(online=result['online'], probes=result['probes'],
                        cost={k: result['cost'][k] for k in ('targets', 'bytes', 'first', 'second')})
        teach.progress.exact_fields(source[name], baseline, str(folder))
        arms[arm] = result
    return arms, parent, history


def assigned(raw, probes, choices, history):
    """Until its first write each copy must give the same forecasts as its full counterpart."""
    full, first, fixed = history
    identical(choices, fixed, 'fixed F122 Winner assignment')
    identical(probes[0], first, 'initial probes')
    for j in range(2):
        idx = np.flatnonzero(choices == j)
        end = idx[0]+1 if len(idx) else len(choices)
        identical(raw[:end, :, j], full[:end, :, j], ('pre-write', j))


def chronology(raw, probes, chosen, history, marks):
    assigned(raw, probes, chosen, history)
    initial = {k: marks['0'][k][:1] for k in ('models', 'optimizers', 'steps')}
    natural.stamps(initial, chosen, marks, probes)


def verdict(trial, full, single):
    def test(record, n, category):
        return record['probes'][str(n)][category]['pair']

    comparisons = {}
    for group in ('play', 'story'):
        for n in (MID, END):
            comparisons[group+str(n)] = test(trial, n, group), test(full, n, group)
    for name in ('mix', 'play', 'story', 'return'):
        comparisons[name] = trial['online'][name]['pair'], full['online'][name]['pair']
    gaps = {key: a-b for key, (a, b) in comparisons.items()}
    opening, mixed, final = (test(trial, n, 'play') for n in (0, MID, END))
    gates = dict(acquire=mixed <= opening-.03, retain=final <= mixed+.03,
                 story=all(test(trial, n, 'story') <= test(trial, 0, 'story')+.03 for n in (MID, END)),
                 single=(final <= test(single, END, 'play')-.03 and
                         test(trial, END, 'story') <= test(single, END, 'story')+.03),
                 full=all(a <= b+.03 for a, b in comparisons.values()))
    return dict(passed=all(gates.values()), tests=gates, gaps=gaps, worst=max(gaps.values()))


def selection(orders):
    ok = [k for k in ARMS if all(orders[o]['gates'][k]['passed'] for o in ORDERS)]
    worst = {k: max(orders[o]['gates'][k]['worst'] for o in ORDERS) for k in ARMS}
    smallest = min(ok, key=PRIVATE.get, default=None)
    return dict(orders=orders, smallest=smallest, closest=min(ARMS, key=worst.get), worst=worst)


def verify(mix, root):
    rows = data(mix)
    origins = set()
    orders = {}
    for order in ORDERS:
        assert {p.name for p in (root/order).iterdir() if p.is_dir()} == set(ARMS)
        arms, parent, history = references(mix, order, rows)
        for arm in ARMS:
            folder = root/order/arm
            state = checkpoints(folder, order, arm, parent)
            origins.add((state['source'], state['torch']))
            raw, probes, chosen = arrays(folder, 2)
            chronology(raw, probes, chosen, history, state['fingerprints'])
            teach.samples(folder, rows['train'], rows['tests'], raw, probes)
            result = metrics(raw, probes, chosen, rows['shakespeare'], state['counts'])
            arms[arm] = result
            print(order, arm, 'verified storage, inheritance, clocks, FP64 samples and scores',
                  result['cost'], 'disagreements', result['disagreements'], flush=True)
        gates = {arm: verdict(arms[arm], arms['Full'], arms['Single']) for arm in ARMS}
        orders[order] = dict(arms=arms, gates=gates)
    assert len(origins) == 1
    summary = read(root/'summary.json')
    expected = selection(orders)
    teach.progress.exact_fields(summary, expected, 'F124')
    page = root/'comparison.html'
    if page.exists():
        assert page.read_text().count(json.dumps(summary, allow_nan=False)) == 1
    print('All scores, gates and costs matched. Smallest', expected['smallest'], 'closest', expected['closest'])


def compare(left, right):
    """Rehash each moment, clock and weight. Exclude only source revisions and serialization details."""
    assert left.resolve() != right.resolve()
    revisions = [set(), set()]
    for order in ORDERS:
        for arm in ARMS:
            folders = [root/order/arm for root in (left, right)]
            logical = []
            for i, folder in enumerate(folders):
                state = checkpoints(folder, order, arm)
                revisions[i].add(state.pop('source'))
                logical.append(json.dumps(state, sort_keys=True, allow_nan=False))
            assert logical[0] == logical[1], (order, arm, 'metadata or checkpoint differences')
            for path in sorted(folders[0].glob('*.npy')):
                identical(np.load(path), np.load(folders[1]/path.name), str(path))
            print(order, arm, 'identical arrays, checkpoints, shared storage and metadata', flush=True)
    assert all(len(s) == 1 for s in revisions)
    assert (left/'summary.json').read_bytes() == (right/'summary.json').read_bytes()
    if (left/'comparison.html').exists() or (right/'comparison.html').exists():
        assert (left/'comparison.html').read_bytes() == (right/'comparison.html').read_bytes()
    print('Identical results. Only the revision may differ in logical states.')


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions to verify F124')
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compare', action='store_true')
    parser.add_argument('left', type=Path)
    parser.add_argument('right', type=Path)
    args = parser.parse_args()
    (compare if args.compare else verify)(args.left, args.right)


if __name__ == '__main__':
    main()
