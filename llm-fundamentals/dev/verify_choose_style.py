"""F126 CPU audit. Run MIX OUT or --compare OUT REPEAT.

Reuse F124's independently verified F122 references and scoring criteria.
Each branch must choose its own writer. F122 choices enter only the audit
of comparable initial forecasts and the disagreement counts.
"""
import argparse
from hashlib import sha256
import json
from math import prod
from pathlib import Path
import re

import numpy as np
import torch

import verify_private_style as prior
from verify_private_style import ORDERS, STEPS, W, identical, load, natural, read, teach

# Logical parameter counts in predeclared tie order. First and last attention
# have equal size. Two complete blocks omit the final feedforward module.
PRIVATE = dict(Feedforward=314624, Norms=316416, Interface=364032, Early=380160,
               Late=380160, Two=315008)
ARMS = tuple(PRIVATE)


def names(arm):
    """Combine F124 groups by name. Count feedforward biases only once."""
    ff, attention, first, middle, last, interface, vectors = (
        set(prior.names(k)) for k in ('Feedforward', 'Attention', 'First', 'Middle',
                                      'Last', 'Interface', 'Vectors'))
    keys = dict(Feedforward=ff, Norms=ff | vectors, Interface=ff | interface,
                Early=ff | (first & attention), Late=ff | (last & attention), Two=first | middle)[arm]
    shapes = prior.shapes()
    assert sum(prod(shapes[k]) for k in keys) == PRIVATE[arm]
    return [k for k in shapes if k in keys]


def snapshot(children, arm, parent=None):
    """Map each logical tensor to exactly one physical store and vice versa."""
    assert type(children) is list and len(children) == 2
    active = names(arm)
    shapes = prior.shapes()
    origins, stores = {}, {}
    stamps = dict(steps=[], models=[], optimizers=[])
    if parent is not None:
        assert list(parent['model']) == list(shapes)
        assert parent['opt']['param_groups'] == [dict(prior.ADAM, params=list(range(len(shapes))))]
        assert list(parent['opt']['state']) == list(range(len(shapes)))
        inherited = dict(zip(shapes, parent['opt']['state'].values(), strict=True))

    def account(owner, key, field, tensor):
        pointer = prior.storage(tensor, () if field == 'step' else shapes[key])
        label = (owner, key, field)
        assert origins.setdefault(pointer, label) == label, (label, 'illegal sharing')
        assert stores.setdefault(label, (pointer, tensor.numel()))[0] == pointer, (label, 'duplicate')
        if parent is not None:
            first = parent['model'][key] if field == 'weight' else inherited[key][field]
            identical(tensor.numpy(), first.numpy(), (label, 'inheritance'))
        return tensor.numpy().tobytes()

    for j, child in enumerate(children):
        assert set(child) == {'model', 'opt', 'step'}
        model, opt, step = child['model'], child['opt'], child['step']
        assert list(model) == list(shapes) and type(step) is int and step > 0
        assert parent is None or step == parent['step']
        ids = list(range(len(active)))
        assert set(opt) == {'state', 'param_groups'} and list(opt['state']) == ids
        assert opt['param_groups'] == [dict(prior.ADAM, params=ids)]
        private, shared, adam = sha256(), sha256(), sha256()
        for key, weight in model.items():
            owner = j if key in active else None
            bucket = shared if owner is None else private
            bucket.update(key.encode())
            bucket.update(account(owner, key, 'weight', weight))
        for key, record in zip(active, opt['state'].values(), strict=True):
            assert set(record) == {'step', 'exp_avg', 'exp_avg_sq'}
            for field in ('step', 'exp_avg', 'exp_avg_sq'):
                adam.update(account(j, key, field, record[field]))
            assert record['step'].item() == step and record['exp_avg_sq'].min().item() >= 0
        stamps['steps'].append(step)
        stamps['models'].append(private.hexdigest())
        stamps['optimizers'].append(adam.hexdigest())
        assert stamps.setdefault('fixed', shared.hexdigest()) == shared.hexdigest()
    weights = sum(n for (_, _, k), (_, n) in stores.items() if k == 'weight')
    moments = sum(n for (_, _, k), (_, n) in stores.items() if k in ('exp_avg', 'exp_avg_sq'))
    assert weights == W+PRIVATE[arm] and moments == 4*PRIVATE[arm]
    return stamps, dict(private=weights-W, weights=weights, moments=moments, bytes=4*(weights+moments))


def checkpoints(folder, order, arm, parent=None, steps=STEPS):
    state = read(folder/'state.json')
    assert set(state) == {'arm', 'order', 'source', 'torch', 'keys', 'counts', 'fingerprints'}
    assert (state['order'], state['arm'], state['keys']) == (order, arm, names(arm))
    assert re.fullmatch('[0-9a-f]{40}', state['source']) and type(state['torch']) is str and state['torch']
    assert {p.name for p in folder.glob('*.pt')} == {f'{n:05}.pt' for n in steps}
    assert {p.name for p in folder.glob('*.npy')} == {
        'choices.npy', 'online.npy', *(f'test_{n:05}.npy' for n in steps)}
    marks = state['fingerprints']
    assert set(marks) == {str(n) for n in steps}
    for n in steps:
        stamp, counts = snapshot(load(folder/f'{n:05}.pt'), arm, parent if n == 0 else None)
        teach.progress.exact_fields(state['counts'], counts, str(folder))
        assert json.dumps(stamp, sort_keys=True) == json.dumps(marks[str(n)], sort_keys=True), (folder, n)
        assert stamp['fixed'] == marks['0']['fixed'], (folder, n, 'movement of frozen weights')
    return state


class Openings:
    """Compare every copy through its own first write, including the deciding forecast.

    All start from the same model. The longest unchanged prefix remains useful
    even when Full has already written to its second copy.
    """
    def __init__(self, history):
        raw, self.probes, self.full = history
        self.prefix = raw[:0, :, 0]
        identical(self.probes[:, :, 0], self.probes[:, :, 1], 'Full opening')
        self.check(raw, self.probes, self.full)

    def check(self, raw, first, choices):
        identical(first, self.probes, 'initial probes')
        expected = teach.assignments('Winner', raw, None)
        identical(choices, expected, 'winner over 128 targets')
        for j in range(2):
            writes = np.flatnonzero(expected == j)
            through = int(writes[0])+1 if len(writes) else len(raw)
            prefix = raw[:through, :, j]
            n = min(len(self.prefix), len(prefix))
            identical(prefix[:n], self.prefix[:n], ('pre-write prediction', j))
            if len(prefix) > n:
                self.prefix = prefix.copy()


def differences(assigned, full, flags):
    """Keep the original copy IDs even when choices disagree almost everywhere."""
    changed = assigned != full
    periods = natural.periods(flags)
    counts = {k: int(np.count_nonzero(changed[periods[k]])) for k in ('play', 'story', 'return')}
    assert sum(counts.values()) == int(changed.sum())
    return dict(counts, all=int(changed.sum()))


def audit(folder, order, arm, parent, opening, rows, versions):
    state = checkpoints(folder, order, arm, parent)
    versions.add((state['source'], state['torch']))
    raw, held, choices = prior.arrays(folder, 2)
    opening.check(raw, held[0], choices)
    marks = state['fingerprints']
    initial = {k: marks['0'][k][:1] for k in ('steps', 'models', 'optimizers')}
    natural.stamps(initial, choices, marks, held)
    teach.samples(folder, rows['train'], rows['tests'], raw, held)
    result = prior.metrics(raw, held, choices, rows['shakespeare'], state['counts'])
    assert result['disagreements']['all'] == 0, 'writer did not follow own preference'
    result['disagreements'] = differences(choices, opening.full, rows['shakespeare'])
    print(order, arm, 'verified storage, initial state, writes, clocks, FP64 samples and scores',
          result['cost'], 'differences from Full', result['disagreements'], flush=True)
    return result


def selection(orders):
    """Use table order for equal costs. All reported gaps apply in both orders."""
    qualified = [arm for arm in ARMS if all(orders[o]['gates'][arm]['passed'] for o in ORDERS)]
    worst = {arm: max(orders[o]['gates'][arm]['worst'] for o in ORDERS) for arm in ARMS}
    return dict(orders=orders, worst=worst, smallest=min(qualified, key=PRIVATE.get, default=None),
                closest=min(ARMS, key=worst.get))


def verify(mix, root):
    rows = prior.data(mix)
    orders, versions = {}, set()
    for order in ORDERS:
        assert {p.name for p in (root/order).iterdir() if p.is_dir()} == set(ARMS)
        # The two controls report zero disagreements. Single makes no choice.
        scores, parent, history = prior.references(mix, order, rows)
        opening = Openings(history)
        for arm in ARMS:
            scores[arm] = audit(root/order/arm, order, arm, parent, opening, rows, versions)
        gates = {k: prior.verdict(scores[k], scores['Full'], scores['Single']) for k in ARMS}
        orders[order] = dict(arms=scores, gates=gates)
    assert len(versions) == 1
    expected = selection(orders)
    actual = read(root/'summary.json')
    teach.progress.exact_fields(actual, expected, 'F126')
    page = root/'comparison.html'
    if page.is_file():
        assert page.read_text().count(json.dumps(actual, allow_nan=False)) == 1
    print('Verified every score, allocation, cost and gate. Smallest', expected['smallest'],
          'closest', expected['closest'])


def same_run(a, b, order, arm, steps=STEPS):
    """Recompute hashes from both archives, including the optimizer and frozen tensors."""
    x, y = [checkpoints(f, order, arm, steps=steps) for f in (a, b)]
    versions = x.pop('source'), y.pop('source')
    assert json.dumps(x, sort_keys=True, allow_nan=False) == json.dumps(y, sort_keys=True, allow_nan=False)
    for path in sorted(a.glob('*.npy')):
        identical(np.load(path), np.load(b/path.name), str(path))
    return versions


def compare(left, right):
    assert left.resolve() != right.resolve()
    revisions = set()
    for order in ORDERS:
        for arm in ARMS:
            revisions.add(same_run(left/order/arm, right/order/arm, order, arm))
            print(order, arm, 'identical tensors, storage sharing, assignments and forecasts', flush=True)
    assert len(revisions) == 1
    assert (left/'summary.json').read_bytes() == (right/'summary.json').read_bytes()
    if (left/'comparison.html').exists() or (right/'comparison.html').exists():
        assert (left/'comparison.html').read_bytes() == (right/'comparison.html').read_bytes()
    print('Exact repeat except for allowed revision and serialization metadata differences.')


def main():
    if not __debug__:
        raise RuntimeError('Verification requires assertions')
    torch.set_num_threads(1)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--compare', action='store_true')
    cli.add_argument('left', type=Path)
    cli.add_argument('right', type=Path)
    args = cli.parse_args()
    (compare if args.compare else verify)(args.left, args.right)


if __name__ == '__main__':
    main()
