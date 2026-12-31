"""F527. Independent vertex checks, paired interventions and CPU probability arithmetic."""
from pathlib import Path
import sys

import numpy as np
import torch

from audit257 import digest, load
from audit524 import feature_rows, predict, replay, softmax
from recsa_utility_data import inputs

eq = np.testing.assert_array_equal


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=3.e-11)


def arranged(p, key):
    match = p.copy()
    swap = key == 1
    match[swap] = match[swap][:, [0, 2, 1]]
    return match


def optimal(prob, cost, keys, two):
    w = np.asarray(prob['weights'])
    assert w[0] >= .25 and w[1] >= w[2] >= 0
    close(w.sum(), 1.)
    logp = -arranged(cost.sum(-1), keys)
    chances = np.exp2(logp-logp.max(1, keepdims=True))
    mixture = (chances*w).sum(1)
    vertices = [[1, 0, 0], [.25, .75, 0]]
    if two:
        assert w[2] == 0
    else:
        vertices.append([.25, .375, .375])
    objective = np.log(mixture).mean()
    tests = []
    for v in vertices:
        alternative = (chances*v).sum(1)
        assert np.log(alternative).mean() <= objective+1.e-12
        tests.append((alternative/mixture-1).mean())
    assert max(tests) < 1.e-8
    close(prob['derivatives'], tests)


def cohorts(a, prior):
    actual = np.stack([np.argsort(x) for x in np.split(a['ask'], 2)])
    actual[1] += len(actual[0])
    present = a['present'][actual[0]]
    indices = np.where(present, actual, actual[::-1])
    eq(prior['ix'], indices)
    rng = np.random.default_rng(5271)
    strata = []
    donor = np.arange(indices.size)
    for own in (True, False):
        for shard in sorted(set(a['shard'])):
            rows = np.flatnonzero((present == own) & (a['shard'][indices[0]] == shard))
            rng.shuffle(rows)
            strata.append(rows.reshape(-1, 2))
            left, right = indices[:, rows[::2]], indices[:, rows[1::2]]
            donor[left], donor[right] = right, left
    eq(prior['strata'], strata)
    eq(prior['donor'], donor)
    eq(donor[donor], np.arange(len(donor)))
    assert (a['ask'][donor] != a['ask']).all()
    return indices, np.asarray(strata), donor


def expected(w, linear, donor, price, budget, constants):
    if budget == 'Two':
        def reduce(x):
            z = np.zeros_like(x)
            z[:, 0] = x[:, 0]
            z[np.arange(len(x)), np.argmax(x[:, 1:], 1)+1] = 1-z[:, 0]
            return z
        w, linear = reduce(w), reduce(linear)
    rank = w[:, 2] > w[:, 1]
    reassign = w[donor].copy()
    change = rank != rank[donor]
    reassign[change] = reassign[change][:, [0, 2, 1]]
    mass = w.copy()
    mass[:, 0] = w[donor, 0]
    mass[:, 1:] *= (w[donor, 1:].sum(1)/w[:, 1:].sum(1))[:, None]
    out = dict(Utility=w, Reassign=reassign, Mass=mass, Linear=linear)
    for k, assignment in [('Fixed', rank), ('Price', price)]:
        out[k] = arranged(np.tile(constants[k]['weights'], (len(w), 1)), assignment)
    return out


def inference(row, delta, groups):
    u, q = delta['Utility'], delta['Linear']
    effects = {k: (u-x).mean(0) for k, x in delta.items() if k != 'Utility'}
    effects.update(utility_cost=-u[1], linear_cost=-q[1],
                   retention_present=q[0]-.95*u[0], retention_balanced=(q-.95*u).mean(0))
    keys = sorted(effects)
    work = np.column_stack([effects[k] for k in keys])
    rng = np.random.default_rng(5272)
    draws = np.zeros((5000, len(keys)))
    for pairs in groups:
        n = len(pairs)
        indices = rng.integers(n, size=(5000, n))
        counts = np.stack([np.bincount(ii, minlength=n) for ii in indices])
        summed = work[pairs[:, 0]] + work[pairs[:, 1]]
        draws += counts @ summed
    bounds = np.percentile(draws/len(work), [2.5, 97.5], axis=0)
    for i, key in enumerate(keys):
        close(row['effects'][key], [effects[key].mean(), *bounds[:, i]])
    for name, costs, advantages in [
        ('decision', 'utility_cost', ('Fixed', 'Reassign')),
        ('linear', 'linear_cost', ('retention_present', 'retention_balanced'))]:
        ok = effects[costs].mean() < .005 and all(effects[k].mean() > 0 for k in advantages)
        clear = bounds[1, keys.index(costs)] < .005 and all(bounds[0, keys.index(k)] > 0 for k in advantages)
        assert row[name] == ('negative' if not ok else 'success' if clear else 'inconclusive')


def main(out, root):
    cfg, result = load(out/'setup.json'), load(out/'verified.json')
    assert digest(out/'setup.json') == result['setup'] and result == load(out/'scores.json')
    for k, h in cfg['code'].items():
        assert digest(Path(__file__).with_name(k+'.py')) == h
    for k, h in result['raw'].items():
        assert digest(out/(k+'.npz')) == h
    src = root/'exp_00524/001_utility'
    assert digest(src/'verified.json') == cfg['f524']
    _, panels, _, docs = inputs(root)
    assert docs == cfg['documents']
    params = {k: v.numpy() for k, v in torch.load(src/'Utility.pt', map_location='cpu',
              weights_only=True).items()}
    with np.load(src/'training.npz') as training:
        train = training['future']
        x = {k: np.clip((feature_rows(p)-training['mean'])/training['scale'], -8, 8)
             for k, p in panels.items()}
    with np.load(out/'learning.npz') as fit:
        weight, bias = fit['weight'], fit['bias']
        assert weight.size+bias.size == 43 and np.isfinite(fit['trace']).all()
        close(fit['trace'][:, 0], .0003+.00135*(1+np.cos(np.linspace(0, np.pi, 600))))
    w = predict(params, x[376])
    for budget, constants in result['constants'].items():
        optimal(constants['Fixed'], train, w[:, 1:].argmax(1), budget == 'Two')
        optimal(constants['Price'], train, panels[376]['rank'], budget == 'Two')
    for n in (386, 478):
        a = panels[n]
        with np.load(out/f'{n}-initial.npz') as d:
            initial = dict(d)
        with np.load(out/f'{n}-gain.npz') as d:
            gains = dict(d)
        with np.load(src/f'{n}-reads.npz') as d:
            costs = d['read']
        ix, groups, donor = cohorts(a, initial)
        u = predict(params, x[n])
        logits = (x[n].reshape(-1, 42) @ weight.T+bias).reshape(-1, 2)
        linear = softmax(np.column_stack((np.zeros(len(u)), logits)))*.75+[.25, 0., 0.]
        close(initial['linear'], linear)
        for budget, constants in result['constants'].items():
            summary = result['evaluation'][str(n)][budget]
            delta = {}
            for k, p in expected(u, linear, donor, a['rank'], budget, constants).items():
                close(p, initial[budget+k])
                change = costs[:, 0]-replay(p, costs)
                close(change, gains[budget+k])
                delta[k] = change[ix].mean(-1)
                row = summary['arms'][k]
                assert row['preferred'] == ((1+p[:, 1:].argmax(1)) == a['truth']).sum()
                close(row['balanced'], change.mean())
                for key, indices in zip(('present', 'missing'), ix, strict=True):
                    r = row[key]
                    close(r['first'], change[indices, 0].mean())
                    close(r['saved'], change[indices].mean())
                    close(r['trust'], 1-p[indices, 0].mean())
                    assert r['harmed'] == (change[indices].sum(1) < -1.e-12).sum()
            inference(summary, delta, groups)
            if n == 386:
                for k in ('decision', 'linear'):
                    assert summary[k] == result[k][budget]
    print('Verified constant optima, linear and attention probabilities, all donors, likelihoods and limits.')


if __name__ == '__main__':
    assert __debug__
    main(*map(Path, sys.argv[1:]))
