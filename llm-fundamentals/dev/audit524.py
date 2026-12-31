"""F524. Rebuild priors, causal predictions, paired differences and decisions on CPU."""
from pathlib import Path
import math
import sys

import numpy as np
import torch

from audit257 import digest, load
from recsa_utility_data import inputs

eq = np.testing.assert_array_equal


def close(x, y):
    np.testing.assert_allclose(x, y, atol=2.e-11, rtol=0)


def feature_rows(a):
    blocks = []
    for j in range(6):
        s = j*16
        cost = a['observed'][:, :, s:s+16]
        change = cost[:, [1, 0]]-cost
        relative = np.zeros_like(cost) if j < 2 else a['reference'][:, None, s-32:s-16]-cost
        blocks.append(np.stack([cost.sum(-1)/16, cost.max(-1), change.sum(-1),
                      change.max(-1), relative.sum(-1), relative.max(-1), a['cosine']], -1))
    return np.stack(blocks, 2)


def softmax(x):
    e = np.exp(x-x.max(axis=-1, keepdims=True))
    return e/e.sum(axis=-1, keepdims=True)


def predict(params, x):
    def linear(z, key):
        return z @ params[key+'.weight'].T+params[key+'.bias']

    z = linear(x.reshape(-1, 6, 7), 'project')+params['position']
    joined = z @ params['attention.in_proj_weight'].T+params['attention.in_proj_bias']
    q, k, v = joined.reshape(len(z), 6, 3, 2, 8).transpose(2, 0, 3, 1, 4)
    route = softmax((q @ k.swapaxes(-1, -2))/math.sqrt(8))
    heads = (route @ v).transpose(0, 2, 1, 3).reshape(len(z), 6, 16)
    h = linear((z+linear(heads, 'attention.out_proj')).mean(1), 'score.0')
    f = h*.5*(1+np.vectorize(math.erf)(h/math.sqrt(2)))
    logits = linear(f, 'score.2').reshape(-1, 2)
    return .75*softmax(np.column_stack((np.zeros(len(logits)), logits)))+[.25, 0., 0.]


def replay(p, c):
    # Cumulative sequence likelihood at every prefix. Difference consecutive
    # prefix losses to recover issued prices without the runner's weight update.
    with np.errstate(divide='ignore'):
        logjoint = np.log2(p)[:, :, None]-np.cumsum(c, axis=2)
    high = logjoint.max(1)
    prefix = -high-np.log2(np.exp2(logjoint-high[:, None]).sum(1))
    return np.diff(prefix, axis=1, prepend=0.)


def archive(out, result, name):
    path = out/(name+'.npz')
    assert digest(path) == result['raw'][name]
    with np.load(path) as d:
        return dict(d)


def verify_cost(c, a):
    eq(c[:, 0], a['suffix'])
    eq(c[np.arange(len(c)), a['rank']+1], a['winner'])
    hit = np.flatnonzero(a['truth'])
    eq(c[hit, a['truth'][hit]], a['located'][hit])
    assert np.isfinite(c).all() and (c >= 0).all()


def check_panel(out, result, n, a, inputs, params, flag):
    row = result['evaluation'][str(n)]
    z = archive(out, result, str(n)+'-reads')
    c = z.pop('read')
    verify_cost(c, a)
    m = len(c)
    recent = np.zeros((m, 3))
    recent[:, 0] = 1
    soft = np.zeros_like(recent)
    soft[np.arange(m), a['rank']+1] = np.where(a['accepted'], .75, .0625)
    soft[:, 0] = 1-soft.sum(1)
    expected = dict(Recent=recent, Soft=soft, Equal=np.ones_like(recent)/3)
    for key, state in params.items():
        expected[key] = predict(state, inputs)
    w = expected['Utility']
    expected['Exchange'] = w[:, [0, 2, 1]]
    other = expected['One'] = np.zeros_like(w)
    other[:, 0] = w[:, 0]
    other[np.arange(m), w[:, 1:].argmax(1)+1] = 1-w[:, 0]
    saved = archive(out, result, str(n)+'-prior')
    assert set(z) == set(saved) == set(expected)
    positive, negative = np.lexsort((a['ask'], ~a['present'])).reshape(2, -1)
    eq(a['ask'][positive], a['ask'][negative])
    eq(a['target'][positive], a['target'][negative])
    assert a['present'][positive].all() and not a['present'][negative].any()
    assert row['stories'] == len(positive) and row['covered'] == (a['truth'] != 0).sum()
    close(row['located'], (a['suffix']-a['located']).mean())
    close(row['suffix'], a['suffix'].mean())
    plain = ~flag[a['query']].any(1)
    eligible = ~flag[a['target']]
    assert row['plain'] == plain[positive].sum() and row['other_ids'] == eligible[positive].sum()
    actual = {}
    for k, p in expected.items():
        close(saved[k], p)
        prices = replay(p, c)
        gain = actual[k] = c[:, 0]-prices
        close(gain, z[k])
        if k == 'Soft':
            close(prices, a['soft'])
        assert gain.sum(1).min() >= -2.-1.e-9
        policy = row['policies'][k]
        if 'preferred' in policy:
            assert (1+p[:, 1:].argmax(1) == a['truth']).sum() == policy['preferred']
            assert ((p.argmax(1) == a['truth']) & (a['truth'] > 0)).sum() == policy['correct_first']
        for name, ix in [('present', positive), ('missing', negative)]:
            stats = policy[name]
            v = gain[ix]
            close(stats['saved'], v.mean())
            close(stats['first'], v[:, 0].mean())
            close(stats['other'], v[eligible[ix]].mean())
            close(stats['plain'], v[plain[ix]].mean())
            close(stats['worst'], -v.sum(1).min())
            close(stats['old'], p[ix, 1:].sum(1).mean())
            assert stats['harmed'] == (v.sum(1) < -1.e-12).sum()
    u = actual['Utility'].mean(1)
    diff = dict(present=u[positive]-actual['Soft'][positive].mean(1), missing=-u[negative])
    for k, v in actual.items():
        if k != 'Utility':
            d = u-v.mean(1)
            diff['vs_recent' if k == 'Recent' else k] = (d[positive]+d[negative])*.5
    grouped = a['shard'][positive]
    rng = np.random.default_rng(5242)
    weights = np.zeros((5000, len(positive)), dtype=np.int16)
    for group in sorted(set(grouped)):
        keep = np.flatnonzero(grouped == group)
        draws = rng.integers(len(keep), size=(5000, len(keep)))
        weights[:, keep] = np.stack([np.bincount(d, minlength=len(keep)) for d in draws])
    samples = (weights @ np.column_stack(list(diff.values())))/len(positive)
    for i, (k, d) in enumerate(diff.items()):
        close(row['effects'][k], [d.mean(), *np.percentile(samples[:, i], [2.5, 97.5])])
    e = row['effects']
    positive = ('present', 'Soft', 'Equal')
    point = e['present'][0] >= .001 and min(e[k][0] for k in positive) > 0 and e['missing'][0] < .005
    lower = min(e[k][1] for k in positive) > 0 and e['missing'][2] < .005
    assert row['decision'] == ('negative' if not point else 'success' if lower else 'inconclusive')
    assert row['objective'] == ('negative' if e['Identity'][0] <= 0 else
                                'success' if e['Identity'][1] > 0 else 'inconclusive')


def main(out, root):
    result = load(out/'verified.json')
    assert result == load(out/'scores.json') and digest(out/'setup.json') == result['setup']
    cfg = load(out/'setup.json')
    for key, sha in cfg['code'].items():
        assert digest(Path(__file__).with_name(key+'.py')) == sha
    _, panels, labels, count = inputs(root)
    assert count == cfg['docs'] and not any(r['value'] for r in cfg['observations'])
    train = archive(out, result, 'training')
    verify_cost(train['future'], panels[376])
    eq(np.sort(train['order'].reshape(10, -1), 1), np.tile(np.arange(7680), (10, 1)))
    params = {}
    fit = feature_rows(panels[376]).reshape(-1, 7)
    close(train['mean'], fit.mean(0))
    close(train['scale'], fit.std(0))
    for key in ('Identity', 'Utility'):
        trace = train[key]
        assert trace.shape == (600, 3) and np.isfinite(trace).all() and trace[:, 2].min() > 0
        close(trace[:, 0], .0003+.00135*(1+np.cos(np.linspace(0, np.pi, 600))))
        path = out/(key+'.pt')
        assert digest(path) == result['training'][key]['weights']
        params[key] = {k: v.numpy() for k, v in
            torch.load(path, weights_only=True, map_location='cpu').items()}
    for n in (386, 478):
        x = np.clip((feature_rows(panels[n])-train['mean'])/train['scale'], -8, 8)
        check_panel(out, result, n, panels[n], x, params, labels > 0)
    for key in ('decision', 'objective'):
        assert result[key] == result['evaluation']['386'][key]
    print('Verified inputs, terminal attention scores, posterior likelihoods, paired effects and decisions.')


if __name__ == '__main__':
    assert __debug__
    main(*map(Path, sys.argv[1:]))
